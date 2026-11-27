#!/usr/bin/env python3
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LowRankCrossLayer(nn.Module):
    def __init__(self, dim: int, rank: int, dropout: float):
        super().__init__()
        self.u = nn.Linear(int(dim), int(rank), bias=False)
        self.v = nn.Linear(int(rank), int(dim), bias=True)
        self.dropout = nn.Dropout(float(dropout))
        nn.init.xavier_uniform_(self.u.weight)
        nn.init.zeros_(self.v.weight)
        nn.init.zeros_(self.v.bias)

    def forward(self, x0: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return x + x0 * self.dropout(self.v(self.u(x)))


class FirstOrderMixLayer(nn.Module):
    """Parameter-matched additive mixer for the first-order interaction control.

    It keeps the input/output width and low-rank parameter budget of
    ``LowRankCrossLayer`` but does not multiply the original features by a
    learned transform.  This isolates explicit high-order interaction fusion
    from a raw capacity change.
    """

    def __init__(self, dim: int, rank: int, dropout: float):
        super().__init__()
        self.u = nn.Linear(int(dim), int(rank), bias=False)
        self.v = nn.Linear(int(rank), int(dim), bias=True)
        self.dropout = nn.Dropout(float(dropout))
        nn.init.xavier_uniform_(self.u.weight)
        nn.init.zeros_(self.v.weight)
        nn.init.zeros_(self.v.bias)

    def forward(self, x0: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        del x0
        return x + self.dropout(self.v(F.gelu(self.u(x))))


class TabMResidualHead(nn.Module):
    def __init__(self, dim: int, hidden: int, members: int, dropout: float):
        super().__init__()
        self.shared = nn.Sequential(
            nn.LayerNorm(int(dim)),
            nn.Linear(int(dim), int(hidden)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.members = nn.ModuleList([nn.Linear(int(hidden), 1) for _ in range(int(members))])
        nn.init.kaiming_normal_(self.shared[1].weight)
        nn.init.zeros_(self.shared[1].bias)
        for member in self.members:
            nn.init.zeros_(member.weight)
            nn.init.zeros_(member.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = self.shared(features)
        outputs = torch.cat([member(hidden) for member in self.members], dim=1)
        return outputs.mean(dim=1, keepdim=True)


class CompactResidualHead(nn.Module):
    """One symmetric intrinsic residual head shared by every task and split."""

    def __init__(self, dim: int, hidden: int, dropout: float):
        super().__init__()
        bottleneck = max(32, int(hidden) // 4)
        self.network = nn.Sequential(
            nn.Linear(int(dim), int(hidden)),
            nn.LayerNorm(int(hidden)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden), bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, 1),
        )
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


class SingleHeadFusionModel(nn.Module):
    """Protocol- and task-agnostic multi-view scalar model with one output head."""

    # Archived architecture hashes include the original model name.
    _checkpoint_model_name = "G32UnifiedModel"

    SOURCE_NAMES = ("global", "drug", "drug_cell", "cell", "pair")
    TOKEN_NAMES = (
        "drug_a",
        "drug_b",
        "pair_graph",
        "cell",
        "base_hidden",
        "compact_intrinsic",
        "evidence_global",
        "evidence_drug",
        "evidence_drug_cell",
        "evidence_cell",
        "evidence_pair",
        "latent",
        "availability",
    )

    def __init__(
        self,
        base_model: nn.Module,
        feature_cols: list[str],
        drug_fingerprint: np.ndarray,
        cell_expression: np.ndarray,
        token_dim: int = 192,
        transformer_depth: int = 2,
        transformer_heads: int = 4,
        cross_layers: int = 2,
        low_rank: int = 24,
        tabm_members: int = 4,
        hidden_dim: int = 384,
        dropout: float = 0.15,
        residual_bound: float = 0.75,
        residual_scale: float = 1.0,
        rho_max: float = 1.0,
        residual_variant: str = "tabm",
        source_priority: tuple[float, ...] = (0.0, 1.0, 2.0, 1.0, 4.0),
        source_reliability: tuple[float, ...] = (-3.0, -1.0, 1.0, -1.0, 3.0),
        reliability_delta_bound: float = 0.10,
        intrinsic_input_dropout: float = 0.05,
    ):
        super().__init__()
        self.base_model = base_model
        self.feature_cols = list(feature_cols)
        self.token_dim = int(token_dim)
        self.residual_bound = float(residual_bound)
        self.residual_scale = float(residual_scale)
        self.rho_max = float(rho_max)
        self.residual_variant = str(residual_variant).lower()
        self.reliability_delta_bound = float(reliability_delta_bound)
        self.intrinsic_input_dropout = float(intrinsic_input_dropout)
        if self.residual_variant not in {"tabm", "compact"}:
            raise ValueError(f"unsupported residual variant: {self.residual_variant}")
        if len(source_priority) != len(self.SOURCE_NAMES):
            raise ValueError("source_priority must contain one value per evidence source")
        if len(source_reliability) != len(self.SOURCE_NAMES):
            raise ValueError("source_reliability must contain one value per evidence source")
        self.accepts_device_inputs = True
        self.expects_feature_inputs = True
        self._last_residual = None
        self._last_rho = None
        self._last_source_weights = None

        for parameter in self.base_model.parameters():
            parameter.requires_grad_(False)
        self.base_model.eval()

        drug_array = np.asarray(drug_fingerprint, dtype=np.float32)
        cell_array = np.asarray(cell_expression, dtype=np.float32)
        self.register_buffer("drug_fingerprint", torch.from_numpy(drug_array), persistent=False)
        self.register_buffer("cell_expression", torch.from_numpy(cell_array), persistent=False)

        dim = int(token_dim)
        self.drug_proj = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, dim), nn.GELU())
        self.pair_proj = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, dim), nn.GELU())
        self.cell_proj = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, dim), nn.GELU())
        self.hidden_proj = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, dim), nn.GELU())

        self.intrinsic_drug = nn.Sequential(
            nn.Linear(int(drug_array.shape[1]), 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.intrinsic_cell = nn.Sequential(
            nn.Linear(int(cell_array.shape[1]), 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.intrinsic_fusion = nn.Sequential(
            nn.LayerNorm(128 * 6),
            nn.Linear(128 * 6, dim),
            nn.GELU(),
        )

        self.source_proj = nn.Sequential(
            nn.LayerNorm(5),
            nn.Linear(5, dim),
            nn.GELU(),
        )
        self.source_embedding = nn.Parameter(torch.zeros(len(self.SOURCE_NAMES), dim))
        self.source_priority = nn.Parameter(torch.tensor(source_priority, dtype=torch.float32))
        self.source_reliability = nn.Parameter(torch.tensor(source_reliability, dtype=torch.float32))
        nn.init.normal_(self.source_embedding, std=0.02)

        self.latent_columns = [column for column in self.feature_cols if column.startswith("latent_")]
        if not self.latent_columns:
            raise ValueError("Single-head fusion requires latent evidence columns")
        self.latent_proj = nn.Sequential(
            nn.LayerNorm(len(self.latent_columns)),
            nn.Linear(len(self.latent_columns), dim),
            nn.GELU(),
        )
        self.availability_proj = nn.Sequential(nn.Linear(8, dim), nn.GELU())

        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=int(transformer_heads),
            dim_feedforward=dim * 4,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.token_encoder = nn.TransformerEncoder(layer, num_layers=int(transformer_depth))
        self.source_scorer = nn.Sequential(
            nn.LayerNorm(dim + 5),
            nn.Linear(dim + 5, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )
        self.reliability = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )
        self.film = nn.Sequential(nn.Linear(8, dim * 2), nn.Tanh())
        self.film_norm = nn.LayerNorm(dim)

        if self.residual_variant == "tabm":
            self.feature_blocks = 14
            self.feature_dim = self.feature_blocks * dim + 3
            self.cross = nn.ModuleList(
                [LowRankCrossLayer(self.feature_dim, int(low_rank), float(dropout)) for _ in range(int(cross_layers))]
            )
            self.residual_head = TabMResidualHead(
                self.feature_dim,
                int(hidden_dim),
                int(tabm_members),
                float(dropout),
            )
        else:
            self.feature_blocks = 6
            self.feature_dim = 128 * self.feature_blocks + 1
            self.cross = nn.ModuleList()
            self.residual_head = CompactResidualHead(
                self.feature_dim,
                256,
                float(dropout),
            )

        for module in [
            self.drug_proj[1],
            self.pair_proj[1],
            self.cell_proj[1],
            self.hidden_proj[1],
            self.intrinsic_drug[0],
            self.intrinsic_drug[4],
            self.intrinsic_cell[0],
            self.intrinsic_cell[4],
            self.intrinsic_fusion[1],
            self.source_proj[1],
            self.latent_proj[1],
            self.availability_proj[0],
            self.source_scorer[1],
            self.reliability[1],
            self.film[0],
        ]:
            nn.init.kaiming_normal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        nn.init.zeros_(self.source_scorer[-1].weight)
        nn.init.zeros_(self.source_scorer[-1].bias)
        nn.init.zeros_(self.reliability[-1].weight)
        nn.init.zeros_(self.reliability[-1].bias)
        nn.init.zeros_(self.film[0].weight)
        nn.init.zeros_(self.film[0].bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def _position(self, name: str) -> int:
        return self.feature_cols.index(name)

    def _source_inputs(self, evidence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        zero = torch.zeros(evidence.shape[0], dtype=evidence.dtype, device=evidence.device)

        def values(value: str, difference: str | None, count: str, seen: str, absent: str):
            difference_value = zero if difference is None else evidence[:, self._position(difference)]
            return torch.stack(
                (
                    evidence[:, self._position(value)],
                    difference_value,
                    evidence[:, self._position(count)],
                    evidence[:, self._position(seen)],
                    evidence[:, self._position(absent)],
                ),
                dim=1,
            )

        sources = torch.stack(
            (
                values("emp_global_mean", None, "emp_global_log_count", "emp_global_seen", "emp_global_missing"),
                values(
                    "emp_drug_mean_avg",
                    "emp_drug_mean_absdiff",
                    "emp_drug_log_count_min",
                    "emp_drug_seen_min",
                    "emp_drug_missing_min",
                ),
                values(
                    "emp_drug_cell_mean_avg",
                    "emp_drug_cell_mean_absdiff",
                    "emp_drug_cell_log_count_min",
                    "emp_drug_cell_seen_min",
                    "emp_drug_cell_missing_min",
                ),
                values("emp_cell_mean", None, "emp_cell_log_count", "emp_cell_seen", "emp_cell_missing"),
                values("emp_pair_mean", None, "emp_pair_log_count", "emp_pair_seen", "emp_pair_missing"),
            ),
            dim=1,
        )
        available = sources[:, :, 3] > 0.5
        available[:, 0] = True
        return sources, available

    def _availability(self, evidence: torch.Tensor) -> torch.Tensor:
        seen = [
            evidence[:, self._position("emp_drug_seen_min")],
            evidence[:, self._position("emp_drug_cell_seen_min")],
            evidence[:, self._position("emp_cell_seen")],
            evidence[:, self._position("emp_pair_seen")],
        ]
        count = [
            torch.clamp(evidence[:, self._position("emp_drug_log_count_min")] / 5.0, 0.0, 1.0),
            torch.clamp(evidence[:, self._position("emp_drug_cell_log_count_min")] / 5.0, 0.0, 1.0),
            torch.clamp(evidence[:, self._position("emp_cell_log_count")] / 7.0, 0.0, 1.0),
            torch.clamp(evidence[:, self._position("emp_pair_log_count")] / 5.0, 0.0, 1.0),
        ]
        return torch.stack(tuple(seen + count), dim=1)

    def _compact_intrinsic(self, triplets_device: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        drug_a = self.drug_fingerprint[triplets_device[:, 0]]
        drug_b = self.drug_fingerprint[triplets_device[:, 1]]
        cell_expression = self.cell_expression[triplets_device[:, 2]]
        if self.training and self.intrinsic_input_dropout > 0.0:
            drug_a = F.dropout(drug_a, p=self.intrinsic_input_dropout, training=True)
            drug_b = F.dropout(drug_b, p=self.intrinsic_input_dropout, training=True)
            cell_expression = F.dropout(cell_expression, p=self.intrinsic_input_dropout, training=True)
        a = self.intrinsic_drug(drug_a)
        b = self.intrinsic_drug(drug_b)
        cell = self.intrinsic_cell(cell_expression)
        sym = 0.5 * (a + b)
        diff = torch.abs(a - b)
        prod = a * b
        compact_features = torch.cat((sym, diff, prod, cell, sym * cell, diff * cell), dim=1)
        return self.intrinsic_fusion(compact_features), compact_features

    @staticmethod
    def _masked_mean(tokens: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        keep = (~padding).to(tokens.dtype).unsqueeze(-1)
        return torch.sum(tokens * keep, dim=1) / torch.clamp_min(torch.sum(keep, dim=1), 1.0)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        triplets_cpu = inputs[:, :4].long().cpu()
        triplets_device = inputs[:, :4].long().to(inputs.device)
        evidence = inputs[:, 4:].float()
        with torch.no_grad():
            self.base_model.eval()
            base_features = self.base_model.encode_features(triplets_cpu)
        base = base_features["pred"].detach().float()
        drug_a = self.drug_proj(base_features["drug_a_raw"].detach().float())
        drug_b = self.drug_proj(base_features["drug_b_raw"].detach().float())
        pair = self.pair_proj(base_features["pair"].detach().float())
        cell = self.cell_proj(base_features["cell"].detach().float())
        hidden = self.hidden_proj(base_features["hidden"].detach().float())
        intrinsic, compact_features = self._compact_intrinsic(triplets_device)

        source_inputs, source_available = self._source_inputs(evidence)
        source_tokens = self.source_proj(source_inputs) + self.source_embedding.unsqueeze(0)
        latent_index = torch.as_tensor(
            [self._position(column) for column in self.latent_columns],
            dtype=torch.long,
            device=evidence.device,
        )
        latent = self.latent_proj(torch.index_select(evidence, 1, latent_index))
        availability = self._availability(evidence)
        availability_token = self.availability_proj(availability)

        tokens = torch.cat(
            (
                torch.stack((drug_a, drug_b, pair, cell, hidden, intrinsic), dim=1),
                source_tokens,
                latent.unsqueeze(1),
                availability_token.unsqueeze(1),
            ),
            dim=1,
        )
        padding = torch.zeros(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        padding[:, 6:11] = ~source_available
        encoded = self.token_encoder(tokens, src_key_padding_mask=padding)
        encoded_a, encoded_b = encoded[:, 0], encoded[:, 1]
        encoded_pair = encoded[:, 2]
        encoded_cell = encoded[:, 3]
        encoded_hidden = encoded[:, 4]
        encoded_intrinsic = encoded[:, 5]
        encoded_sources = encoded[:, 6:11]
        encoded_latent = encoded[:, 11]
        encoded_availability = encoded[:, 12]

        source_logits = self.source_scorer(torch.cat((encoded_sources, source_inputs), dim=2)).squeeze(-1)
        source_logits = source_logits + self.source_priority.unsqueeze(0)
        source_logits = source_logits.masked_fill(~source_available, -1e4)
        source_weights = torch.softmax(source_logits, dim=1)
        evidence_representation = torch.sum(source_weights.unsqueeze(-1) * encoded_sources, dim=1)
        evidence_prior = torch.sum(source_weights * source_inputs[:, :, 0], dim=1, keepdim=True)
        reliability_base = torch.sum(
            source_weights * torch.sigmoid(self.source_reliability).unsqueeze(0), dim=1, keepdim=True
        )
        reliability_delta = self.reliability_delta_bound * torch.tanh(
            self.reliability(torch.cat((evidence_representation, encoded_availability), dim=1))
        )
        rho = self.rho_max * torch.clamp(reliability_base + reliability_delta, 0.0, 1.0)
        center = base + rho * (evidence_prior - base)

        pooled = self._masked_mean(encoded, padding)
        gamma, beta = torch.chunk(self.film(availability), 2, dim=1)
        pooled = self.film_norm(pooled) * (1.0 + 0.1 * gamma) + 0.1 * beta
        sym = 0.5 * (encoded_a + encoded_b)
        diff = torch.abs(encoded_a - encoded_b)
        prod = encoded_a * encoded_b
        blocks = (
            pooled,
            sym,
            diff,
            prod,
            encoded_pair,
            encoded_cell,
            encoded_hidden,
            encoded_intrinsic,
            evidence_representation,
            encoded_latent,
            encoded_availability,
            sym * encoded_cell,
            encoded_pair * encoded_cell,
            evidence_representation * encoded_cell,
        )
        if self.residual_variant == "tabm":
            residual_input = torch.cat(blocks + (base, evidence_prior, rho), dim=1)
            crossed = residual_input
            for layer in self.cross:
                crossed = layer(residual_input, crossed)
            raw_residual = self.residual_head(crossed)
        else:
            residual_input = torch.cat((compact_features, center), dim=1)
            raw_residual = self.residual_head(residual_input)
        residual = (
            self.residual_scale
            * self.residual_bound
            * torch.tanh(raw_residual)
        )
        self._last_residual = residual
        self._last_rho = rho
        self._last_source_weights = source_weights
        return center + residual

    def regularization_losses(self) -> dict[str, torch.Tensor]:
        if self._last_residual is None:
            zero = next(self.parameters()).new_tensor(0.0)
            return {"residual_l2": zero, "residual_mean_sq": zero}
        return {
            "residual_l2": torch.mean(self._last_residual.square()),
            "residual_mean_sq": torch.mean(self._last_residual).square(),
        }

    @property
    def architecture_signature(self) -> dict:
        return {
            "model": type(self).__dict__.get("_checkpoint_model_name", type(self).__name__),
            "token_names": list(self.TOKEN_NAMES),
            "token_dim": self.token_dim,
            "token_count": len(self.TOKEN_NAMES),
            "feature_dim": self.feature_dim,
            "residual_variant": self.residual_variant,
            "feature_cols": list(self.feature_cols),
            "source_names": list(self.SOURCE_NAMES),
            "cross_layers": len(self.cross),
            "residual_bound": self.residual_bound,
            "base_trainable": False,
            "output_heads": 1,
        }


class SupportConditionedFusionModel(nn.Module):
    """Task-agnostic four-view scalar model with a fixed availability router."""

    _checkpoint_model_name = "G32U4UnifiedModel"

    SOURCE_NAMES = SingleHeadFusionModel.SOURCE_NAMES
    TOKEN_NAMES = SingleHeadFusionModel.TOKEN_NAMES
    VIEW_NAMES = ("rich_view", "anchor_view", "inductive_view", "rank_guard")

    def __init__(
        self,
        base_model: nn.Module,
        feature_cols: list[str],
        drug_fingerprint: np.ndarray,
        cell_expression: np.ndarray,
        token_dim: int = 192,
        transformer_depth: int = 2,
        transformer_heads: int = 4,
        cross_layers: int = 2,
        low_rank: int = 24,
        tabm_members: int = 4,
        hidden_dim: int = 384,
        dropout: float = 0.15,
        anchor_dropout: float = 0.20,
        rich_bound: float = 0.04,
        anchor_bound: float = 0.40,
        inductive_bound: float = 1.60,
        rank_bound: float = 0.175,
        router_epsilon: float = 0.02,
        router_rank_floor: float = 0.15,
        pair_cold_rich_score: float = 0.0,
        pair_cold_inductive_score: float = 1.0,
        pair_cold_rank_bonus: float = 0.0,
        intrinsic_input_dropout: float = 0.05,
        anchor_isolated: bool = False,
        train_pair_cold_inductive: bool = False,
        availability_routing: bool = True,
        high_order_enabled: bool = True,
    ):
        super().__init__()
        self.base_model = base_model
        self.feature_cols = list(feature_cols)
        self.token_dim = int(token_dim)
        self.rich_bound = float(rich_bound)
        self.anchor_bound = float(anchor_bound)
        self.inductive_bound = float(inductive_bound)
        self.rank_bound = float(rank_bound)
        self.router_epsilon = float(router_epsilon)
        self.router_rank_floor = float(router_rank_floor)
        self.pair_cold_rich_score = float(pair_cold_rich_score)
        self.pair_cold_inductive_score = float(pair_cold_inductive_score)
        self.pair_cold_rank_bonus = float(pair_cold_rank_bonus)
        self.intrinsic_input_dropout = float(intrinsic_input_dropout)
        self.anchor_isolated = bool(anchor_isolated)
        self.train_pair_cold_inductive = bool(train_pair_cold_inductive)
        self.availability_routing = bool(availability_routing)
        self.high_order_enabled = bool(high_order_enabled)
        self.accepts_device_inputs = True
        self.expects_feature_inputs = True
        self._last_residual = None
        self._last_anchor_residual = None
        self._last_router_weight = None
        self._last_view_outputs = None
        self._last_view_residuals = None

        for parameter in self.base_model.parameters():
            parameter.requires_grad_(False)
        self.base_model.eval()

        drug_array = np.asarray(drug_fingerprint, dtype=np.float32)
        cell_array = np.asarray(cell_expression, dtype=np.float32)
        self.register_buffer("drug_fingerprint", torch.from_numpy(drug_array), persistent=False)
        self.register_buffer("cell_expression", torch.from_numpy(cell_array), persistent=False)

        dim = int(token_dim)
        self.drug_proj = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, dim), nn.GELU())
        self.pair_proj = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, dim), nn.GELU())
        self.cell_proj = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, dim), nn.GELU())
        self.hidden_proj = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, dim), nn.GELU())
        self.intrinsic_drug = nn.Sequential(
            nn.Linear(int(drug_array.shape[1]), 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.intrinsic_cell = nn.Sequential(
            nn.Linear(int(cell_array.shape[1]), 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.intrinsic_fusion = nn.Sequential(
            nn.LayerNorm(128 * 6), nn.Linear(128 * 6, dim), nn.GELU()
        )
        if self.anchor_isolated:
            self.anchor_drug = nn.Sequential(
                nn.Linear(int(drug_array.shape[1]), 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(float(anchor_dropout)),
                nn.Linear(256, 128),
                nn.LayerNorm(128),
                nn.GELU(),
            )
            self.anchor_cell = nn.Sequential(
                nn.Linear(int(cell_array.shape[1]), 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(float(anchor_dropout)),
                nn.Linear(256, 128),
                nn.LayerNorm(128),
                nn.GELU(),
            )
        else:
            self.anchor_drug = None
            self.anchor_cell = None
        self.source_proj = nn.Sequential(nn.LayerNorm(5), nn.Linear(5, dim), nn.GELU())
        self.source_embedding = nn.Parameter(torch.zeros(len(self.SOURCE_NAMES), dim))
        nn.init.normal_(self.source_embedding, std=0.02)

        self.latent_columns = [column for column in self.feature_cols if column.startswith("latent_")]
        if not self.latent_columns:
            raise ValueError("Support-conditioned fusion requires latent evidence columns")
        self.latent_proj = nn.Sequential(
            nn.LayerNorm(len(self.latent_columns)),
            nn.Linear(len(self.latent_columns), dim),
            nn.GELU(),
        )
        self.availability_proj = nn.Sequential(nn.Linear(8, dim), nn.GELU())

        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=int(transformer_heads),
            dim_feedforward=dim * 4,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.token_encoder = nn.TransformerEncoder(layer, num_layers=int(transformer_depth))

        self.rich_feature_dim = 14 * dim + 1
        mixer = LowRankCrossLayer if self.high_order_enabled else FirstOrderMixLayer
        self.rich_cross = nn.ModuleList(
            [mixer(self.rich_feature_dim, int(low_rank), float(dropout)) for _ in range(int(cross_layers))]
        )
        self.rich_view = TabMResidualHead(
            self.rich_feature_dim, int(hidden_dim), int(tabm_members), float(dropout)
        )

        self.anchor_feature_dim = 128 * 6 + 1
        self.anchor_view = CompactResidualHead(self.anchor_feature_dim, 256, float(anchor_dropout))

        self.inductive_feature_dim = 11 * dim + 2
        self.inductive_cross = nn.ModuleList(
            [mixer(self.inductive_feature_dim, int(low_rank), float(dropout)) for _ in range(int(cross_layers))]
        )
        self.inductive_view = TabMResidualHead(
            self.inductive_feature_dim, int(hidden_dim), int(tabm_members), float(dropout)
        )
        self.rank_guard = TabMResidualHead(
            self.inductive_feature_dim, int(hidden_dim), int(tabm_members), float(dropout)
        )

        for module in (
            self.drug_proj[1],
            self.pair_proj[1],
            self.cell_proj[1],
            self.hidden_proj[1],
            self.intrinsic_drug[0],
            self.intrinsic_drug[4],
            self.intrinsic_cell[0],
            self.intrinsic_cell[4],
            self.intrinsic_fusion[1],
            self.source_proj[1],
            self.latent_proj[1],
            self.availability_proj[0],
        ):
            nn.init.kaiming_normal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        if self.anchor_isolated:
            for module in (
                self.anchor_drug[0],
                self.anchor_drug[4],
                self.anchor_cell[0],
                self.anchor_cell[4],
            ):
                nn.init.kaiming_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def _position(self, name: str) -> int:
        return self.feature_cols.index(name)

    def _source_inputs(self, evidence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        zero = torch.zeros(evidence.shape[0], dtype=evidence.dtype, device=evidence.device)

        def values(value: str, difference: str | None, count: str, seen: str, absent: str):
            difference_value = zero if difference is None else evidence[:, self._position(difference)]
            return torch.stack(
                (
                    evidence[:, self._position(value)],
                    difference_value,
                    evidence[:, self._position(count)],
                    evidence[:, self._position(seen)],
                    evidence[:, self._position(absent)],
                ),
                dim=1,
            )

        sources = torch.stack(
            (
                values("emp_global_mean", None, "emp_global_log_count", "emp_global_seen", "emp_global_missing"),
                values(
                    "emp_drug_mean_avg",
                    "emp_drug_mean_absdiff",
                    "emp_drug_log_count_min",
                    "emp_drug_seen_min",
                    "emp_drug_missing_min",
                ),
                values(
                    "emp_drug_cell_mean_avg",
                    "emp_drug_cell_mean_absdiff",
                    "emp_drug_cell_log_count_min",
                    "emp_drug_cell_seen_min",
                    "emp_drug_cell_missing_min",
                ),
                values("emp_cell_mean", None, "emp_cell_log_count", "emp_cell_seen", "emp_cell_missing"),
                values("emp_pair_mean", None, "emp_pair_log_count", "emp_pair_seen", "emp_pair_missing"),
            ),
            dim=1,
        )
        available = sources[:, :, 3] > 0.5
        available[:, 0] = True
        return sources, available

    def _availability(self, evidence: torch.Tensor) -> torch.Tensor:
        seen = [
            evidence[:, self._position("emp_drug_seen_min")],
            evidence[:, self._position("emp_drug_cell_seen_min")],
            evidence[:, self._position("emp_cell_seen")],
            evidence[:, self._position("emp_pair_seen")],
        ]
        count = [
            torch.clamp(evidence[:, self._position("emp_drug_log_count_min")] / 5.0, 0.0, 1.0),
            torch.clamp(evidence[:, self._position("emp_drug_cell_log_count_min")] / 5.0, 0.0, 1.0),
            torch.clamp(evidence[:, self._position("emp_cell_log_count")] / 7.0, 0.0, 1.0),
            torch.clamp(evidence[:, self._position("emp_pair_log_count")] / 5.0, 0.0, 1.0),
        ]
        return torch.stack(tuple(seen + count), dim=1)

    def _compact_intrinsic(self, triplets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        drug_a = self.drug_fingerprint[triplets[:, 0]]
        drug_b = self.drug_fingerprint[triplets[:, 1]]
        cell_expression = self.cell_expression[triplets[:, 2]]
        if self.training and self.intrinsic_input_dropout > 0.0:
            drug_a = F.dropout(drug_a, p=self.intrinsic_input_dropout, training=True)
            drug_b = F.dropout(drug_b, p=self.intrinsic_input_dropout, training=True)
            cell_expression = F.dropout(cell_expression, p=self.intrinsic_input_dropout, training=True)
        common_a = self.intrinsic_drug(drug_a)
        common_b = self.intrinsic_drug(drug_b)
        common_cell = self.intrinsic_cell(cell_expression)
        common_sym = 0.5 * (common_a + common_b)
        common_diff = torch.abs(common_a - common_b)
        if self.high_order_enabled:
            compact_blocks = (
                common_sym,
                common_diff,
                common_a * common_b,
                common_cell,
                common_sym * common_cell,
                common_diff * common_cell,
            )
        else:
            compact_blocks = (common_a, common_b, common_sym, common_diff, common_cell, common_cell)
        common_compact = torch.cat(compact_blocks, dim=1)
        if self.anchor_isolated:
            anchor_a = self.anchor_drug(drug_a)
            anchor_b = self.anchor_drug(drug_b)
            anchor_cell = self.anchor_cell(cell_expression)
            anchor_sym = 0.5 * (anchor_a + anchor_b)
            anchor_diff = torch.abs(anchor_a - anchor_b)
            anchor_compact = torch.cat(
                (
                    anchor_sym,
                    anchor_diff,
                    anchor_a * anchor_b,
                    anchor_cell,
                    anchor_sym * anchor_cell,
                    anchor_diff * anchor_cell,
                ),
                dim=1,
            )
        else:
            anchor_compact = common_compact
        return self.intrinsic_fusion(common_compact), anchor_compact

    @staticmethod
    def _masked_mean(tokens: torch.Tensor, available: torch.Tensor) -> torch.Tensor:
        keep = available.to(tokens.dtype).unsqueeze(-1)
        return torch.sum(tokens * keep, dim=1) / torch.clamp_min(torch.sum(keep, dim=1), 1.0)

    def _router(self, source_available: torch.Tensor) -> torch.Tensor:
        if not self.availability_routing:
            return torch.full(
                (source_available.shape[0], len(self.VIEW_NAMES)),
                1.0 / len(self.VIEW_NAMES),
                dtype=torch.float32,
                device=source_available.device,
            )
        drug_seen = source_available[:, 1].to(torch.float32)
        drug_cell_seen = source_available[:, 2].to(torch.float32)
        cell_seen = source_available[:, 3].to(torch.float32)
        pair_seen = source_available[:, 4].to(torch.float32)
        epsilon = self.router_epsilon
        pair_cold = (1.0 - pair_seen) * drug_seen * cell_seen
        if self.training and self.train_pair_cold_inductive:
            pair_cold_rich_score = 0.0
            pair_cold_inductive_score = 1.0
            pair_cold_rank_bonus = 0.0
        else:
            pair_cold_rich_score = self.pair_cold_rich_score
            pair_cold_inductive_score = self.pair_cold_inductive_score
            pair_cold_rank_bonus = self.pair_cold_rank_bonus
        scores = torch.stack(
            (
                pair_seen * cell_seen * drug_seen * drug_cell_seen
                + pair_cold_rich_score * pair_cold
                + epsilon,
                pair_seen * (1.0 - cell_seen) * (1.0 - drug_cell_seen) + epsilon,
                pair_cold_inductive_score * pair_cold + (1.0 - drug_seen) + epsilon,
                torch.full_like(pair_seen, self.router_rank_floor)
                + pair_cold_rank_bonus * pair_cold,
            ),
            dim=1,
        )
        return scores / torch.clamp_min(scores.sum(dim=1, keepdim=True), 1e-8)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        triplets_cpu = inputs[:, :4].long().cpu()
        triplets_device = inputs[:, :4].long().to(inputs.device)
        evidence = inputs[:, 4:].float()
        with torch.no_grad():
            self.base_model.eval()
            base_features = self.base_model.encode_features(triplets_cpu)
        base = base_features["pred"].detach().float()
        drug_a = self.drug_proj(base_features["drug_a_raw"].detach().float())
        drug_b = self.drug_proj(base_features["drug_b_raw"].detach().float())
        pair = self.pair_proj(base_features["pair"].detach().float())
        cell = self.cell_proj(base_features["cell"].detach().float())
        hidden = self.hidden_proj(base_features["hidden"].detach().float())
        intrinsic, compact_features = self._compact_intrinsic(triplets_device)

        source_inputs, source_available = self._source_inputs(evidence)
        source_tokens = self.source_proj(source_inputs) + self.source_embedding.unsqueeze(0)
        latent_index = torch.as_tensor(
            [self._position(column) for column in self.latent_columns],
            dtype=torch.long,
            device=evidence.device,
        )
        latent = self.latent_proj(torch.index_select(evidence, 1, latent_index))
        availability = self._availability(evidence)
        availability_token = self.availability_proj(availability)
        tokens = torch.cat(
            (
                torch.stack((drug_a, drug_b, pair, cell, hidden, intrinsic), dim=1),
                source_tokens,
                latent.unsqueeze(1),
                availability_token.unsqueeze(1),
            ),
            dim=1,
        )
        padding = torch.zeros(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        padding[:, 6:11] = ~source_available
        encoded = self.token_encoder(tokens, src_key_padding_mask=padding)
        encoded_a, encoded_b = encoded[:, 0], encoded[:, 1]
        encoded_pair, encoded_cell = encoded[:, 2], encoded[:, 3]
        encoded_hidden, encoded_intrinsic = encoded[:, 4], encoded[:, 5]
        encoded_sources = encoded[:, 6:11]
        encoded_latent, encoded_availability = encoded[:, 11], encoded[:, 12]
        evidence_representation = self._masked_mean(encoded_sources, source_available)

        encoded_keep = ~padding
        pooled = self._masked_mean(encoded, encoded_keep)
        sym = 0.5 * (encoded_a + encoded_b)
        diff = torch.abs(encoded_a - encoded_b)
        if self.high_order_enabled:
            rich_blocks = (
                pooled,
                sym,
                diff,
                encoded_a * encoded_b,
                encoded_pair,
                encoded_cell,
                encoded_hidden,
                encoded_intrinsic,
                evidence_representation,
                encoded_latent,
                encoded_availability,
                sym * encoded_cell,
                encoded_pair * encoded_cell,
                evidence_representation * encoded_cell,
            )
        else:
            rich_blocks = (
                pooled,
                encoded_a,
                encoded_b,
                encoded_pair,
                encoded_cell,
                encoded_hidden,
                encoded_intrinsic,
                encoded_sources[:, 0],
                encoded_sources[:, 1],
                encoded_sources[:, 2],
                encoded_sources[:, 3],
                encoded_sources[:, 4],
                encoded_latent,
                encoded_availability,
            )
        rich_input = torch.cat(rich_blocks + (base,), dim=1)
        rich_crossed = rich_input
        for layer in self.rich_cross:
            rich_crossed = layer(rich_input, rich_crossed)
        rich_residual = self.rich_bound * torch.tanh(self.rich_view(rich_crossed))
        rich_output = base + rich_residual

        global_center = source_inputs[:, 0, 0:1]
        pair_center = source_inputs[:, 4, 0:1]
        pair_seen = source_available[:, 4:5].to(base.dtype)
        anchor_center = pair_seen * pair_center + (1.0 - pair_seen) * global_center
        anchor_residual = self.anchor_bound * torch.tanh(
            self.anchor_view(torch.cat((compact_features, anchor_center), dim=1))
        )
        anchor_output = anchor_center + anchor_residual

        cold_sym = 0.5 * (drug_a + drug_b)
        cold_diff = torch.abs(drug_a - drug_b)
        nonpair_representation = self._masked_mean(encoded_sources[:, :4], source_available[:, :4])
        if self.high_order_enabled:
            cold_blocks = (
                cold_sym,
                cold_diff,
                drug_a * drug_b,
                cell,
                cold_sym * cell,
                cold_diff * cell,
                (drug_a * drug_b) * cell,
                intrinsic,
                nonpair_representation,
                encoded_latent,
                encoded_availability,
            )
        else:
            cold_blocks = (
                drug_a,
                drug_b,
                cold_sym,
                cold_diff,
                cell,
                intrinsic,
                nonpair_representation,
                encoded_latent,
                encoded_availability,
                encoded_pair,
                encoded_hidden,
            )
        cold_input = torch.cat(cold_blocks + (base, global_center), dim=1)
        cold_crossed = cold_input
        for layer in self.inductive_cross:
            cold_crossed = layer(cold_input, cold_crossed)
        inductive_residual = self.inductive_bound * torch.tanh(self.inductive_view(cold_crossed))
        rank_residual = self.rank_bound * torch.tanh(self.rank_guard(cold_crossed))
        inductive_output = global_center + inductive_residual
        rank_output = base + rank_residual

        view_outputs = torch.cat(
            (rich_output, anchor_output, inductive_output, rank_output), dim=1
        )
        router_weight = self._router(source_available).to(view_outputs.dtype)
        output = torch.sum(router_weight * view_outputs, dim=1, keepdim=True)
        self._last_residual = output - base
        self._last_anchor_residual = anchor_residual
        self._last_router_weight = router_weight
        self._last_view_outputs = view_outputs
        self._last_view_residuals = torch.cat(
            (rich_residual, anchor_residual, inductive_residual, rank_residual), dim=1
        )
        return output

    def regularization_losses(self) -> dict[str, torch.Tensor]:
        if self._last_view_residuals is None:
            zero = next(self.parameters()).new_tensor(0.0)
            return {"residual_l2": zero, "residual_mean_sq": zero}
        residuals = self._last_view_residuals
        return {
            "residual_l2": torch.mean(residuals.square()),
            "residual_mean_sq": torch.mean(residuals, dim=0).square().mean(),
        }

    @property
    def architecture_signature(self) -> dict:
        return {
            "model": type(self).__dict__.get("_checkpoint_model_name", type(self).__name__),
            "token_names": list(self.TOKEN_NAMES),
            "token_dim": self.token_dim,
            "token_count": len(self.TOKEN_NAMES),
            "feature_cols": list(self.feature_cols),
            "source_names": list(self.SOURCE_NAMES),
            "view_names": list(self.VIEW_NAMES),
            "rich_feature_dim": self.rich_feature_dim,
            "anchor_feature_dim": self.anchor_feature_dim,
            "inductive_feature_dim": self.inductive_feature_dim,
            "rich_cross_layers": len(self.rich_cross),
            "inductive_cross_layers": len(self.inductive_cross),
            "bounds": {
                "rich": self.rich_bound,
                "anchor": self.anchor_bound,
                "inductive": self.inductive_bound,
                "rank": self.rank_bound,
            },
            "router": {
                "kind": "fixed_train_only_availability" if self.availability_routing else "uniform_non_availability",
                "epsilon": self.router_epsilon,
                "rank_floor": self.router_rank_floor,
                "pair_cold_rich_score": self.pair_cold_rich_score,
                "pair_cold_inductive_score": self.pair_cold_inductive_score,
                "pair_cold_rank_bonus": self.pair_cold_rank_bonus,
            },
            "base_trainable": False,
            "output_heads": len(self.VIEW_NAMES),
            "all_views_always_executed": True,
            "anchor_isolated": self.anchor_isolated,
            "train_pair_cold_inductive": self.train_pair_cold_inductive,
            "availability_routing": self.availability_routing,
            "high_order_enabled": self.high_order_enabled,
            "mixer_class": self.rich_cross[0].__class__.__name__ if self.rich_cross else None,
        }
