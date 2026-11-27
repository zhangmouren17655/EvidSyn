from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl

from .model import Net_View1, Net_View2


def _batch_graphs(graphs):
    if isinstance(graphs, dgl.DGLGraph):
        return graphs
    return dgl.batch(graphs)


class Net_View1_DualPool(Net_View1):
    """Graph view with max+mean readout.

    The original Net_View1 uses only max_nodes for graph-level pooling. Dual
    pooling keeps the same output size while exposing both salient local
    activations and average graph context to the downstream NetAdaptive head.
    """

    def __init__(self, model_config, joint_graph):
        super().__init__(model_config, joint_graph)
        h_dim = int(model_config["h_dim"])
        self.dual_readout_fc = nn.Linear(h_dim * 2, h_dim * 2)
        nn.init.kaiming_normal_(self.dual_readout_fc.weight)

    def forward(self, triplets):
        triplets = triplets.long()
        drug_pair_g = self.joint_graph[triplets[:, 3]]
        drug_pair_g = _batch_graphs(drug_pair_g)
        drug_pair_g = drug_pair_g.to(self.device)

        drug_pair_h = drug_pair_g.ndata["feat"].to(torch.float32)
        drug_pair_h = F.elu(self.drug_gcn1(drug_pair_g, drug_pair_h)).flatten(1)
        drug_pair_h = F.elu(self.drug_gcn2(drug_pair_g, drug_pair_h)).flatten(1)
        drug_pair_h = F.elu(self.drug_gcn3(drug_pair_g, drug_pair_h)).flatten(1)
        drug_pair_g.ndata["h"] = drug_pair_h
        max_h = dgl.max_nodes(drug_pair_g, "h")
        mean_h = dgl.mean_nodes(drug_pair_g, "h")
        drug_pair_hg = self.dual_readout_fc(torch.cat((max_h, mean_h), dim=1))
        return self.relu(drug_pair_hg)


class NetAdaptiveTriInteraction(nn.Module):
    """Residual interaction head for cell-conditioned unseen-pair generalization.

    The base NetAdaptive prediction is kept intact. This module reuses the same
    encoders and adds a low-rank symmetric interaction residual: drugA-cell and
    drugB-cell embeddings interact multiplicatively, while the pair-graph view is
    modulated by the cell embedding. The residual head is zero-initialized, so
    training starts exactly from the base model behavior.
    """

    def __init__(
        self,
        model_config,
        joint_graph,
        drug_fp,
        cell,
        model_View1: Net_View1,
        model_View2: Net_View2,
        rank_dim: int = 128,
        residual_bound: float = 4.0,
        view_gate: bool = True,
        view_norm: bool = True,
    ):
        super().__init__()
        h_dim = int(model_config["h_dim"])
        dropout = float(model_config["dropout"])
        in_dim_cell = int(model_config["in_dim_cell"])
        gpu = int(model_config["gpu"])
        self.device = torch.device(gpu) if gpu >= 0 and torch.cuda.is_available() else torch.device("cpu")
        self.output_dim = int(model_config.get("out_dim", 1))
        if self.output_dim != 1:
            raise ValueError("NetAdaptiveTriInteraction is intended for regression only")
        self.cell = torch.Tensor(np.array(cell)).to(self.device)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.residual_bound = float(residual_bound)
        self.model_View1 = model_View1
        self.model_View2_A = model_View2
        self.model_View2_B = model_View2

        self.cell_fc = nn.Linear(in_dim_cell, h_dim)
        self.view1_fc1 = nn.Linear(h_dim * 3, 2048)
        self.view1_fc2 = nn.Linear(2048, 1024)
        self.prediction1 = nn.Linear(1024 * 3, 1024)
        self.prediction2 = nn.Linear(1024, 512)
        self.prediction3 = nn.Linear(512, 128)
        self.out = nn.Linear(128, self.output_dim)
        for layer in [self.cell_fc, self.view1_fc1, self.view1_fc2, self.prediction1, self.prediction2, self.prediction3, self.out]:
            nn.init.kaiming_normal_(layer.weight)

        self.view_norm_enabled = bool(view_norm)
        if self.view_norm_enabled:
            self.view_norm1 = nn.LayerNorm(1024)
            self.view_norm2 = nn.LayerNorm(1024)
            self.view_norm3 = nn.LayerNorm(1024)

        self.view_gate_enabled = bool(view_gate)
        self.pair_view_scale = 1.0
        if self.view_gate_enabled:
            self.view_gate = nn.Sequential(nn.Linear(1024, 256), nn.ReLU(), nn.Linear(256, 1))
            self.view_gate_bias = nn.Parameter(torch.zeros(3))

        rank_dim = int(rank_dim)
        self.drug_rank = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, rank_dim), nn.GELU())
        self.pair_rank = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, rank_dim), nn.GELU())
        self.cell_rank = nn.Sequential(nn.LayerNorm(h_dim), nn.Linear(h_dim, rank_dim), nn.GELU())
        self.residual_head = nn.Sequential(
            nn.LayerNorm(rank_dim * 5),
            nn.Linear(rank_dim * 5, rank_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(rank_dim, 1),
        )
        for module in [self.drug_rank[1], self.pair_rank[1], self.cell_rank[1], self.residual_head[1]]:
            nn.init.kaiming_normal_(module.weight)
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)

    def _norm(self, x1, x2, x3):
        if not self.view_norm_enabled:
            return x1, x2, x3
        return self.view_norm1(x1), self.view_norm2(x2), self.view_norm3(x3)

    def _gate(self, x1, x2, x3):
        if not self.view_gate_enabled:
            return x1, x2, x3
        stack = torch.stack([x1, x2, x3], dim=1)
        logits = self.view_gate(stack).squeeze(-1) + self.view_gate_bias.unsqueeze(0)
        weights = torch.softmax(logits, dim=1) * stack.shape[1]
        stack = stack * weights.unsqueeze(-1)
        return stack[:, 0], stack[:, 1], stack[:, 2]

    def forward(self, triplets):
        triplets = triplets.long()
        c = self.relu(self.cell_fc(self.cell[triplets[:, 2]]))
        pair_h = self.model_View1(triplets)
        x_view1 = torch.cat((pair_h, c), dim=1)
        x_view1 = self.dropout(self.relu(self.view1_fc1(x_view1)))
        x_view1 = self.dropout(self.relu(self.view1_fc2(x_view1)))

        x_a_raw = self.model_View2_A(triplets[:, [0, 2]])
        x_b_raw = self.model_View2_B(triplets[:, [1, 2]])
        x_a = 0.5 * (x_a_raw + x_b_raw)
        x_b = (x_a_raw - x_b_raw).abs()

        x_view1, x_a, x_b = self._norm(x_view1, x_a, x_b)
        x_view1, x_a, x_b = self._gate(x_view1, x_a, x_b)
        if self.pair_view_scale != 1.0:
            x_view1 = x_view1 * self.pair_view_scale
        x = torch.cat((x_view1, x_a, x_b), dim=1)
        h = self.dropout(self.relu(self.prediction1(x)))
        h = self.dropout(self.relu(self.prediction2(h)))
        h = self.dropout(self.relu(self.prediction3(h)))
        base = self.out(h)

        da = self.drug_rank(x_a_raw)
        db = self.drug_rank(x_b_raw)
        p = self.pair_rank(x_view1)
        cr = self.cell_rank(c)
        tri = torch.cat(
            (
                da * db,
                torch.abs(da - db),
                0.5 * (da + db) * cr,
                p * cr,
                p * 0.5 * (da + db),
            ),
            dim=1,
        )
        residual = self.residual_bound * torch.tanh(self.residual_head(tri))
        return base + residual


class NetAdaptive(nn.Module):
    """JointSyn top-level model with symmetric pair fusion and view routing.

    The original JointSyn encoders are kept intact. The adaptation only changes
    the three-view fusion surface: drug A/B views can be represented as
    permutation-invariant sum/difference, each view can be normalized, and a
    small gate can reweight views per sample before the original MLP head.
    """

    def __init__(
        self,
        model_config,
        joint_graph,
        drug_fp,
        cell,
        model_View1: Net_View1,
        model_View2: Net_View2,
        pair_fusion: str = "symmetric",
        view_gate: bool = True,
        view_norm: bool = True,
        pair_view_scale: float = 1.0,
    ):
        super().__init__()
        h_dim = model_config["h_dim"]
        dropout = model_config["dropout"]
        in_dim_cell = model_config["in_dim_cell"]
        gpu = model_config["gpu"]
        self.device = torch.device(gpu) if gpu >= 0 and torch.cuda.is_available() else torch.device("cpu")
        self.output_dim = int(model_config.get("out_dim", 1))
        self.cell = torch.Tensor(np.array(cell)).to(self.device)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        if pair_fusion not in {"concat", "symmetric", "deepset", "ordered_matched"}:
            raise ValueError(f"Unsupported pair_fusion: {pair_fusion}")
        self.pair_fusion = pair_fusion
        self.view_gate_enabled = bool(view_gate)
        self.view_norm_enabled = bool(view_norm)
        self.pair_view_scale = float(pair_view_scale)

        self.model_View1 = model_View1
        self.model_View2_A = model_View2
        self.model_View2_B = model_View2

        self.cell_fc = nn.Linear(in_dim_cell, h_dim)
        self.view1_fc1 = nn.Linear(h_dim * 3, 2048)
        self.view1_fc2 = nn.Linear(2048, 1024)
        for layer in [self.cell_fc, self.view1_fc1, self.view1_fc2]:
            nn.init.kaiming_normal_(layer.weight)

        if self.view_norm_enabled:
            self.view_norm1 = nn.LayerNorm(1024)
            self.view_norm2 = nn.LayerNorm(1024)
            self.view_norm3 = nn.LayerNorm(1024)

        if self.view_gate_enabled:
            self.view_gate = nn.Sequential(nn.Linear(1024, 256), nn.ReLU(), nn.Linear(256, 1))
            self.view_gate_bias = nn.Parameter(torch.zeros(3))

        if self.pair_fusion in {"deepset", "ordered_matched"}:
            self.drug_set_norm = nn.LayerNorm(1024)
            self.drug_set_attention = nn.MultiheadAttention(
                embed_dim=1024, num_heads=4, dropout=float(dropout), batch_first=True
            )
            self.drug_set_out_norm = nn.LayerNorm(1024)
            self.drug_cross = nn.Sequential(
                nn.LayerNorm(1024 * 3),
                nn.Linear(1024 * 3, 1024),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(1024, 1024),
                nn.GELU(),
            )
            nn.init.kaiming_normal_(self.drug_cross[1].weight)
            nn.init.zeros_(self.drug_cross[4].weight)
            nn.init.zeros_(self.drug_cross[4].bias)

        self.prediction1 = nn.Linear(1024 * 3, 1024)
        self.prediction2 = nn.Linear(1024, 512)
        self.prediction3 = nn.Linear(512, 128)
        self.out = nn.Linear(128, self.output_dim)
        for layer in [self.prediction1, self.prediction2, self.prediction3, self.out]:
            nn.init.kaiming_normal_(layer.weight)

    def _norm(self, x1, x2, x3):
        if not self.view_norm_enabled:
            return x1, x2, x3
        return self.view_norm1(x1), self.view_norm2(x2), self.view_norm3(x3)

    def _gate(self, x1, x2, x3):
        if not self.view_gate_enabled:
            return x1, x2, x3
        stack = torch.stack([x1, x2, x3], dim=1)
        logits = self.view_gate(stack).squeeze(-1) + self.view_gate_bias.unsqueeze(0)
        weights = torch.softmax(logits, dim=1) * stack.shape[1]
        stack = stack * weights.unsqueeze(-1)
        return stack[:, 0], stack[:, 1], stack[:, 2]

    def encode_features(self, triplets):
        triplets = triplets.long()
        c = self.relu(self.cell_fc(self.cell[triplets[:, 2]]))
        pair_h = self.model_View1(triplets)
        x_view1 = torch.cat((pair_h, c), dim=1)
        x_view1 = self.dropout(self.relu(self.view1_fc1(x_view1)))
        x_view1 = self.dropout(self.relu(self.view1_fc2(x_view1)))

        x_a_raw = self.model_View2_A(triplets[:, [0, 2]])
        x_b_raw = self.model_View2_B(triplets[:, [1, 2]])
        x_a, x_b = x_a_raw, x_b_raw
        if self.pair_fusion == "symmetric":
            x_a, x_b = 0.5 * (x_a + x_b), (x_a - x_b).abs()
        elif self.pair_fusion in {"deepset", "ordered_matched"}:
            tokens = torch.stack((x_a_raw, x_b_raw), dim=1)
            tokens = self.drug_set_norm(tokens)
            attn, _ = self.drug_set_attention(tokens, tokens, tokens, need_weights=False)
            tokens = self.drug_set_out_norm(tokens + attn)
            if self.pair_fusion == "deepset":
                pooled = tokens.mean(dim=1)
                diff = torch.abs(tokens[:, 0] - tokens[:, 1])
                prod = tokens[:, 0] * tokens[:, 1]
                x_a = pooled
                x_b = self.drug_cross(torch.cat((pooled, diff, prod), dim=1))
            else:
                # Capacity-matched ordered control: retain every DeepSet parameter
                # and operation, but expose slot identity so A/B swapping changes it.
                ordered_a, ordered_b = tokens[:, 0], tokens[:, 1]
                x_a = ordered_a
                x_b = self.drug_cross(
                    torch.cat((ordered_a, ordered_b, ordered_a * ordered_b), dim=1)
                )

        x_view1, x_a, x_b = self._norm(x_view1, x_a, x_b)
        x_view1, x_a, x_b = self._gate(x_view1, x_a, x_b)
        if self.pair_view_scale != 1.0:
            x_view1 = x_view1 * self.pair_view_scale
        x = torch.cat((x_view1, x_a, x_b), dim=1)
        x = self.dropout(self.relu(self.prediction1(x)))
        x = self.dropout(self.relu(self.prediction2(x)))
        x = self.dropout(self.relu(self.prediction3(x)))
        pred = self.out(x)
        return {
            "pred": pred,
            "hidden": x,
            "cell": c,
            "pair": x_view1,
            "drug_a_raw": x_a_raw,
            "drug_b_raw": x_b_raw,
            "drug_sym": x_a,
            "drug_diff": x_b,
        }

    def forward(self, triplets):
        return self.encode_features(triplets)["pred"]
