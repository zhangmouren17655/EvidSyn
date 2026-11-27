"""EvidSyn model with support-conditioned response gating."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .fusion import SupportConditionedFusionModel


class EvidSyn(SupportConditionedFusionModel):
    _checkpoint_model_name = "G35ResponseInputTrustModel"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.history_trust_raw_strength = nn.Parameter(torch.zeros(3))
        self.history_trust_bias = nn.Parameter(torch.zeros(()))
        # Apply trust to response values and retain support counts and availability.
        mask = [
            column.startswith("latent_") or column.endswith("_mean")
            or column.endswith("_mean_avg") or column.endswith("_mean_absdiff")
            for column in self.feature_cols
        ]
        self.register_buffer("response_content_mask", torch.tensor(mask), persistent=False)
        self._last_history_trust = None

    def attenuate_response_inputs(self, inputs: torch.Tensor) -> torch.Tensor:
        evidence = inputs[:, 4:].float()
        sources, available = super()._source_inputs(evidence)
        pair_mean = sources[:, 4, 0]
        strength = F.softplus(self.history_trust_raw_strength)
        score = (
            self.history_trust_bias + strength[0] * sources[:, 4, 2]
            - strength[1] * torch.abs(pair_mean - sources[:, 0, 0])
            - strength[2] * torch.abs(pair_mean - sources[:, 1, 0])
        )
        applies = available[:, 4] & ~available[:, 3] & ~available[:, 2]
        trust = torch.where(applies, F.hardsigmoid(score), 1.0)
        self._last_history_trust = trust
        scale = torch.where(self.response_content_mask.unsqueeze(0), trust.unsqueeze(1), 1.0)
        return torch.cat((inputs[:, :4], evidence * scale), dim=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return super().forward(self.attenuate_response_inputs(inputs))

    @property
    def architecture_signature(self) -> dict:
        signature = dict(super().architecture_signature)
        signature["history_trust"] = {
            "kind": "response_input_support_agreement_gate",
            "scope": "pair_seen and not cell_seen and not drug_cell_seen",
            "inputs": ["emp_pair_log_count", "abs(pair_mean-global_mean)", "abs(pair_mean-drug_mean_avg)"],
            "activation": "hardsigmoid", "strength_transform": "softplus",
            "initial_raw_strength": [0.0, 0.0, 0.0], "initial_bias": 0.0,
            "trainable_parameters": 4,
            "content_fields": [c for c, selected in zip(self.feature_cols, self.response_content_mask.tolist()) if selected],
            # Values recorded in the historical architecture signature.
            "router": "unchanged_G33", "counts_and_availability": "unchanged_G33",
        }
        return signature
