from typing import Tuple

import torch
from torch import nn

from .base_zone import ZoneBase


class PlanificationZone(ZoneBase):
    """Temporal decision and sequence modeling using adaptive neurons."""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__(input_dim=input_dim, hidden_dim=hidden_dim, neuron_type='adaptive_lif')
        # Optional: a linear readout or gating mod could be added later
        self.readout = nn.Identity()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        spikes, vec = self.forward_vector(x)
        return spikes, self.readout(vec)

