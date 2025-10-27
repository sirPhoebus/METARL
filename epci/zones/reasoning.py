from typing import Tuple

import torch
from torch import nn

from .base_zone import ZoneBase


class ReasoningZone(ZoneBase):
    """Latent abstract representation and pattern inference."""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__(input_dim=input_dim, hidden_dim=hidden_dim, neuron_type='adaptive_lif')
        # Optional: add sparsity or normalization on the latent vector
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        spikes, vec = self.forward_vector(x)
        return spikes, self.norm(vec)

