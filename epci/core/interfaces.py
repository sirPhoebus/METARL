import torch
from dataclasses import dataclass
from typing import Literal, Optional

from neurons import SpikeEncoder


@dataclass
class BridgeConfig:
    # Controls how spikes are summarized into continuous vectors
    decode_method: Literal['rate', 'ema'] = 'rate'
    ema_tau: float = 10.0


class SpikeVectorBridge:
    """Utility to convert between spike trains and continuous vectors.

    - Intra-zone: spike tensors are passed as-is
    - Inter-zone: convert spikes -> vector and vector -> spikes
    """

    def __init__(self, encoder: Optional[SpikeEncoder] = None, bridge_cfg: Optional[BridgeConfig] = None):
        self.encoder = encoder or SpikeEncoder()
        self.cfg = bridge_cfg or BridgeConfig()

    def spikes_to_vector(self, spikes: torch.Tensor) -> torch.Tensor:
        """Convert `[B, T, D]` spikes to `[B, D]` vector.

        - 'rate' uses spike count rate over time
        - 'ema' uses exponential moving average across timesteps
        """
        if spikes.dim() != 3:
            raise ValueError("Expected spikes with shape [batch, timesteps, dim]")
        if self.cfg.decode_method == 'rate':
            return self.encoder.decode_spike_count(spikes)
        elif self.cfg.decode_method == 'ema':
            # EMA across time
            b, t, d = spikes.shape
            ema = torch.zeros(b, d, device=spikes.device, dtype=spikes.dtype)
            alpha = 1.0 / max(self.cfg.ema_tau, 1.0)
            for i in range(t):
                ema = (1 - alpha) * ema + alpha * spikes[:, i, :]
            return ema
        else:
            raise ValueError(f"Unknown decode_method: {self.cfg.decode_method}")

    def vector_to_spikes(self, vector: torch.Tensor, method: Optional[Literal['poisson','rate','latency']] = None) -> torch.Tensor:
        """Encode `[B, D]` vector to `[B, T, D]` spikes using SpikeEncoder."""
        if vector.dim() != 2:
            raise ValueError("Expected vector with shape [batch, dim]")
        return self.encoder(vector, method=method)

