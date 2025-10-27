from __future__ import annotations
from collections import deque
from typing import Deque

import torch


class EpisodicRetriever:
    """Maintains a small window of recent observations and provides a context vector.

    Context: EMA of recent observations; also provides novelty as 1 - cosine similarity
    between current obs and EMA.
    """

    def __init__(self, obs_dim: int, window: int = 32, ema_alpha: float = 0.1):
        self.obs_dim = obs_dim
        self.buf: Deque[torch.Tensor] = deque(maxlen=window)
        self.ema = None
        self.alpha = ema_alpha

    def observe(self, obs: torch.Tensor):
        self.buf.append(obs.detach().cpu())
        if self.ema is None:
            self.ema = obs.detach().cpu().clone()
        else:
            self.ema = (1 - self.alpha) * self.ema + self.alpha * obs.detach().cpu()

    def context(self, device=None, dtype=None) -> torch.Tensor:
        if self.ema is None:
            return torch.zeros(self.obs_dim, device=device, dtype=dtype)
        return self.ema.to(device=device, dtype=dtype)

    def novelty(self, obs: torch.Tensor) -> float:
        if self.ema is None:
            return 1.0
        v = obs.detach().cpu()
        u = self.ema
        num = torch.dot(v, u)
        den = (v.norm() * u.norm() + 1e-8)
        cos = (num / den).item()
        return float(1.0 - cos)

