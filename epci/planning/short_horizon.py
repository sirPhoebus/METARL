from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional, Callable

import torch

from models.world_model import WorldModel


@dataclass
class RolloutConfig:
    horizon: int = 5
    gamma: float = 0.99
    num_seqs: int = 64  # random sequences sampled
    intrinsic_scale: float = 0.0  # weight for intrinsic reward (e.g., novelty)
    # CEM parameters
    use_cem: bool = True
    cem_iters: int = 3
    cem_elite_frac: float = 0.2


class ShortHorizonPlanner:
    """Evaluate random action sequences with world model; pick first action of best sequence."""

    def __init__(self, world: WorldModel, action_dim: int, cfg: Optional[RolloutConfig] = None):
        self.world = world
        self.action_dim = action_dim
        self.cfg = cfg or RolloutConfig()

    @torch.no_grad()
    def plan(self, obs: torch.Tensor, intrinsic_reward_fn: Optional[Callable[[torch.Tensor], float]] = None, success_heuristic: Optional[Callable[[torch.Tensor], float]] = None) -> Tuple[int, float]:
        # obs: [D]
        device = obs.device
        D = obs.size(0)
        H = self.cfg.horizon
        N = self.cfg.num_seqs
        gamma = self.cfg.gamma
        
        def eval_seqs(seqs: torch.Tensor) -> torch.Tensor:
            M = seqs.size(0)
            scores = torch.zeros(M, device=device)
            for i in range(M):
                o = obs.unsqueeze(0)
                G = 0.0
                disc = 1.0
                for t in range(H):
                    a = seqs[i, t].view(1)
                    onehot = torch.nn.functional.one_hot(a, num_classes=self.action_dim).float()
                    o, r, d = self.world(o, onehot)
                    G = G + disc * r.squeeze(0)
                    if success_heuristic is not None:
                        G = G + disc * success_heuristic(o.squeeze(0))
                    if intrinsic_reward_fn is not None and self.cfg.intrinsic_scale > 0:
                        G = G + disc * self.cfg.intrinsic_scale * intrinsic_reward_fn(o.squeeze(0))
                    disc *= gamma
                    # Early stop on high done probability
                    if d.item() > 0.5:
                        break
                scores[i] = G
            return scores

        if not self.cfg.use_cem:
            seqs = torch.randint(0, self.action_dim, (N, H), device=device)
            scores = eval_seqs(seqs)
            best_idx = int(torch.argmax(scores).item())
            return int(seqs[best_idx, 0].item()), float(scores[best_idx].item())

        # CEM over categorical per time step
        probs = torch.full((H, self.action_dim), 1.0 / self.action_dim, device=device)
        elite_k = max(1, int(self.cfg.cem_elite_frac * N))
        best_seq = None
        best_score = -1e9
        for it in range(self.cfg.cem_iters):
            # Sample sequences from categorical defined by probs
            seqs = torch.stack([
                torch.multinomial(probs[t], num_samples=N, replacement=True) for t in range(H)
            ], dim=1)  # [N, H]
            scores = eval_seqs(seqs)
            topk = torch.topk(scores, k=elite_k)
            elites = seqs[topk.indices]  # [K, H]
            # Update probs with elite counts per timestep
            for t in range(H):
                counts = torch.bincount(elites[:, t], minlength=self.action_dim).float()
                if counts.sum() > 0:
                    probs[t] = counts / counts.sum()
            # Track best
            if topk.values.max().item() > best_score:
                best_score = topk.values.max().item()
                best_seq = elites[torch.argmax(topk.values)]
        # Choose first action from best sequence
        first_a = int(best_seq[0].item()) if best_seq is not None else int(torch.multinomial(probs[0], 1).item())
        return first_a, float(best_score)
