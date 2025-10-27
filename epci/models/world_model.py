from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim


@dataclass
class WorldModelConfig:
    obs_dim: int
    action_dim: int
    hidden: int = 64
    lr: float = 1e-3


class WorldModel(nn.Module):
    """Tiny deterministic dynamics model: predicts next observation and reward.

    x = [obs, one_hot(action)] -> h -> [delta_obs, reward]
    next_obs = obs + delta_obs (residual)
    """

    def __init__(self, cfg: WorldModelConfig):
        super().__init__()
        self.cfg = cfg
        inp = cfg.obs_dim + cfg.action_dim
        hid = cfg.hidden
        self.net = nn.Sequential(
            nn.Linear(inp, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU(),
        )
        self.head_obs = nn.Linear(hid, cfg.obs_dim)
        self.head_rew = nn.Linear(hid, 1)
        self.head_done = nn.Linear(hid, 1)
        self.opt = optim.Adam(self.parameters(), lr=cfg.lr)

    def forward(self, obs: torch.Tensor, action_onehot: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = torch.cat([obs, action_onehot], dim=-1)
        h = self.net(z)
        delta = self.head_obs(h)
        rew = self.head_rew(h).squeeze(-1)
        done_logit = self.head_done(h).squeeze(-1)
        next_obs = obs + delta
        done_prob = torch.sigmoid(done_logit)
        return next_obs, rew, done_prob

    def step_train(self, obs: torch.Tensor, action: torch.Tensor, next_obs: torch.Tensor, reward: torch.Tensor, done: torch.Tensor | None = None) -> float:
        B = obs.size(0)
        onehot = torch.nn.functional.one_hot(action.long(), num_classes=self.cfg.action_dim).float()
        pred_next, pred_rew, pred_done = self.forward(obs, onehot)
        loss_obs = torch.mean((pred_next - next_obs) ** 2)
        loss_rew = torch.mean((pred_rew - reward) ** 2)
        if done is not None:
            loss_done = torch.nn.functional.binary_cross_entropy(pred_done, done.float())
        else:
            loss_done = 0.0 * loss_rew
        loss = loss_obs + loss_rew + loss_done
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return float(loss.item())
