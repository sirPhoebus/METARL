from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional

import torch

from envs.gridworld import GridworldEnv, GridworldConfig


class GameAdapter:
    """Protocol for game ↔ agent interface."""

    def reset(self) -> torch.Tensor:
        raise NotImplementedError

    def observe(self) -> torch.Tensor:
        raise NotImplementedError

    def to_stimulus(self, obs: torch.Tensor) -> torch.Tensor:
        return obs  # default: already a flat vector

    def act(self, action_index: int) -> Tuple[torch.Tensor, float, bool, dict]:
        raise NotImplementedError

    @property
    def stimulus_dim(self) -> int:
        raise NotImplementedError

    @property
    def actions(self) -> List[str]:
        raise NotImplementedError


@dataclass
class GridworldAdapterConfig:
    size: tuple[int, int] | int = 4


class GridworldAdapter(GameAdapter):
    ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT", "WAIT", "INTERACT"]

    def __init__(self, cfg: Optional[GridworldAdapterConfig] = None):
        self.cfg = cfg or GridworldAdapterConfig()
        cfg_size = self.cfg.size
        if isinstance(cfg_size, int):
            dims = (cfg_size, cfg_size)
        else:
            dims = tuple(cfg_size)  # type: ignore[arg-type]
        self.env = GridworldEnv(GridworldConfig(size=dims))
        self._obs = None

    @property
    def stimulus_dim(self) -> int:
        return self.env.obs_dim

    @property
    def actions(self) -> List[str]:
        return list(self.ACTIONS)

    def reset(self) -> torch.Tensor:
        obs, _ = self.env.reset()
        self._obs = obs
        return obs

    def observe(self) -> torch.Tensor:
        return self._obs

    def act(self, action_index: int) -> Tuple[torch.Tensor, float, bool, dict]:
        obs, rew, done, info = self.env.step(action_index)
        self._obs = obs
        return obs, rew, done, info

    def greedy_direction_action(self) -> int:
        return self.env.shortest_direction()

    def at_goal(self) -> bool:
        return self.env.at_goal()

    def at_key(self) -> bool:
        return getattr(self.env, 'at_key', lambda: False)()

    def has_key(self) -> bool:
        return getattr(self.env, 'has_key', lambda: False)()

    # Multi-key helpers
    def uncollected_keys(self):
        keys = getattr(self.env, 'keys', [])
        collected = getattr(self.env, 'collected', [])
        return [k for k, c in zip(keys, collected) if not c]

    def next_direction_to(self, target):
        return getattr(self.env, '_next_direction_bfs', lambda t: self.greedy_direction_action())(target)
    
    # --- Simple ASCII renderer for real-time visualization ---
    def render_ascii(self) -> str:
        width = getattr(self.env, 'width', None)
        height = getattr(self.env, 'height', None)
        if width is None or height is None:
            width = height = getattr(self.env, 'n')
        # Build a grid of characters
        grid = [["." for _ in range(width)] for _ in range(height)]
        ax, ay = self.env.agent
        gx, gy = self.env.goal
        # Key, if present
        keys = getattr(self.env, 'keys', [])
        collected = getattr(self.env, 'collected', [])
        for (kx, ky), c in zip(keys, collected):
            if not c:
                grid[ky][kx] = "K"
        # Walls
        for (wx, wy) in getattr(self.env, 'walls', set()):
            grid[wy][wx] = "#"
        # Hazards
        for (hx, hy) in getattr(self.env, 'hazards', []):
            grid[hy][hx] = "X"
        # Door/goal
        if (ax, ay) == (gx, gy):
            if getattr(self.env, 'cfg', None) and getattr(self.env.cfg, 'use_key_door', False):
                # Show success star when at door; reward only triggers on interact
                grid[ay][ax] = "*"
            else:
                grid[ay][ax] = "*"
        else:
            grid[gy][gx] = "D" if getattr(self.env.cfg, 'use_key_door', False) else "G"
            grid[ay][ax] = "A"
        border = "+" + "--" * width + "+"
        lines = [border]
        for y in range(height):
            lines.append("| " + " ".join(grid[y]) + " |")
        lines.append(border)
        # Legend and coordinates
        if getattr(self.env.cfg, 'use_key_door', False):
            have = sum(1 for c in collected if c)
            total = len(collected)
            lines.append(f"A=agent, D=door, K=keys, #=wall, X=hazard, *=at target  (keys {have}/{total})")
        else:
            lines.append(f"A=agent, G=goal, *=success  (size={width}x{height})")
        return "\n".join(lines)
