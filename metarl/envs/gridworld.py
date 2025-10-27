import random
from typing import Tuple, Dict, Any
from .render import draw_grid

class GridWorld:
    """Minimal Tier-0 gridworld: 4x4, start at (0,0), goal at (3,3)."""
    ACTIONS = {0: (0,1), 1: (1,0), 2: (0,-1), 3: (-1,0)}  # R, D, L, U

    def __init__(self, size: int = 4, max_steps: int = 50, start: Tuple[int, int] | None = None):
        self.size = size
        self.start = start if start is not None else (0, 0)
        self.goal = (size-1, size-1)
        self.max_steps = max_steps
        self.reset()

    def reset(self) -> Dict[str, Any]:
        self.pos = self.start
        self.steps = 0
        sym = self._sym()
        frame = self._render(sym)
        info = {"valid_actions": self._valid_actions_from(self.pos)}
        return {"obs": sym, "frame": frame, "done": False, "reward": 0.0, "info": info}

    def step(self, action: int) -> Dict[str, Any]:
        dx, dy = self.ACTIONS.get(action, (0,0))
        nx = max(0, min(self.size-1, self.pos[0] + dx))
        ny = max(0, min(self.size-1, self.pos[1] + dy))
        self.pos = (nx, ny)
        self.steps += 1
        done = self.pos == self.goal or self.steps >= self.max_steps
        reward = 1.0 if self.pos == self.goal else -0.01
        sym = self._sym()
        frame = self._render(sym)
        info = {"valid_actions": self._valid_actions_from(self.pos)}
        return {"obs": sym, "frame": frame, "done": done, "reward": reward, "info": info}

    def _sym(self):
        return {"pos": self.pos, "goal": self.goal, "size": self.size}

    def _render(self, sym: Dict[str, Any]) -> str:
        # draw grid, agent=blue, goal=red
        return draw_grid(
            size=self.size,
            agent=sym["pos"],
            goal=sym["goal"],
        )

    def _valid_actions_from(self, pos: Tuple[int, int]):
        px, py = pos
        valid = []
        for a, (dx, dy) in self.ACTIONS.items():
            nx = max(0, min(self.size-1, px + dx))
            ny = max(0, min(self.size-1, py + dy))
            if (nx, ny) != (px, py):
                valid.append(a)
        return valid
