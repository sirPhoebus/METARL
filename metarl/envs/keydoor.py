from typing import Dict, Any, Tuple, Optional, Set, List
from .render import draw_grid


class KeyDoor:
    """Tier-1: Key-Door grid with partial observability.

    - Grid size NxN, agent starts at (0,0), goal at (N-1,N-1)
    - A door at fixed location blocks reaching the goal until the key is picked up.
    - Actions: 0=Right, 1=Down, 2=Left, 3=Up, 4=Pickup
    - Partial obs: returns local window radius=1 around agent, plus has_key.
    """

    ACTIONS = {0: (0, 1), 1: (1, 0), 2: (0, -1), 3: (-1, 0)}

    def __init__(self, size: int = 5, max_steps: int = 80, key_pos: Tuple[int, int] | None = None, door_pos: Tuple[int, int] | None = None, start: Tuple[int, int] | None = None, walls: Optional[Set[Tuple[int,int]]] = None, obs_radius: int = 1):
        self.size = size
        self.max_steps = max_steps
        self.start = start if start is not None else (0, 0)
        self.goal = (size - 1, size - 1)
        self.key_pos = key_pos if key_pos is not None else (0, size - 2)
        self.door_pos = door_pos if door_pos is not None else (size - 2, size - 1)
        self.walls: Set[Tuple[int,int]] = set(walls) if walls else set()
        self.obs_radius = max(0, int(obs_radius))
        self.reset()

    def reset(self) -> Dict[str, Any]:
        self.pos = self.start
        self.steps = 0
        self.has_key = False
        sym = self._sym()
        frame = self._safe_frame(sym)
        info = {"valid_actions": self._valid_actions_from(self.pos)}
        return {"obs": sym, "frame": frame, "done": False, "reward": 0.0, "info": info}

    def _in_bounds(self, x: int, y: int) -> Tuple[int, int]:
        return max(0, min(self.size - 1, x)), max(0, min(self.size - 1, y))

    def _blocked(self, nx: int, ny: int) -> bool:
        # Lock the goal until the key is picked up
        if (nx, ny) == self.goal and not self.has_key:
            return True
        # Optional separate door cell can also block
        if (nx, ny) == self.door_pos and not self.has_key:
            return True
        # Walls always block movement
        if (nx, ny) in self.walls:
            return True
        return False

    def step(self, action: int) -> Dict[str, Any]:
        blocked_attempt = False
        if action in self.ACTIONS:
            dx, dy = self.ACTIONS[action]
            nx, ny = self._in_bounds(self.pos[0] + dx, self.pos[1] + dy)
            if self._blocked(nx, ny):
                blocked_attempt = True
            else:
                self.pos = (nx, ny)
        elif action == 4:  # Pickup
            if self.pos == self.key_pos:
                self.has_key = True

        self.steps += 1
        done = self.pos == self.goal or self.steps >= self.max_steps
        reward = 1.0 if self.pos == self.goal else -0.01
        sym = self._sym()
        frame = self._safe_frame(sym)
        info = {"blocked": blocked_attempt, "valid_actions": self._valid_actions_from(self.pos)}
        return {"obs": sym, "frame": frame, "done": done, "reward": reward, "info": info}

    def _sym(self) -> Dict[str, Any]:
        # Partial observation: local 3x3 window occupancy and flags
        px, py = self.pos
        radius = self.obs_radius
        window = []
        for dx in range(-radius, radius + 1):
            row = []
            for dy in range(-radius, radius + 1):
                x, y = self._in_bounds(px + dx, py + dy)
                cell = {
                    "agent": (x, y) == self.pos,
                    "key": (x, y) == self.key_pos,
                    # Mark goal cell as a door while locked
                    "door": (x, y) == self.goal and not self.has_key,
                    "goal": (x, y) == self.goal,
                    "wall": (x, y) in self.walls,
                }
                row.append(cell)
            window.append(row)
        return {
            "pos": self.pos,
            "has_key": self.has_key,
            "size": self.size,
            "local": window,
            # embed key/door positions for tooling and labeling
            "key_pos": self.key_pos,
            # Expose the goal as the active door position until unlocked (matches MultiKeyDoor)
            "door_pos": self.goal,
            "goal": self.goal,
            "walls": list(self.walls),
        }

    def _render(self, sym: Dict[str, Any]) -> str:
        # Draw door/key/goal/agent
        return draw_grid(
            size=self.size,
            agent=sym["pos"],
            goal=self.goal,
            key=self.key_pos,
            # Visualize the goal as locked until the key is collected
            door=self.goal if not self.has_key else None,
            walls=self.walls,
        )

    def _safe_frame(self, sym: Dict[str, Any]) -> str:
        try:
            return self._render(sym)
        except Exception:
            return ""

    def _valid_actions_from(self, pos: Tuple[int, int]):
        px, py = pos
        valid = []
        # Movement actions 0..3
        for a, (dx, dy) in self.ACTIONS.items():
            nx, ny = self._in_bounds(px + dx, py + dy)
            if (nx, ny) != (px, py) and not self._blocked(nx, ny):
                valid.append(a)
        # Pickup action (4) only valid when on key and not already holding it
        if (px, py) == self.key_pos and not self.has_key:
            valid.append(4)
        return valid

    @staticmethod
    def generate_walls(size: int, exclude: Set[Tuple[int,int]], density: float = 0.1, rng=None) -> Set[Tuple[int,int]]:
        import random as _random
        rng = rng or _random
        cells: List[Tuple[int,int]] = []
        for x in range(size):
            for y in range(size):
                p = (x,y)
                if p in exclude:
                    continue
                cells.append(p)
        rng.shuffle(cells)
        count = int(len(cells) * max(0.0, min(0.9, density)))
        return set(cells[:count])
