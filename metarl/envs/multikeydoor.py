from typing import Dict, Any, Tuple, Optional, Set, List
from .render import draw_grid


class MultiKeyDoor:
    """Multi-key KeyDoor variant with simple global observability.

    - Grid size NxN, agent starts at (0,0), goal at (N-1,N-1)
    - K keys placed on the grid; door considered passable only after all collected
    - Optional lock_order is advisory for planners; env allows collecting in any order
    - Actions: 0=Right, 1=Down, 2=Left, 3=Up, 4=Pickup
    - Observation: includes keys list and collected flags
    """

    ACTIONS = {0: (0, 1), 1: (1, 0), 2: (0, -1), 3: (-1, 0)}

    def __init__(
        self,
        *,
        size: int = 10,
        max_steps: int = 500,
        start: Tuple[int, int] | None = None,
        keys: Optional[List[Tuple[int, int]]] = None,
        lock_order: Optional[List[int]] = None,
        walls: Optional[Set[Tuple[int, int]]] = None,
        obs_radius: int = 1,
    ):
        self.size = int(size)
        self.max_steps = int(max_steps)
        self.start = start if start is not None else (0, 0)
        self.goal = (self.size - 1, self.size - 1)
        # Place K keys; default: up to 4 keys along top-right border
        if keys is None:
            ks: List[Tuple[int, int]] = []
            for i in range(min(4, self.size)):
                x = i
                y = max(0, self.size - 2)
                ks.append((x, y))
            keys = ks
        self.keys: List[Tuple[int, int]] = list(keys)
        self.collected: List[bool] = [False] * len(self.keys)
        self.lock_order = list(lock_order) if lock_order else None
        self.walls: Set[Tuple[int, int]] = set(walls) if walls else set()
        self.obs_radius = max(0, int(obs_radius))
        self.reset()

    def reset(self) -> Dict[str, Any]:
        self.pos = self.start
        self.steps = 0
        # keep current collected state if needed? fresh episode resets
        self.collected = [False] * len(self.keys)
        sym = self._sym()
        frame = self._safe_frame(sym)
        info = {"valid_actions": self._valid_actions_from(self.pos)}
        return {"obs": sym, "frame": frame, "done": False, "reward": 0.0, "info": info}

    def _in_bounds(self, x: int, y: int) -> Tuple[int, int]:
        return max(0, min(self.size - 1, x)), max(0, min(self.size - 1, y))

    def _blocked(self, nx: int, ny: int) -> bool:
        # Goal cell acts as door; only pass once all keys collected
        if (nx, ny) == self.goal and not all(self.collected):
            return True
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
        elif action == 4:  # Pickup any key on current tile
            for i, kpos in enumerate(self.keys):
                if not self.collected[i] and self.pos == kpos:
                    self.collected[i] = True
                    break

        self.steps += 1
        done = (self.pos == self.goal and all(self.collected)) or self.steps >= self.max_steps
        reward = 1.0 if (self.pos == self.goal and all(self.collected)) else -0.01
        sym = self._sym()
        frame = self._safe_frame(sym)
        info = {"blocked": blocked_attempt, "valid_actions": self._valid_actions_from(self.pos)}
        return {"obs": sym, "frame": frame, "done": done, "reward": reward, "info": info}

    def _sym(self) -> Dict[str, Any]:
        # Provide observation with local window (radius obs_radius)
        px, py = self.pos
        r = self.obs_radius
        window = []
        for dx in range(-r, r + 1):
            row = []
            for dy in range(-r, r + 1):
                x, y = self._in_bounds(px + dx, py + dy)
                cell = {
                    "agent": (x, y) == self.pos,
                    "key": any((x, y) == kp and not self.collected[i] for i, kp in enumerate(self.keys)),
                    "door": (x, y) == self.goal and not all(self.collected),
                    "goal": (x, y) == self.goal,
                    "wall": (x, y) in self.walls,
                }
                row.append(cell)
            window.append(row)
        return {
            "pos": self.pos,
            "size": self.size,
            "goal": self.goal,
            "keys": list(self.keys),
            "collected": list(self.collected),
            "walls": list(self.walls),
            "local": window,
            # For single-key compatibility fields
            "has_key": all(self.collected),
            "key_pos": next((p for p, c in zip(self.keys, self.collected) if not c), None),
            "door_pos": self.goal,
        }

    def _render(self, sym: Dict[str, Any]) -> str:
        # Use base draw_grid (draw first uncollected key for compatibility)
        key_pos = next((p for p, c in zip(self.keys, self.collected) if not c), None)
        return draw_grid(
            size=self.size,
            agent=sym["pos"],
            goal=self.goal,
            key=key_pos,
            door=None if all(self.collected) else self.goal,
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
        for a, (dx, dy) in self.ACTIONS.items():
            nx, ny = self._in_bounds(px + dx, py + dy)
            if (nx, ny) != (px, py) and not self._blocked(nx, ny):
                valid.append(a)
        # Pickup valid if on any uncollected key
        if any((not c and self.pos == kp) for kp, c in zip(self.keys, self.collected)):
            valid.append(4)
        return valid
