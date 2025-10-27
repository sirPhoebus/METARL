from typing import Any, Dict, List, Tuple, Optional
from collections import deque
import heapq


class Teacher:
    """Scripted teacher for simple tasks.

    - GridWorld: greedy to goal
    - KeyDoor: go to key, pickup, then go to goal
    """

    def demos(self, env_ctor, k: int = 1, max_steps: int = 50) -> List[Dict[str, Any]]:
        """Generate k demonstration trajectories with timeout protection."""
        out: List[Dict[str, Any]] = []
        successful_demos = 0
        
        for demo_idx in range(k):
            env = env_ctor()
            s = env.reset()
            done = s["done"]
            steps = 0
            demo_start_idx = len(out)
            
            while not done and steps < max_steps:
                a = self._act(env, s["obs"])  # type: ignore[arg-type]
                ns = env.step(a)
                out.append({"obs": s["obs"], "act": a})
                s = ns
                done = ns["done"]
                steps += 1
            
            if steps >= max_steps:
                # Remove failed demo from output
                out = out[:demo_start_idx]
                print(f"  Demo {demo_idx+1}/{k}: TIMEOUT after {max_steps} steps")
            elif done:
                successful_demos += 1
                print(f"  Demo {demo_idx+1}/{k}: SUCCESS in {steps} steps")
        
        if successful_demos == 0:
            print(f"  All {k} demos failed - configuration may be unsolvable")
        else:
            print(f"  Collected {successful_demos}/{k} successful demos")
        
        return out

    def act_for_obs(self, env: Any, obs: Dict[str, Any]) -> int:
        return self._act(env, obs)

    def _act(self, env: Any, obs: Dict[str, Any]) -> int:
        name = env.__class__.__name__
        if name == "GridWorld":
            return self._next_action_gridworld(obs)
        if name == "KeyDoor":
            return self._next_action_keydoor(obs)
        # default
        return 0

    # ----- GridWorld optimal via A* (Manhattan) -----
    def _next_action_gridworld(self, obs: Dict[str, Any]) -> int:
        size: int = int(obs.get("size", 4))
        start: Tuple[int, int] = tuple(obs.get("pos", (0, 0)))  # type: ignore[assignment]
        goal: Tuple[int, int] = tuple(obs.get("goal", (size - 1, size - 1)))  # type: ignore[assignment]
        if start == goal:
            return 0
        path = self._astar_path(size, start, goal, blocked=None)
        if len(path) >= 2:
            return self._action_from_step(path[0], path[1])
        return self._greedy_fallback(start, goal)

    # ----- KeyDoor optimal via A*: to key (pickup) then to goal, door blocks until key -----
    def _next_action_keydoor(self, obs: Dict[str, Any]) -> int:
        size: int = int(obs.get("size", 5))
        pos: Tuple[int, int] = tuple(obs.get("pos", (0, 0)))  # type: ignore[assignment]
        has_key: bool = bool(obs.get("has_key", False))
        key_pos: Tuple[int, int] = tuple(obs.get("key_pos", (0, 0)))  # type: ignore[assignment]
        door_pos: Tuple[int, int] = tuple(obs.get("door_pos", (size - 2, size - 1)))  # type: ignore[assignment]
        goal: Tuple[int, int] = (size - 1, size - 1)
        # Get walls from observation if present
        walls_list = obs.get("walls", [])
        walls = set(tuple(w) for w in walls_list) if walls_list else set()  # type: ignore[misc]

        if not has_key:
            if pos == key_pos:
                return 4  # Pickup
            # find shortest path to key avoiding door cell and walls
            blocked = walls | {door_pos}
            path = self._astar_path(size, pos, key_pos, blocked=blocked)
            if len(path) >= 2:
                return self._action_from_step(path[0], path[1])
            # fallback greedy toward key
            return self._greedy_fallback(pos, key_pos)
        else:
            # has key: door is passable, but walls still block
            path = self._astar_path(size, pos, goal, blocked=walls)
            if len(path) >= 2:
                return self._action_from_step(path[0], path[1])
            return self._greedy_fallback(pos, goal)

    # ----- Utilities -----
    def _neighbors(self, size: int, p: Tuple[int, int]) -> List[Tuple[int, int]]:
        x, y = p
        cand = [(x, y + 1), (x + 1, y), (x, y - 1), (x - 1, y)]
        out: List[Tuple[int, int]] = []
        for nx, ny in cand:
            if 0 <= nx < size and 0 <= ny < size:
                out.append((nx, ny))
        return out

    def _astar_path(
        self,
        size: int,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        blocked: Optional[set] = None,
    ) -> List[Tuple[int, int]]:
        blocked = blocked or set()
        def h(p: Tuple[int, int]) -> int:
            return abs(p[0] - goal[0]) + abs(p[1] - goal[1])

        open_heap: List[Tuple[int, Tuple[int, int]]] = []
        heapq.heappush(open_heap, (h(start), start))
        came_from: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
        g_score: Dict[Tuple[int, int], int] = {start: 0}
        closed: set = set()

        while open_heap:
            _, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            if current == goal:
                break
            closed.add(current)
            for nb in self._neighbors(size, current):
                if nb in blocked or nb in closed:
                    continue
                tentative_g = g_score[current] + 1
                if tentative_g < g_score.get(nb, 1_000_000_000):
                    came_from[nb] = current
                    g_score[nb] = tentative_g
                    f = tentative_g + h(nb)
                    heapq.heappush(open_heap, (f, nb))

        if goal not in came_from:
            return [start]
        # reconstruct path
        path = []
        cur: Optional[Tuple[int, int]] = goal
        while cur is not None:
            path.append(cur)
            cur = came_from.get(cur)
        path.reverse()
        return path

    def _action_from_step(self, a: Tuple[int, int], b: Tuple[int, int]) -> int:
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        if (dx, dy) == (0, 1):
            return 0  # Right
        if (dx, dy) == (1, 0):
            return 1  # Down
        if (dx, dy) == (0, -1):
            return 2  # Left
        if (dx, dy) == (-1, 0):
            return 3  # Up
        return 0

    def _greedy_fallback(self, pos: Tuple[int, int], goal: Tuple[int, int]) -> int:
        px, py = pos
        gx, gy = goal
        if px < gx:
            return 1
        if px > gx:
            return 3
        if py < gy:
            return 0
        if py > gy:
            return 2
        return 0
