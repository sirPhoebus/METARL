from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple


Pos = Tuple[int, int]


class SimpleMapper:
    """Lightweight, online visit-count mapper and action bias.

    Tracks visit counts and known/free cells from observations.
    Provides novelty-biased action selection to reduce oscillations.
    No learning; purely runtime memory to augment a policy.
    """

    def __init__(self, size: int):
        self.size = int(size)
        self.visits = [[0 for _ in range(self.size)] for _ in range(self.size)]
        self.known: Set[Pos] = set()
        self.free: Set[Pos] = set()
        self.walls: Set[Pos] = set()
        self.last_pos: Optional[Pos] = None
        self.last_action: Optional[int] = None  # 0=R,1=D,2=L,3=U,4=Pickup

    def update(self, obs: Dict):
        size = int(obs.get("size", self.size))
        if size != self.size:
            # Re-init if size changed
            self.__init__(size)
        pos = tuple(obs.get("pos", (0, 0)))  # type: ignore[assignment]
        x, y = int(pos[0]), int(pos[1])
        # Mark known/free
        self.known.add((x, y))
        walls_list = obs.get("walls", []) or []
        self.walls |= set(tuple(w) if isinstance(w, (list, tuple)) else w for w in walls_list)
        if (x, y) not in self.walls:
            self.free.add((x, y))
        # Expand known/free using local window if present
        local = obs.get("local")
        if isinstance(local, list) and local:
            r = (len(local) - 1) // 2
            # helper clamp
            def clamp(a: int, n: int) -> int:
                return max(0, min(n - 1, a))
            for i, row in enumerate(local):
                for j, cell in enumerate(row):
                    ax = clamp(x + (i - r), self.size)
                    ay = clamp(y + (j - r), self.size)
                    self.known.add((ax, ay))
                    if bool(cell.get("wall", False)):
                        self.walls.add((ax, ay))
                    else:
                        self.free.add((ax, ay))
        # Visit count
        if 0 <= x < self.size and 0 <= y < self.size:
            self.visits[x][y] += 1
        self.last_pos = (x, y)

    def _next_pos(self, pos: Pos, a: int) -> Pos:
        # Env mapping: 0=Right,1=Down,2=Left,3=Up
        dx, dy = {0: (0, 1), 1: (1, 0), 2: (0, -1), 3: (-1, 0)}.get(a, (0, 0))
        nx = max(0, min(self.size - 1, pos[0] + dx))
        ny = max(0, min(self.size - 1, pos[1] + dy))
        return (nx, ny)

    def _neighbors(self, p: Pos) -> List[Pos]:
        x, y = p
        out: List[Pos] = []
        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nx = max(0, min(self.size - 1, x + dx))
            ny = max(0, min(self.size - 1, y + dy))
            if (nx, ny) != (x, y):
                out.append((nx, ny))
        return out

    def frontier_cells(self) -> List[Pos]:
        fr: Set[Pos] = set()
        for (x, y) in self.free:
            for nx, ny in self._neighbors((x, y)):
                if (nx, ny) not in self.known and (nx, ny) not in self.walls:
                    fr.add((x, y))
                    break
        return list(fr)

    def _bfs_path(self, start: Pos, goals: Set[Pos]) -> Optional[List[Pos]]:
        if not goals:
            return None
        from collections import deque
        q = deque([start])
        prev: dict[Pos, Optional[Pos]] = {start: None}
        while q:
            p = q.popleft()
            if p in goals:
                # reconstruct
                path: List[Pos] = []
                cur: Optional[Pos] = p
                while cur is not None:
                    path.append(cur)
                    cur = prev[cur]
                path.reverse()
                return path
            for nb in self._neighbors(p):
                if nb in prev:
                    continue
                if nb in self.walls:
                    continue
                # Restrict BFS to currently known free cells to avoid walking blindly
                if nb not in self.free:
                    continue
                prev[nb] = p
                q.append(nb)
        return None

    def _astar_path(self, start: Pos, goal: Pos) -> Optional[List[Pos]]:
        """A* over known-free cells using Manhattan heuristic. Returns path if found."""
        if start == goal:
            return [start]
        import heapq
        def h(p: Pos) -> int:
            return abs(p[0] - goal[0]) + abs(p[1] - goal[1])
        openq: list[tuple[int, int, Pos]] = []
        g: dict[Pos, int] = {start: 0}
        came: dict[Pos, Pos] = {}
        heapq.heappush(openq, (h(start), 0, start))
        closed: set[Pos] = set()
        while openq:
            f, gc, p = heapq.heappop(openq)
            if p in closed:
                continue
            if p == goal:
                # reconstruct
                path: list[Pos] = [p]
                while p in came:
                    p = came[p]
                    path.append(p)
                path.reverse()
                return path
            closed.add(p)
            for nb in self._neighbors(p):
                if nb in closed:
                    continue
                if nb in self.walls or nb not in self.free:
                    continue
                ng = gc + 1
                if ng < g.get(nb, 1_000_000_000):
                    g[nb] = ng
                    came[nb] = p
                    heapq.heappush(openq, (ng + h(nb), ng, nb))
        return None

    def _route_to(self, start: Pos, target: Pos) -> Optional[int]:
        """Return first action along A* route to target if reachable; fall back to BFS."""
        path = self._astar_path(start, target)
        if not path:
            path = self._bfs_path(start, {target})
        if not path or len(path) < 2:
            return None
        step = path[1]
        dx = step[0] - start[0]
        dy = step[1] - start[1]
        move_to_action = {(0, 1): 0, (1, 0): 1, (0, -1): 2, (-1, 0): 3}
        return move_to_action.get((dx, dy))

    def score_actions(self, probs: List[float], valid: Optional[List[int]], obs: Dict, *, beta: float = 0.6, anti_backtrack: float = 0.4) -> int:
        """Return action index favoring novelty while respecting valid actions.

        probs: policy action probabilities.
        valid: optional list of valid actions from env.
        beta: novelty weight (0=no memory, 1=novelty-dominant).
        anti_backtrack: penalty factor downweighting the immediate reverse of last_action.
        """
        size = int(obs.get("size", self.size))
        if size != self.size:
            self.__init__(size)
        pos = tuple(obs.get("pos", (0, 0)))  # type: ignore[assignment]
        key_here = (obs.get("key_pos") == pos)
        # If pickup valid and standing on a key, prefer pickup
        if valid and 4 in valid and key_here:
            self.last_action = 4
            return 4
        cand = list(range(len(probs)))
        if valid is not None:
            cand = [a for a in cand if a in valid]
        # Hard anti-backtrack: if we just moved in one direction, avoid immediately reversing if any other option exists
        if self.last_action is not None:
            rev = self.last_action ^ 2  # 0<->2, 1<->3
            non_rev = [a for a in cand if a != rev]
            if non_rev:
                cand = non_rev
        # 0) Goal-driven routing: if key (not collected) or door is known, route to it using known-free BFS
        goal = tuple(obs.get("goal", (self.size - 1, self.size - 1)))  # type: ignore[assignment]
        has_key_flag = bool(obs.get("has_key", False))
        key_pos = obs.get("key_pos")
        if not has_key_flag and key_pos is not None:
            try:
                act = self._route_to(pos, tuple(key_pos))  # type: ignore[arg-type]
                if act is not None and (valid is None or act in valid):
                    self.last_action = act
                    return act
            except Exception:
                pass
        if has_key_flag and goal is not None:
            try:
                act = self._route_to(pos, tuple(goal))  # type: ignore[arg-type]
                if act is not None and (valid is None or act in valid):
                    self.last_action = act
                    return act
            except Exception:
                pass
        # 1) Strictly prefer stepping into unknown if available
        unknown_cand: List[int] = []
        for a in cand:
            if a == 4:
                continue
            np = self._next_pos(pos, a)
            if (np not in self.known) and (np not in self.walls):
                unknown_cand.append(a)
        if unknown_cand:
            # Choose the unknown move with highest policy prob (tie-breaker)
            best = max(unknown_cand, key=lambda a: probs[a])
            self.last_action = best
            return best
        # 2) If no adjacent unknown, route to nearest frontier (known cell bordering unknown)
        fr = set(self.frontier_cells())
        if fr:
            # Choose frontier with minimal A* estimate first
            def h(p: Pos) -> int:
                return abs(p[0] - pos[0]) + abs(p[1] - pos[1])
            order = sorted(fr, key=h)
            path = None
            for target in order:
                path = self._astar_path(pos, target)
                if path and len(path) >= 2:
                    break
            if not path:
                path = self._bfs_path(pos, fr)
            if path and len(path) >= 2:
                step = path[1]
                # translate step to action
                dx = step[0] - pos[0]
                dy = step[1] - pos[1]
                move_to_action = {(0, 1): 0, (1, 0): 1, (0, -1): 2, (-1, 0): 3}
                act = move_to_action.get((dx, dy))
                if act is not None and (valid is None or act in valid):
                    self.last_action = act
                    return act
        # Compute novelty scores (lower visit count -> higher score)
        scores: List[Tuple[float, int]] = []
        for a in cand:
            if a == 4:
                base = probs[a]
                novelty = 0.5 if (valid and 4 in valid and key_here) else 0.0
                score = (1 - beta) * base + beta * novelty
            else:
                np = self._next_pos(pos, a)
                vx, vy = np
                v = self.visits[vx][vy] if (0 <= vx < self.size and 0 <= vy < self.size) else 1_000_000
                novelty = 1.0 / float(1 + v)
                base = probs[a]
                score = (1 - beta) * base + beta * novelty
                if self.last_action is not None and ((a ^ 2) == self.last_action):
                    score *= (1.0 - anti_backtrack)
            scores.append((score, a))
        scores.sort(reverse=True)
        best = scores[0][1] if scores else 0
        self.last_action = best
        return best

    def exploration_action(self, probs: List[float], valid: Optional[List[int]], obs: Dict, *, beta: float = 0.7, anti_backtrack: float = 0.5) -> int:
        """Choose an action to maximize exploration only.

        Behavior:
        * If standing on a key and pickup valid, pick it up.
        * Prefer stepping into unknown neighbors.
        * Otherwise, route to the nearest frontier cell.
        * Fall back to novelty-weighted action selection.
        """
        size = int(obs.get("size", self.size))
        if size != self.size:
            self.__init__(size)
        pos = tuple(obs.get("pos", (0, 0)))  # type: ignore[assignment]
        key_here = (obs.get("key_pos") == pos)
        cand = list(range(len(probs)))
        if valid is not None:
            cand = [a for a in cand if a in valid]
        # pickup if on key
        if valid and 4 in valid and key_here:
            self.last_action = 4
            return 4
        # avoid immediate reversal
        if self.last_action is not None:
            rev = self.last_action ^ 2
            non_rev = [a for a in cand if a != rev]
            if non_rev:
                cand = non_rev
        # prefer unknown neighbors
        unknown_cand: List[int] = []
        for a in cand:
            if a == 4:
                continue
            np = self._next_pos(pos, a)
            if (np not in self.known) and (np not in self.walls):
                unknown_cand.append(a)
        if unknown_cand:
            best = max(unknown_cand, key=lambda a: probs[a])
            self.last_action = best
            return best
        # route to nearest frontier
        fr = set(self.frontier_cells())
        if fr:
            def h(p: Pos) -> int:
                return abs(p[0] - pos[0]) + abs(p[1] - pos[1])
            order = sorted(fr, key=h)
            path = None
            for target in order:
                path = self._astar_path(pos, target)
                if path and len(path) >= 2:
                    break
            if not path:
                path = self._bfs_path(pos, fr)
            if path and len(path) >= 2:
                step = path[1]
                dx = step[0] - pos[0]
                dy = step[1] - pos[1]
                move_to_action = {(0, 1): 0, (1, 0): 1, (0, -1): 2, (-1, 0): 3}
                act = move_to_action.get((dx, dy))
                if act is not None and (valid is None or act in valid):
                    self.last_action = act
                    return act
        # novelty-weighted fallback
        scores: List[Tuple[float, int]] = []
        for a in cand:
            if a == 4:
                base = probs[a]
                novelty = 0.0
                score = (1 - beta) * base + beta * novelty
            else:
                np = self._next_pos(pos, a)
                vx, vy = np
                v = self.visits[vx][vy] if (0 <= vx < self.size and 0 <= vy < self.size) else 1_000_000
                novelty = 1.0 / float(1 + v)
                base = probs[a]
                score = (1 - beta) * base + beta * novelty
                if self.last_action is not None and ((a ^ 2) == self.last_action):
                    score *= (1.0 - anti_backtrack)
            scores.append((score, a))
        scores.sort(reverse=True)
        best = scores[0][1] if scores else 0
        self.last_action = best
        return best
