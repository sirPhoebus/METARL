from __future__ import annotations
from typing import List, Optional, Tuple, Set, FrozenSet, Dict

import collections
import heapq

from memory.belief_map import BeliefMap, Pos


class MapPlanner:
    def __init__(self, belief: BeliefMap):
        self.belief = belief
        self.last_obj: str | None = None  # 'key' | 'door' | 'frontier' | 'fallback'
        self.lock_order: Optional[List[int]] = None
        self.lock_progress: int = 0
        self.last_agent_pos: Optional[Pos] = None
        self.deadlock_cells: Set[Pos] = set()
        self.direction_deadlocks: Dict[Pos, Set[int]] = {}

    def update_lock_state(self, lock_order: Optional[List[int]], progress: int):
        self.lock_order = lock_order if lock_order else None
        self.lock_progress = max(0, int(progress))

    def _bfs(self, start: Pos, target: Pos, avoid: Set[Pos]) -> Optional[List[Pos]]:
        q = collections.deque([start])
        prev = {start: None}
        while q:
            p = q.popleft()
            if p == target:
                # reconstruct path
                path = []
                cur = p
                while cur is not None:
                    path.append(cur)
                    cur = prev[cur]
                path.reverse()
                return path
            x, y = p
            for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
                nx, ny = x + dx, y + dy
                np = (nx, ny)
                if not (0 <= nx < self.belief.width and 0 <= ny < self.belief.height):
                    continue
                if np in prev:
                    continue
                # Treat recorded deadlock cells as walls
                if np in self.deadlock_cells:
                    continue
                # Allow exploration into unknown cells; block only known walls
                if np in self.belief.walls:
                    continue
                # If neighbor is a block, require that it can be pushed one cell further
                if np in getattr(self.belief, 'blocks', set()):
                    if not self._can_push((nx, ny), dx, dy, avoid):
                        continue
                if np in avoid:
                    continue
                prev[np] = p
                q.append(np)
        return None

    def _nearest_target(self, start: Pos, targets: List[Pos]) -> Optional[Pos]:
        if not targets:
            return None
        # sort by manhattan as heuristic
        sx, sy = start
        targets = sorted(targets, key=lambda t: abs(t[0]-sx)+abs(t[1]-sy))
        return targets[0]

    def next_action(self, agent_pos: Pos) -> int:
        # Action mapping: 0=UP,1=DOWN,2=LEFT,3=RIGHT,4=WAIT,5=INTERACT
        # Objective: allowed-key (by lock order) -> door if all keys collected -> frontier
        # Enumerate known uncollected keys with indices
        forbidden_dirs = self.direction_deadlocks.get(agent_pos, set())
        key_idx_pos = []
        for i, pos in enumerate(self.belief.keys):
            if pos is not None and (i >= len(self.belief.collected) or not self.belief.collected[i]):
                key_idx_pos.append((i, pos))
        # Filter by lock order if present
        keys_known: List[Pos] = []
        if self.lock_order and self.lock_progress < len(self.lock_order):
            want = self.lock_order[self.lock_progress]
            for i, p in key_idx_pos:
                if i == want:
                    keys_known.append(p)
        else:
            keys_known = [p for _, p in key_idx_pos]
        all_collected = all(self.belief.collected) if self.belief.collected else False
        target: Optional[Pos] = None
        if not all_collected and keys_known:
            target = self._nearest_target(agent_pos, keys_known)
            self.last_obj = 'key'
        elif all_collected and self.belief.door is not None:
            target = self.belief.door
            self.last_obj = 'door'
        else:
            # frontier
            fr = self.frontier_targets()
            target = self._nearest_target(agent_pos, fr)
            self.last_obj = 'frontier'
        if target is None:
            return 4
        if target == agent_pos:
            # Interact only for key/door targets; for frontier, just wait and replan
            if self.last_obj in ('key', 'door'):
                return 5
            return 4
        # Avoid hazards and future cells
        avoid = self.belief.hazard_future_cells() | self.deadlock_cells
        # Heavy search: push-aware A* (for key/door targets)
        if self.last_obj in ('key', 'door'):
            astar_act = self._astar_first_action(agent_pos, target, avoid)
            if astar_act is not None and astar_act in forbidden_dirs:
                astar_act = None
            if astar_act is not None:
                self.last_agent_pos = agent_pos
                return astar_act
        # Fallback to lightweight BFS on free/unknown (no pushes through unknown)
        path = self._bfs(agent_pos, target, avoid)
        if path is None or len(path) < 2:
            # Try less strict avoidance
            avoid_now = set(self.belief.current_hazards) | self.deadlock_cells
            path = self._bfs(agent_pos, target, avoid_now)
            if path is None or len(path) < 2:
                # If target was key/door and unreachable, try exploring frontier instead
                fr = self.frontier_targets()
                ftarget = self._nearest_target(agent_pos, fr)
                if ftarget is not None:
                    fpath = self._bfs(agent_pos, ftarget, avoid)
                    if fpath is None or len(fpath) < 2:
                        fpath = self._bfs(agent_pos, ftarget, avoid_now)
                    if fpath is not None and len(fpath) >= 2:
                        self.last_obj = 'frontier'
                        nx, ny = fpath[1]
                        return self._step_from_to(agent_pos, (nx, ny))
                    # Greedy toward frontier if no full path
                    a = self._greedy_safe_step(agent_pos, ftarget, avoid_now or avoid)
                    if a is not None:
                        self.last_obj = 'frontier'
                        return a
                # Greedy safe step towards original target as last resort
                a = self._greedy_safe_step(agent_pos, target, avoid)
                if a is not None:
                    self.last_obj = 'fallback'
                    return a
                a = self._greedy_safe_step(agent_pos, target, avoid_now)
                if a is not None:
                    self.last_obj = 'fallback'
                    return a
                return 4
        # Translate first step to action
        nx, ny = path[1]
        act = self._step_from_to(agent_pos, (nx, ny))
        if act in forbidden_dirs:
            escape = self.escape_step(agent_pos, forbidden_dirs)
            if escape is not None:
                self.last_obj = 'frontier'
                return escape
            return 4
        self.last_agent_pos = agent_pos
        return act

    def frontier_targets(self) -> List[Pos]:
        return [p for p in self.belief.frontier_cells() if p not in self.deadlock_cells]

    def _greedy_safe_step(self, start: Pos, target: Pos, avoid: Set[Pos]) -> Optional[int]:
        # Choose a single step that reduces manhattan distance to target, avoids hazards.
        x, y = start
        tx, ty = target
        candidates: List[Tuple[int, int, int]] = []  # (action, nx, ny)
        moves = [(0, (0, -1)), (1, (0, 1)), (2, (-1, 0)), (3, (1, 0))]
        forbidden = self.direction_deadlocks.get(start, set())
        for a, (dx, dy) in moves:
            if a in forbidden:
                continue
            nx, ny = x + dx, y + dy
            np = (nx, ny)
            if np in avoid:
                continue
            # Allow stepping into unknown cells as long as not a known wall
            if np in self.belief.walls:
                continue
            # If stepping into a block, ensure push feasibility
            if np in getattr(self.belief, 'blocks', set()):
                if not self._can_push((nx, ny), dx, dy, avoid):
                    continue
            # prefer steps that reduce distance
            d0 = abs(tx - x) + abs(ty - y)
            d1 = abs(tx - nx) + abs(ty - ny)
            if d1 <= d0:
                candidates.append((a, nx, ny))
        if not candidates:
            # fallback: take any safe lateral step (even if distance increases), prefer safer and smaller increase
            alt: List[Tuple[int, int, int, int]] = []  # (a, nx, ny, d1)
            for a, (dx, dy) in moves:
                nx, ny = x + dx, y + dy
                np = (nx, ny)
                if np in avoid or np in self.belief.walls or np in self.deadlock_cells:
                    continue
                if np in getattr(self.belief, 'blocks', set()):
                    if not self._can_push((nx, ny), dx, dy, avoid):
                        continue
                d1 = abs(tx - nx) + abs(ty - ny)
                alt.append((a, nx, ny, d1))
            if not alt:
                return None
            haz_fut = self.belief.hazard_future_cells()
            def score(item):
                a, nx, ny, d1 = item
                # prefer farther from hazards, then smaller distance increase
                haz_dist = min(abs(nx - hx) + abs(ny - hy) for (hx, hy) in haz_fut) if haz_fut else 99
                return (-haz_dist, d1)
            alt.sort(key=score)
            best = alt[0]
            return best[0]

    def register_deadlock(self, agent_pos: Pos, action: int):
        dir_map = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}
        if action not in dir_map:
            return
        dx, dy = dir_map[action]
        front = (agent_pos[0] + dx, agent_pos[1] + dy)
        if 0 <= front[0] < self.belief.width and 0 <= front[1] < self.belief.height:
            self.deadlock_cells.add(front)
            push_target = (front[0] + dx, front[1] + dy)
            if 0 <= push_target[0] < self.belief.width and 0 <= push_target[1] < self.belief.height:
                self.deadlock_cells.add(push_target)
        dirs = self.direction_deadlocks.setdefault(agent_pos, set())
        dirs.add(action)
        # prevent unbounded growth by pruning stale entries
        if len(self.direction_deadlocks) > 256:
            self.direction_deadlocks.pop(next(iter(self.direction_deadlocks)))
        self.last_obj = 'frontier'

    def escape_step(self, agent_pos: Pos, forbidden_dirs: Set[int]) -> Optional[int]:
        haz_future = self.belief.hazard_future_cells()
        avoid = haz_future | self.deadlock_cells
        # Try frontier target first
        frontier = self.frontier_targets()
        target = self._nearest_target(agent_pos, frontier)
        if target is not None:
            path = self._bfs(agent_pos, target, avoid)
            if path and len(path) >= 2:
                act = self._step_from_to(agent_pos, path[1])
                if act not in forbidden_dirs:
                    return act
        # fallback: take any safe move not in forbidden dirs
        moves = [(0, (0, -1)), (1, (0, 1)), (2, (-1, 0)), (3, (1, 0))]
        for a, (dx, dy) in moves:
            if a in forbidden_dirs:
                continue
            nx, ny = agent_pos[0] + dx, agent_pos[1] + dy
            if not (0 <= nx < self.belief.width and 0 <= ny < self.belief.height):
                continue
            np = (nx, ny)
            if np in self.belief.walls or np in self.deadlock_cells:
                continue
            if np in getattr(self.belief, 'blocks', set()):
                continue
            if np in haz_future:
                continue
            return a
        return None

    def _step_from_to(self, start: Pos, nxt: Pos) -> int:
        x, y = start
        nx, ny = nxt
        if nx > x:
            return 3
        if nx < x:
            return 2
        if ny > y:
            return 1
        if ny < y:
            return 0
        return 4

    def _can_push(self, block_pos: Pos, dx: int, dy: int, avoid: Set[Pos]) -> bool:
        bx, by = block_pos
        tx, ty = bx + dx, by + dy
        if not (0 <= tx < self.belief.width and 0 <= ty < self.belief.height):
            return False
        tp = (tx, ty)
        # Cannot push into known obstacles/hazards or avoid set
        if tp in self.belief.walls:
            return False
        if tp in getattr(self.belief, 'blocks', set()):
            return False
        if tp in self.belief.current_hazards or tp in avoid or tp in self.deadlock_cells:
            return False
        # Avoid pushing into known door or any known key position
        if self.belief.door is not None and tp == self.belief.door:
            return False
        for kp in self.belief.keys:
            if kp is not None and tp == kp:
                return False
        # Prefer known free target to avoid illegal pushes into unknown
        if tp not in self.belief.free:
            return False
        return True

    # ------------- Push-aware A* search -------------
    def _astar_first_action(self, agent_pos: Pos, target: Pos, avoid: Set[Pos], max_nodes: int = 5000, max_depth: int = 200) -> Optional[int]:
        walls = set(self.belief.walls) | set(self.deadlock_cells)
        hazards_now = set(getattr(self.belief, 'current_hazards', set()))
        hazards_future = set(self.belief.hazard_future_cells())
        # initial blocks from belief
        blocks0: FrozenSet[Pos] = frozenset(getattr(self.belief, 'blocks', set()))
        start = (agent_pos, blocks0)

        def h(pos: Pos) -> int:
            return abs(pos[0] - target[0]) + abs(pos[1] - target[1])

        def neighbors(state: Tuple[Pos, FrozenSet[Pos]]):
            (ax, ay), blocks = state
            bs = set(blocks)
            max_x = self.belief.width
            max_y = self.belief.height
            for dx, dy, act in [(0, -1, 0), (0, 1, 1), (-1, 0, 2), (1, 0, 3)]:
                nx, ny = ax + dx, ay + dy
                np = (nx, ny)
                # bounds
                if not (0 <= nx < max_x and 0 <= ny < max_y):
                    continue
                # hazards avoidance
                if np in hazards_now or np in hazards_future or np in self.deadlock_cells:
                    continue
                # wall blocks
                if np in walls:
                    continue
                # door/key considered as passable for the agent
                # block push
                if np in bs:
                    tx, ty = nx + dx, ny + dy
                    tp = (tx, ty)
                    if not (0 <= tx < max_x and 0 <= ty < max_y):
                        continue
                    if tp in walls or tp in bs or tp in hazards_now or tp in hazards_future or tp in self.deadlock_cells:
                        continue
                    # avoid pushing into known keys/door if known
                    if self.belief.door is not None and tp == self.belief.door:
                        continue
                    blocked = False
                    for kp in self.belief.keys:
                        if kp is not None and tp == kp:
                            blocked = True
                            break
                    if blocked:
                        continue
                    new_blocks = set(bs)
                    new_blocks.remove(np)
                    new_blocks.add(tp)
                    yield (tp if False else (nx, ny), frozenset(new_blocks), act)  # agent occupies np after push
                else:
                    yield ((nx, ny), blocks, act)

        openq: List[Tuple[int, int, Tuple[Pos, FrozenSet[Pos]]]] = []
        g: Dict[Tuple[Pos, FrozenSet[Pos]], int] = {start: 0}
        came: Dict[Tuple[Pos, FrozenSet[Pos]], Tuple[Tuple[Pos, FrozenSet[Pos]], int]] = {}
        f0 = h(agent_pos)
        heapq.heappush(openq, (f0, 0, start))
        visited = 0
        goal_state: Optional[Tuple[Pos, FrozenSet[Pos]]] = None
        while openq and visited < max_nodes:
            _, gc, state = heapq.heappop(openq)
            visited += 1
            pos, blocks = state
            if pos == target:
                goal_state = state
                break
            if gc > max_depth:
                continue
            for npos, nblocks, act in neighbors(state):
                nstate = (npos, nblocks)
                step_cost = 1
                ng = gc + step_cost
                if nstate in g and ng >= g[nstate]:
                    continue
                g[nstate] = ng
                came[nstate] = (state, act)
                heapq.heappush(openq, (ng + h(npos), ng, nstate))

        if goal_state is None:
            return None
        # Reconstruct path to get first action
        path_actions: List[int] = []
        cur = goal_state
        while cur != start:
            prev_state, act = came[cur]
            path_actions.append(act)
            cur = prev_state
        path_actions.reverse()
        return path_actions[0] if path_actions else None
