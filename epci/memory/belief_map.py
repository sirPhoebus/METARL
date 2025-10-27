from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Set, Tuple, Optional


Pos = Tuple[int, int]


@dataclass
class BeliefMap:
    width: int
    height: int
    num_keys: int
    # Known cells: True if we've seen the cell at least once
    known: Set[Pos] = field(default_factory=set)
    free: Set[Pos] = field(default_factory=set)
    walls: Set[Pos] = field(default_factory=set)
    # Hazards: track current visible positions and all-time seen
    current_hazards: Set[Pos] = field(default_factory=set)
    seen_hazards: Set[Pos] = field(default_factory=set)
    keys: List[Optional[Pos]] = field(default_factory=list)
    door: Optional[Pos] = None
    collected: List[bool] = field(default_factory=list)
    blocks: Set[Pos] = field(default_factory=set)
    newly_seen_hazards: Set[Pos] = field(default_factory=set)
    newly_seen_keys: Set[int] = field(default_factory=set)
    newly_seen_door: bool = False

    def __post_init__(self):
        if not self.keys:
            self.keys = [None] * self.num_keys
        if not self.collected:
            self.collected = [False] * self.num_keys

    def update_from_obs(self, obs):
        # Expect flattened layers per envs/gridworld.py with keys and extras and optional visibility at end
        N = self.width * self.height
        idx = 0
        # agent
        ah = obs[idx:idx + N]; idx += N
        # door
        gh = obs[idx:idx + N]; idx += N
        # keys
        key_layers: List[List[float]] = []
        for _ in range(self.num_keys):
            kh = obs[idx:idx + N]; idx += N
            key_layers.append(kh)
        # walls, hazards, blocks
        wall = obs[idx:idx + N]; idx += N
        haz = obs[idx:idx + N]; idx += N
        blk = obs[idx:idx + N]; idx += N
        # flags
        flags = obs[idx:idx + self.num_keys]; idx += self.num_keys
        # visibility if present
        vis = None
        if len(obs) >= idx + N:
            vis = obs[idx:idx + N]

        # Visible indices and positions (favor working on visible subset)
        visible_idx: List[int] = []
        visible: Set[Pos] = set()
        if vis is not None:
            for i, v in enumerate(vis):
                if v > 0.5:
                    if i < N:
                        visible_idx.append(i)
                        visible.add((i % self.width, i // self.width))
        else:
            # full visibility
            visible_idx = list(range(N))
            for i in visible_idx:
                visible.add((i % self.width, i // self.width))

        prev_keys = list(self.keys)
        prev_hazards = set(self.current_hazards)
        prev_door = self.door

        # Update known/free/walls/hazards/door/keys based on visible subset
        self.known |= visible

        def hot_to_pos_visible(h) -> Optional[Pos]:
            mx = -1.0; idxm = -1
            for i in visible_idx:
                v = h[i]
                if v > mx:
                    mx = v; idxm = i
            if mx > 0.5 and idxm >= 0:
                return (idxm % self.width, idxm // self.width)
            return None

        self.newly_seen_hazards.clear()
        self.newly_seen_keys.clear()
        self.newly_seen_door = False

        # Door
        dpos = hot_to_pos_visible(gh)
        if dpos and dpos in visible:
            if prev_door != dpos:
                self.newly_seen_door = True
            self.door = dpos

        # Keys
        for k in range(self.num_keys):
            if flags[k] >= 0.5:
                self.collected[k] = True
                self.keys[k] = None
            else:
                kpos = hot_to_pos_visible(key_layers[k])
                if kpos and kpos in visible:
                    if prev_keys[k] != kpos:
                        self.newly_seen_keys.add(k)
                    self.keys[k] = kpos

        # Walls
        for i in visible_idx:
            if wall[i] > 0.5:
                pos = (i % self.width, i // self.width)
                self.walls.add(pos)

        # Hazards (visible now)
        self.current_hazards.clear()
        for i in visible_idx:
            if haz[i] > 0.5:
                pos = (i % self.width, i // self.width)
                self.current_hazards.add(pos)
                self.seen_hazards.add(pos)
                if pos not in prev_hazards:
                    self.newly_seen_hazards.add(pos)
        # Blocks (visible now)
        self.blocks.clear()
        for i in visible_idx:
            if blk[i] > 0.5:
                pos = (i % self.width, i // self.width)
                self.blocks.add(pos)

    def update_from_fast(self, fast: dict):
        """Fast-path update using env.obs_for_fast payload.
        Expects keys: visible, door, keys, collected, walls, hazards, blocks
        """
        visible = fast.get('visible', set())
        self.known |= visible
        # Door
        dpos = fast.get('door', None)
        if dpos is not None:
            self.door = dpos
        # Keys
        keys = fast.get('keys', [])
        coll = fast.get('collected', [])
        if keys and not self.keys:
            self.keys = [None] * len(keys)
            self.collected = [False] * len(keys)
        for i, pos in enumerate(keys):
            if i < len(self.collected) and i < len(self.keys):
                self.collected[i] = bool(coll[i]) if i < len(coll) else self.collected[i]
                if pos is not None:
                    self.keys[i] = pos
        # Walls/blocks/hazards
        self.walls |= set(fast.get('walls', set()))
        self.blocks |= set(fast.get('blocks', set()))
        self.current_hazards = set(fast.get('hazards', set()))
        self.seen_hazards |= self.current_hazards
        # Free cells among visible that aren't walls/blocks
        for pos in visible:
            if pos not in self.walls and pos not in self.blocks:
                self.free.add(pos)

        # Free cells among visible that aren't walls/blocks
        for pos in visible:
            if pos not in self.walls and pos not in self.blocks:
                self.free.add(pos)

    def uncollected_keys_known(self) -> List[Pos]:
        out: List[Pos] = []
        for k, c in zip(self.keys, self.collected):
            if not c and k is not None:
                out.append(k)
        return out

    def hazard_future_cells(self) -> Set[Pos]:
        fut: Set[Pos] = set(self.current_hazards)
        for (hx, hy) in list(self.current_hazards):
            for nx, ny in [(hx, hy - 1), (hx, hy + 1), (hx - 1, hy), (hx + 1, hy)]:
                if 0 <= nx < self.width and 0 <= ny < self.height:
                    fut.add((nx, ny))
        return fut

    def frontier_cells(self) -> List[Pos]:
        # Free cells adjacent to unknown
        fr: Set[Pos] = set()
        for (x, y) in self.free:
            for nx, ny in [(x, y - 1), (x, y + 1), (x - 1, y), (x + 1, y)]:
                if 0 <= nx < self.width and 0 <= ny < self.height and (nx, ny) not in self.known:
                    fr.add((x, y))
        return list(fr)
