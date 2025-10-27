from dataclasses import dataclass
from typing import Tuple, List, Optional, Set
import random
import torch

# Global gameplay knobs for turrets (modifiable at runtime)
GLOBAL_TURRET_PERIOD = 6
GLOBAL_TURRET_DURATION = 2


@dataclass
class GridworldConfig:
    size: tuple[int, int] | int = 4  # grid size (set to 20 in demo)
    width: Optional[int] = None
    height: Optional[int] = None
    max_steps: Optional[int] = 50  # None disables step cap
    use_key_door: bool = True  # require picking a key(s) before opening the goal door
    num_keys: int = 4          # number of keys to collect (colors)
    wall_density: float = 0.15 # fraction of cells that are walls
    hazards: int = 2           # moving hazards count
    hazards_move: bool = True
    hazards_move_every: int = 1  # move hazards every N agent steps (>=1)
    vision_radius: Optional[int] = None  # None = full observability; else Chebyshev radius for fog-of-war
    blocks: int = 0            # number of pushable blocks
    lock_order: Optional[List[int]] = None  # required key order by color index (0..num_keys-1)
    turrets: int = 0           # number of static shooter turrets
    turret_period: int = GLOBAL_TURRET_PERIOD
    turret_duration: int = GLOBAL_TURRET_DURATION
    # Multi-agent avatars
    num_agents: int = 1


class GridworldEnv:
    """Minimal gridworld: agent moves to a goal on an NxN grid.

    - Observation:
        if use_key_door:
            concat: one-hot(agent), one-hot(door), one-hot(keys x K), walls mask, hazards mask, has_keys bits (K)
            dims = (2 + K + 2) * N*N + K
        else:
            concat: one-hot(agent), one-hot(goal) -> 2*N*N
    - Actions: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT, 4=WAIT, 5=INTERACT
    - Reward: +1 only when INTERACT at goal; -1 on hazard collision; 0 otherwise
    - Episode ends on INTERACT at goal or max_steps (if enabled)
    """

    def __init__(self, cfg: GridworldConfig | None = None, seed: int | None = None):
        self.cfg = cfg or GridworldConfig()
        self.rng = random.Random(seed)
        self.width, self.height = self._resolve_size()
        self.area = self.width * self.height
        # Keep cfg.size synchronized for downstream consumers expecting tuple
        try:
            self.cfg.size = (self.width, self.height)
            self.cfg.width = self.width
            self.cfg.height = self.height
        except Exception:
            pass
        # Multi-agent containers (alias `agent` -> first entry)
        try:
            self.num_agents = max(1, int(getattr(self.cfg, 'num_agents', 1)))
        except Exception:
            self.num_agents = 1
        self.agents: List[Tuple[int, int]] = []
        self.agent: Tuple[int, int] = (0, 0)
        self.reset()

    def _resolve_size(self) -> tuple[int, int]:
        size = getattr(self.cfg, 'size', 4)
        width = getattr(self.cfg, 'width', None)
        height = getattr(self.cfg, 'height', None)
        if width is None or height is None:
            if isinstance(size, (tuple, list)) and len(size) == 2:
                width, height = size
            else:
                width = height = size
        w = max(1, int(width))
        h = max(1, int(height))
        return (w, h)

    def _rand_cell(self) -> tuple[int, int]:
        return (self.rng.randrange(self.width), self.rng.randrange(self.height))

    @property
    def obs_dim(self) -> int:
        cells = self.width * self.height
        if self.cfg.use_key_door:
            K = max(0, int(self.cfg.num_keys))
            # agent + door + keys[K] + walls + hazards + blocks + has_keys[K]
            base = (2 + K + 3) * cells + K
            if self.cfg.vision_radius is not None:
                base += cells  # visibility mask layer
            return base
        base = 2 * cells  # agent + goal
        if self.cfg.vision_radius is not None:
            base += cells
        return base

    def reset(self) -> Tuple[torch.Tensor, dict]:
        self.steps = 0
        # Randomize locations, ensure they differ
        self.agent = self._rand_cell()
        while True:
            self.goal = self._rand_cell()
            if self.goal != self.agent:
                break
        # Walls generation with simple connectivity retries
        self.walls: Set[Tuple[int, int]] = set()
        if self.cfg.use_key_door and self.cfg.wall_density > 0:
            self._gen_walls()
        # Keys and hazards
        if self.cfg.use_key_door:
            self.keys: List[Tuple[int, int]] = []
            K = max(0, int(self.cfg.num_keys))
            for _ in range(K):
                while True:
                    k = self._rand_cell()
                    if k != self.agent and k != self.goal and k not in self.walls and k not in self.keys:
                        self.keys.append(k)
                        break
            self.collected: List[bool] = [False] * K
            # Order enforcement
            if self.cfg.lock_order is not None:
                # sanitize
                self.order = [int(x) for x in self.cfg.lock_order if 0 <= int(x) < K]
                # if invalid, fall back to sequential
                if len(self.order) != K:
                    self.order = list(range(K))
            else:
                self.order = list(range(K))
            self.order_progress = 0
        else:
            self.keys = []
            self.collected = []
            self.order = []
            self.order_progress = 0
        # Hazards
        self.hazards: List[Tuple[int, int]] = []
        H = max(0, int(self.cfg.hazards)) if self.cfg.use_key_door else 0
        for _ in range(H):
            while True:
                h = self._rand_cell()
                if h not in self.walls and h != self.agent and h != self.goal and h not in self.keys and h not in self.hazards:
                    self.hazards.append(h)
                    break
        # Pushable blocks
        self.blocks: Set[Tuple[int, int]] = set()
        B = max(0, int(getattr(self.cfg, 'blocks', 0)))
        for _ in range(B):
            attempts = 0
            while attempts < 100:
                attempts += 1
                b = self._rand_cell()
                if b not in self.walls and b != self.agent and b != self.goal and b not in self.keys and b not in self.hazards and b not in self.blocks:
                    self.blocks.add(b)
                    break
        # Shooter turrets (static)
        self.turrets: List[Tuple[int, int]] = []
        self.turret_phase: List[int] = []
        T = max(0, int(getattr(self.cfg, 'turrets', 0)))
        for _ in range(T):
            attempts = 0
            while attempts < 200:
                attempts += 1
                t = self._rand_cell()
                if t not in self.walls and t != self.agent and t != self.goal and t not in self.keys and t not in self.hazards and t not in self.blocks and t not in self.turrets:
                    self.turrets.append(t)
                    per = max(1, int(getattr(self.cfg, 'turret_period', GLOBAL_TURRET_PERIOD)))
                    self.turret_phase.append(self.rng.randrange(per))
                    break
        # Place additional agents if requested
        self.agents = [self.agent]
        extra = max(0, int(getattr(self, 'num_agents', 1)) - 1)
        for _ in range(extra):
            attempts = 0
            while attempts < 200:
                attempts += 1
                a = self._rand_cell()
                if a == self.goal:
                    continue
                if a in self.walls or a in self.blocks or a in self.hazards or a in self.turrets or a in self.keys:
                    continue
                if a in self.agents:
                    continue
                self.agents.append(a)
                break
        return self._obs(), {}

    # ------- Multi-agent helpers -------
    def obs_for(self, i: int) -> torch.Tensor:
        i = max(0, min(int(i), max(0, len(getattr(self, 'agents', [])) - 1)))
        # Temporarily alias first-agent to i for observation construction
        saved = getattr(self, 'agent', None)
        try:
            if getattr(self, 'agents', None):
                self.agent = self.agents[i]
            return self._obs()
        finally:
            if saved is not None:
                self.agent = saved
    
    def obs_for_fast(self, i: int) -> dict:
        """Lightweight observation focused on visible subset for fog-of-war.
        Returns a dict with sets/positions to update beliefs without building large tensors.
        Keys: visible (set[(x,y)]), door (pos|None), keys (list[pos|None]), collected (list[bool]),
              walls (set[(x,y)] in visible), hazards (set[(x,y)] in visible), blocks (set[(x,y)] in visible)
        """
        i = max(0, min(int(i), max(0, len(getattr(self, 'agents', [])) - 1)))
        # Alias agent to i
        saved = getattr(self, 'agent', None)
        try:
            if getattr(self, 'agents', None):
                self.agent = self.agents[i]
            ax, ay = self.agent
            r = int(self.cfg.vision_radius) if self.cfg.vision_radius is not None else None
            if r is None:
                # Full visibility; return full sets (still cheap compared to tensors)
                visible = {(x, y) for y in range(self.height) for x in range(self.width)}
            else:
                visible = set()
                for y in range(max(0, ay - r), min(self.height, ay + r + 1)):
                    for x in range(max(0, ax - r), min(self.width, ax + r + 1)):
                        if max(abs(x - ax), abs(y - ay)) <= r:
                            visible.add((x, y))
            # Door and keys (only if use_key_door)
            door = self.goal if not self.cfg.use_key_door else self.goal
            keys = []
            collected = []
            if self.cfg.use_key_door:
                for k, c in zip(self.keys, self.collected):
                    collected.append(bool(c))
                    keys.append(k if (not c and k in visible) else None)
            # Subset walls/blocks/hazards to visible
            walls = set(p for p in self.walls if p in visible)
            blocks = set(p for p in self.blocks if p in visible)
            hazards = set(p for p in self.hazards if p in visible)
            return {
                'visible': visible,
                'door': (door if door in visible else None),
                'keys': keys,
                'collected': collected,
                'walls': walls,
                'hazards': hazards,
                'blocks': blocks,
            }
        finally:
            if saved is not None:
                self.agent = saved

    def step_multi(self, actions: List[int]) -> Tuple[List[torch.Tensor], float, bool, dict]:
        # Apply each action for corresponding agent. Others beyond list WAIT.
        acts = list(actions)
        if len(acts) < len(getattr(self, 'agents', [self.agent])):
            acts += [4] * (len(self.agents) - len(acts))
        else:
            acts = acts[: len(self.agents)]

        # Move agents sequentially using internal step logic per-agent
        # Save current main agent
        saved = self.agent
        total_reward = 0.0
        done = False
        info: dict = {}
        # Execute move for each agent by swapping alias and calling single-agent logic
        for idx, a in enumerate(acts):
            try:
                self.agent = self.agents[idx]
            except Exception:
                self.agent = saved
            # Reuse a slimmed-down portion of step movement
            ax, ay = self.agent
            def try_move(dx: int, dy: int):
                nonlocal ax, ay
                nx, ny = ax + dx, ay + dy
                if not (0 <= nx < self.width and 0 <= ny < self.height):
                    return
                np = (nx, ny)
                if np in self.walls or np in getattr(self, 'turrets', []):
                    return
                # Avoid stepping into other agents' cells
                occupied = set(getattr(self, 'agents', [self.agent]))
                occupied.discard((ax, ay))
                if np in occupied:
                    return
                if np in self.blocks:
                    bx, by = nx + dx, ny + dy
                    if not (0 <= bx < self.width and 0 <= by < self.height):
                        return
                    bp = (bx, by)
                    if bp in self.walls or bp in self.blocks or bp in self.hazards:
                        return
                    if self.cfg.use_key_door and (bp in self.keys or bp == self.goal):
                        return
                    if bp in getattr(self, 'turrets', []):
                        return
                    self.blocks.remove(np)
                    self.blocks.add(bp)
                ax, ay = nx, ny
                self.agent = (ax, ay)
                try:
                    self.agents[idx] = self.agent
                except Exception:
                    pass
            if a == 0 and ay > 0:
                try_move(0, -1)
            elif a == 1 and ay < self.height - 1:
                try_move(0, 1)
            elif a == 2 and ax > 0:
                try_move(-1, 0)
            elif a == 3 and ax < self.width - 1:
                try_move(1, 0)
            elif a == 4:
                pass
            elif a == 5:
                pass

        # After moving all, apply interaction, hazards, and termination once
        self.steps += 1
        # Key collection for any interacting agent
        if self.cfg.use_key_door:
            for ag_idx, a in enumerate(acts):
                if a != 5:
                    continue
                for k_idx, k in enumerate(self.keys):
                    if not self.collected[k_idx] and self.agents[ag_idx] == k:
                        if self.order:
                            expected = self.order[self.order_progress]
                            if k_idx != expected:
                                break
                            self.order_progress = min(self.order_progress + 1, len(self.order))
                        self.collected[k_idx] = True
                        info['picked_key_index'] = k_idx
                        info['picked_by_agent'] = ag_idx
                        break
        # Success if any interacting agent is on goal and keys constraint satisfied
        if not done and any(a == 5 and self.agents[i] == self.goal for i, a in enumerate(acts)) and (not self.cfg.use_key_door or all(self.collected)):
            total_reward = 1.0
            done = True
            info['term_reason'] = 'success'
        # Hazards move cadence
        if self.cfg.use_key_door and self.cfg.hazards_move and not done:
            every = max(1, int(getattr(self.cfg, 'hazards_move_every', 1)))
            if self.steps % every == 0:
                self._move_hazards()
        # Collisions with hazards or turret beams
        if not done and any(p in self.hazards for p in self.agents):
            total_reward = -1.0
            done = True
            info['term_reason'] = 'hazard_collision'
        if not done:
            beams = self._turret_fire_cells(offset=0)
            if any(tuple(p) in beams for p in self.agents):
                total_reward = -1.0
                done = True
                info['term_reason'] = 'turret_hit'
        if self.cfg.max_steps is not None and self.steps >= self.cfg.max_steps and not done:
            done = True
            info['term_reason'] = 'max_steps'
        # Context
        if self.cfg.use_key_door:
            info['keys_collected'] = int(sum(1 for c in self.collected if c))
            info['keys_total'] = int(len(self.collected))
        # Restore alias
        self.agent = saved
        # Build per-agent observations
        obs_list = [self.obs_for(i) for i in range(len(self.agents))]
        return obs_list, total_reward, done, info

    def step_multi_fast(self, actions: List[int], return_obs: bool = False) -> Tuple[List[torch.Tensor] | None, float, bool, dict]:
        """Like step_multi but avoids building heavy per-agent observations.
        If return_obs is False (default), returns None for obs list.
        """
        acts = list(actions)
        if len(acts) < len(getattr(self, 'agents', [self.agent])):
            acts += [4] * (len(self.agents) - len(acts))
        else:
            acts = acts[: len(self.agents)]

        saved = self.agent
        total_reward = 0.0
        done = False
        info: dict = {}
        for idx, a in enumerate(acts):
            try:
                self.agent = self.agents[idx]
            except Exception:
                self.agent = saved
            ax, ay = self.agent
            def try_move(dx: int, dy: int):
                nonlocal ax, ay
                nx, ny = ax + dx, ay + dy
                if not (0 <= nx < self.width and 0 <= ny < self.height):
                    return
                np = (nx, ny)
                if np in self.walls or np in getattr(self, 'turrets', []):
                    return
                occupied = set(getattr(self, 'agents', [self.agent]))
                occupied.discard((ax, ay))
                if np in occupied:
                    return
                if np in self.blocks:
                    bx, by = nx + dx, ny + dy
                    if not (0 <= bx < self.width and 0 <= by < self.height):
                        return
                    bp = (bx, by)
                    if bp in self.walls or bp in self.blocks or bp in self.hazards:
                        return
                    if self.cfg.use_key_door and (bp in self.keys or bp == self.goal):
                        return
                    if bp in getattr(self, 'turrets', []):
                        return
                    self.blocks.remove(np)
                    self.blocks.add(bp)
                ax, ay = nx, ny
                self.agent = (ax, ay)
                try:
                    self.agents[idx] = self.agent
                except Exception:
                    pass
            if a == 0 and ay > 0:
                try_move(0, -1)
            elif a == 1 and ay < self.height - 1:
                try_move(0, 1)
            elif a == 2 and ax > 0:
                try_move(-1, 0)
            elif a == 3 and ax < self.width - 1:
                try_move(1, 0)
            elif a == 4:
                pass
            elif a == 5:
                pass

        self.steps += 1
        if self.cfg.use_key_door:
            for ag_idx, a in enumerate(acts):
                if a != 5:
                    continue
                for k_idx, k in enumerate(self.keys):
                    if not self.collected[k_idx] and self.agents[ag_idx] == k:
                        if self.order:
                            expected = self.order[self.order_progress]
                            if k_idx != expected:
                                break
                            self.order_progress = min(self.order_progress + 1, len(self.order))
                        self.collected[k_idx] = True
                        info['picked_key_index'] = k_idx
                        info['picked_by_agent'] = ag_idx
                        break
        if not done and any(a == 5 and self.agents[i] == self.goal for i, a in enumerate(acts)) and (not self.cfg.use_key_door or all(self.collected)):
            total_reward = 1.0
            done = True
            info['term_reason'] = 'success'
        if self.cfg.use_key_door and self.cfg.hazards_move and not done:
            every = max(1, int(getattr(self.cfg, 'hazards_move_every', 1)))
            if self.steps % every == 0:
                self._move_hazards()
        if not done and any(p in self.hazards for p in self.agents):
            total_reward = -1.0
            done = True
            info['term_reason'] = 'hazard_collision'
        if not done:
            beams = self._turret_fire_cells(offset=0)
            if any(tuple(p) in beams for p in self.agents):
                total_reward = -1.0
                done = True
                info['term_reason'] = 'turret_hit'
        if self.cfg.max_steps is not None and self.steps >= self.cfg.max_steps and not done:
            done = True
            info['term_reason'] = 'max_steps'
        if self.cfg.use_key_door:
            info['keys_collected'] = int(sum(1 for c in self.collected if c))
            info['keys_total'] = int(len(self.collected))
        self.agent = saved
        if return_obs:
            obs_list = [self.obs_for(i) for i in range(len(self.agents))]
            return obs_list, total_reward, done, info
        return None, total_reward, done, info

    def step(self, action: int) -> Tuple[torch.Tensor, float, bool, dict]:
        ax, ay = self.agent
        info: dict = {}
        def try_move(dx: int, dy: int):
            nonlocal ax, ay
            nx, ny = ax + dx, ay + dy
            if not (0 <= nx < self.width and 0 <= ny < self.height):
                return
            np = (nx, ny)
            # Wall blocks movement
            if np in self.walls:
                return
            # Turret cells are impassable
            if np in getattr(self, 'turrets', []):
                return
            # Push block if present
            if np in self.blocks:
                bx, by = nx + dx, ny + dy
                if not (0 <= bx < self.width and 0 <= by < self.height):
                    return
                bp = (bx, by)
                # target must be empty of walls/blocks/hazards/keys/door
                if bp in self.walls or bp in self.blocks or bp in self.hazards:
                    return
                if self.cfg.use_key_door and (bp in self.keys or bp == self.goal):
                    return
                if bp in getattr(self, 'turrets', []):
                    return
                # push
                self.blocks.remove(np)
                self.blocks.add(bp)
            # Move agent
            ax, ay = nx, ny
            self.agent = (ax, ay)

        if action == 0 and ay > 0:      # UP
            try_move(0, -1)
        elif action == 1 and ay < self.height - 1:  # DOWN
            try_move(0, 1)
        elif action == 2 and ax > 0:    # LEFT
            try_move(-1, 0)
        elif action == 3 and ax < self.width - 1:  # RIGHT
            try_move(1, 0)
        elif action == 4:
            # WAIT: do nothing (hazards may still move)
            pass
        elif action == 5:
            # INTERACT: handled below
            pass
        self.steps += 1
        at_goal = self.agent == self.goal
        done = False
        reward = 0.0
        # Immediate collision: agent stepped onto a hazard's current cell
        if self.agent in self.hazards:
            reward = -1.0
            done = True
            info['term_reason'] = 'hazard_collision'
        # Collect keys (respect lock order if provided)
        if not done and action == 5 and self.cfg.use_key_door:
            for i, k in enumerate(self.keys):
                if not self.collected[i] and self.agent == k:
                    # If lock order enforced, ensure this is the next required key
                    if self.order:
                        expected = self.order[self.order_progress]
                        if i != expected:
                            # wrong key, ignore interaction
                            break
                        self.order_progress = min(self.order_progress + 1, len(self.order))
                    self.collected[i] = True
                    info['picked_key_index'] = i
        # Open door if all keys collected
        if not done and action == 5 and at_goal and (not self.cfg.use_key_door or all(self.collected)):
            reward = 1.0
            done = True
            info['term_reason'] = 'success'
        # Move hazards
        if self.cfg.use_key_door and self.cfg.hazards_move and not done:
            every = max(1, int(getattr(self.cfg, 'hazards_move_every', 1)))
            # Move hazards only on specified cadence
            if self.steps % every == 0:
                self._move_hazards()
        # Check hazard collision after they move (hazard moved onto agent)
        if not done and self.agent in self.hazards:
            reward = -1.0
            done = True
            info['term_reason'] = 'hazard_collision'
        # Check turret beams (active this step)
        if not done and self._agent_in_active_beam():
            reward = -1.0
            done = True
            info['term_reason'] = 'turret_hit'
        if self.cfg.max_steps is not None and self.steps >= self.cfg.max_steps:
            done = True
            if 'term_reason' not in info:
                info['term_reason'] = 'max_steps'
        # Add context
        if self.cfg.use_key_door:
            info['keys_collected'] = int(sum(1 for c in self.collected if c))
            info['keys_total'] = int(len(self.collected))
        info['agent_pos'] = tuple(self.agent)
        info['goal_pos'] = tuple(self.goal)
        return self._obs(), reward, done, info

    def _obs(self) -> torch.Tensor:
        # One-hot positions
        cells = self.width * self.height
        ah = torch.zeros(cells)
        gh = torch.zeros(cells)
        aidx = self.agent[1] * self.width + self.agent[0]
        gidx = self.goal[1] * self.width + self.goal[0]
        ah[aidx] = 1.0
        gh[gidx] = 1.0
        # Compute visibility mask (flattened) if using fog-of-war
        vis = None
        if self.cfg.vision_radius is not None:
            r = int(self.cfg.vision_radius)
            vis_grid = torch.zeros(self.height, self.width)
            ax, ay = self.agent
            for y in range(max(0, ay - r), min(self.height, ay + r + 1)):
                for x in range(max(0, ax - r), min(self.width, ax + r + 1)):
                    if max(abs(x - ax), abs(y - ay)) <= r:
                        vis_grid[y, x] = 1.0
            vis = vis_grid.flatten()
        if self.cfg.use_key_door:
            layers: List[torch.Tensor] = [ah, gh]
            # keys
            for i, k in enumerate(self.keys):
                kh = torch.zeros(cells)
                if not self.collected[i]:
                    kidx = k[1] * self.width + k[0]
                    kh[kidx] = 1.0
                layers.append(kh)
            # walls, hazards, and blocks masks
            wall = torch.zeros(cells)
            for (wx, wy) in self.walls:
                wall[wy * self.width + wx] = 1.0
            for (tx, ty) in getattr(self, 'turrets', []):
                wall[ty * self.width + tx] = 1.0
            haz = torch.zeros(cells)
            for (hx, hy) in self.hazards:
                haz[hy * self.width + hx] = 1.0
            blk = torch.zeros(cells)
            for (bx, by) in self.blocks:
                blk[by * self.width + bx] = 1.0
            layers.append(wall)
            layers.append(haz)
            layers.append(blk)
            # keys collected bits
            flags = torch.tensor([1.0 if c else 0.0 for c in self.collected], dtype=torch.float32)
            vec = torch.cat(layers + [flags], dim=0)
            if vis is not None:
                # Do not mask the final flags vector; mask only grid-based layers
                grid_len = (2 + len(self.keys) + 3) * cells
                masked = vec.clone()
                # apply mask to each grid-length chunk
                start = 0
                while start < grid_len:
                    masked[start:start + cells] *= vis
                    start += cells
                # append visibility layer
                masked = torch.cat([masked, vis], dim=0)
                return masked
            return vec
        # Simple case without keys
        vec = torch.cat([ah, gh], dim=0)
        if vis is not None:
            masked = vec.clone()
            masked *= torch.cat([vis, vis], dim=0)
            masked = torch.cat([masked, vis], dim=0)
            return masked
        return vec

    def shortest_direction(self) -> int:
        # Backward compatibility: simple greedy to next objective
        target = self._current_objective()
        if target is None:
            return 4  # WAIT
        return self._next_direction_bfs(target)

    def at_goal(self) -> bool:
        return self.agent == self.goal

    def at_key(self) -> bool:
        if not self.cfg.use_key_door:
            return False
        for i, k in enumerate(self.keys):
            if not self.collected[i] and self.agent == k:
                return True
        return False

    def has_key(self) -> bool:
        if not self.cfg.use_key_door:
            return False
        # All keys must be collected
        return all(self.collected) if self.collected else False

    # -------------- Internal utilities --------------
    def _gen_walls(self):
        # Randomly place walls avoiding agent/goal and ensuring connectivity to door
        attempts = 0
        total_cells = self.width * self.height
        target_walls = int(self.cfg.wall_density * total_cells)
        while attempts < 50:
            attempts += 1
            walls = set()
            for _ in range(target_walls):
                w = self._rand_cell()
                if w in (self.agent, self.goal):
                    continue
                walls.add(w)
            # Connectivity: ensure agent can reach goal ignoring keys/hazards
            if self._reachable(self.agent, self.goal, walls):
                self.walls = walls
                return
        self.walls = set()

    def _reachable(self, start: Tuple[int, int], target: Tuple[int, int], walls: Set[Tuple[int, int]]) -> bool:
        from collections import deque
        q = deque([start])
        seen = {start}
        while q:
            x, y = q.popleft()
            if (x, y) == target:
                return True
            for nx, ny in [(x, -1 + y), (x, 1 + y), (x - 1, y), (x + 1, y)]:
                np = (nx, ny)
                if not (0 <= nx < self.width and 0 <= ny < self.height):
                    continue
                if np in seen:
                    continue
                if np in walls or np in getattr(self, 'turrets', []):
                    continue
                seen.add(np)
                q.append(np)
        return False

    def _neighbors(self, pos: Tuple[int, int]) -> List[Tuple[int, int]]:
        x, y = pos
        cand = [(x, y - 1), (x, y + 1), (x - 1, y), (x + 1, y)]
        ok = []
        blocks = getattr(self, 'blocks', set())
        turrets = set(getattr(self, 'turrets', []))
        for nx, ny in cand:
            # Treat blocks as obstacles for pathfinding; pushing is not modeled in BFS
            if 0 <= nx < self.width and 0 <= ny < self.height and (nx, ny) not in self.walls and (nx, ny) not in blocks and (nx, ny) not in turrets:
                ok.append((nx, ny))
        return ok

    def _move_hazards(self):
        new_h = []
        for (hx, hy) in self.hazards:
            moves = self._neighbors((hx, hy))
            # Avoid moving onto door or keys when possible
            moves = [m for m in moves if m != self.goal and m not in self.keys]
            if moves:
                new_h.append(self.rng.choice(moves))
            else:
                new_h.append((hx, hy))
        self.hazards = new_h

    def _hazard_future_cells(self) -> Set[Tuple[int, int]]:
        fut: Set[Tuple[int, int]] = set()
        for (hx, hy) in self.hazards:
            fut.add((hx, hy))
            for nx, ny in self._neighbors((hx, hy)):
                # Consider potential positions hazards could occupy next
                if (nx, ny) != self.goal and (nx, ny) not in self.keys:
                    fut.add((nx, ny))
        return fut

    def _current_objective(self) -> Optional[Tuple[int, int]]:
        if not self.cfg.use_key_door:
            return self.goal
        # Next uncollected key; then door
        for i, k in enumerate(self.keys):
            if not self.collected[i]:
                return k
        return self.goal

    def _next_direction_bfs(self, target: Tuple[int, int]) -> int:
        # BFS to target avoiding walls and hazard positions with lookahead (future cells)
        from collections import deque
        dirs = [(0, -1), (0, 1), (-1, 0), (1, 0)]  # UP, DOWN, LEFT, RIGHT
        start = self.agent
        if start == target:
            return 5  # INTERACT when on target tile
        def bfs(avoid: Set[Tuple[int, int]]):
            q = deque([start])
            prev = {start: None}
            while q:
                p = q.popleft()
                if p == target:
                    return prev
                x, y = p
                for (dx, dy) in dirs:
                    nx, ny = x + dx, y + dy
                    np = (nx, ny)
                    if not (0 <= nx < self.width and 0 <= ny < self.height):
                        continue
                    if np in prev:
                        continue
                    if np in self.walls:
                        continue
                    if np in avoid:
                        continue
                    prev[np] = p
                    q.append(np)
            return prev
        # First try with future hazard avoidance + turret beams (current and next tick)
        avoid1 = set(self.hazards) | self._hazard_future_cells() | self._turret_fire_cells(offset=0) | self._turret_fire_cells(offset=1)
        prev = bfs(avoid1)
        # If unreachable, relax to avoid current hazards only
        if target not in prev:
            avoid2 = set(self.hazards) | self._turret_fire_cells(offset=0)
            prev = bfs(avoid2)
        if target not in prev:
            # fallback greedy with safety
            ax, ay = self.agent
            tx, ty = target
            candidates = []
            if tx > ax:
                candidates.append(3)
            if tx < ax:
                candidates.append(2)
            if ty > ay:
                candidates.append(1)
            if ty < ay:
                candidates.append(0)
            # Pick the first safe candidate
            haz_future = self._hazard_future_cells() | self._turret_fire_cells(offset=0)
            for a in candidates:
                dx, dy = [(0, -1), (0, 1), (-1, 0), (1, 0)][a]
                nx, ny = ax + dx, ay + dy
                np = (nx, ny)
                blocks = getattr(self, 'blocks', set())
                if 0 <= nx < self.width and 0 <= ny < self.height and np not in self.walls and np not in blocks and np not in haz_future:
                    return a
            return 4  # WAIT if nothing safe
        # Reconstruct first step
        cur = target
        while prev[cur] and prev[cur] != start:
            cur = prev[cur]
        # Map first move to action index
        sx, sy = start
        cx, cy = cur
        if cx > sx:
            return 3
        if cx < sx:
            return 2
        if cy > sy:
            return 1
        if cy < sy:
            return 0
        return 4

    # -------------- Turrets --------------
    def _turret_active(self, i: int, step_offset: int = 0) -> bool:
        turrets = getattr(self, 'turrets', [])
        if i < 0 or i >= len(turrets):
            return False
        per = max(1, int(getattr(self.cfg, 'turret_period', GLOBAL_TURRET_PERIOD)))
        dur = max(1, int(getattr(self.cfg, 'turret_duration', GLOBAL_TURRET_DURATION)))
        phase = int(self.turret_phase[i]) if i < len(getattr(self, 'turret_phase', [])) else 0
        t = (self.steps + step_offset + phase) % per
        return t < dur

    def _turret_fire_cells(self, offset: int = 0) -> Set[Tuple[int, int]]:
        cells: Set[Tuple[int, int]] = set()
        turrets = getattr(self, 'turrets', [])
        for i, (tx, ty) in enumerate(turrets):
            if not self._turret_active(i, step_offset=offset):
                continue
            # Fire along row and column until blocked by walls/blocks
            # Up
            y = ty - 1
            while y >= 0 and (tx, y) not in self.walls and (tx, y) not in self.blocks:
                cells.add((tx, y))
                y -= 1
            # Down
            y = ty + 1
            while y < self.height and (tx, y) not in self.walls and (tx, y) not in self.blocks:
                cells.add((tx, y))
                y += 1
            # Left
            x = tx - 1
            while x >= 0 and (x, ty) not in self.walls and (x, ty) not in self.blocks:
                cells.add((x, ty))
                x -= 1
            # Right
            x = tx + 1
            while x < self.width and (x, ty) not in self.walls and (x, ty) not in self.blocks:
                cells.add((x, ty))
                x += 1
        return cells

    def active_beam_cells(self) -> List[Tuple[int, int]]:
        return list(self._turret_fire_cells(offset=0))

    def _agent_in_active_beam(self) -> bool:
        return tuple(self.agent) in self._turret_fire_cells(offset=0)

    def beam_cells_offset(self, k: int = 0) -> List[Tuple[int, int]]:
        """Public helper: beam cells at future offset k steps from now (k>=0)."""
        try:
            return list(self._turret_fire_cells(offset=max(0, int(k))))
        except Exception:
            return []
