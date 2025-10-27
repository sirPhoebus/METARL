from __future__ import annotations

from typing import Any, Dict, List, Tuple, Optional, Set
import os
import sys

# Ensure epci on path when imported from repo root
THIS_DIR = os.path.dirname(__file__)
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
EPCI_ROOT = os.path.join(REPO_ROOT, "epci")
for p in (REPO_ROOT, EPCI_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)


class EpciPlannerTeacher:
    """EPCI-backed scripted teacher using MapPlanner.

    Uses env full state to update an EPCI BeliefMap, then queries MapPlanner
    for the next action. Compatible with KeyDoor and MultiKeyDoor wrappers.
    """

    def __init__(self, lock_order: Optional[List[int]] = None):
        # Lazy import to avoid pygame dependency at import time
        from epci.memory.belief_map import BeliefMap  # type: ignore
        from epci.planning.map_planner import MapPlanner  # type: ignore
        self._BeliefMap = BeliefMap
        self._MapPlanner = MapPlanner
        self.lock_order = list(lock_order) if lock_order else None
        self._planner = None
        self._belief = None

    def _ensure(self, size: int, num_keys: int):
        if self._belief is None or self._belief.width != size or len(getattr(self._belief, 'collected', [])) != num_keys:
            self._belief = self._BeliefMap(width=size, height=size, num_keys=num_keys)
            self._planner = self._MapPlanner(self._belief)
            if self.lock_order is not None:
                try:
                    self._planner.update_lock_state(self.lock_order, 0)
                except Exception:
                    pass

    def demos(self, env_ctor, k: int = 1, max_steps: int = 1000) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for _ in range(k):
            env = env_ctor()
            s = env.reset()
            done = s.get("done", False)
            steps = 0
            while not done and steps < max_steps:
                a = self.act_for_obs(env, s.get("obs", {}))
                ns = env.step(int(a))
                out.append({"obs": s.get("obs", {}), "act": int(a)})
                s = ns
                done = bool(ns.get("done"))
                steps += 1
        return out

    def act_for_obs(self, env: Any, obs: Dict[str, Any]) -> int:
        size = int(getattr(env, 'size', obs.get('size', 10)))
        def to_belief(p):
            if p is None:
                return None
            x, y = p
            return (y, x)
        # Extract multi-key info if present; else adapt single-key KeyDoor
        keys: List[Tuple[int, int]] = []
        collected: List[bool] = []
        if 'keys' in obs and 'collected' in obs:
            keys = [tuple(p) if p is not None else None for p in obs['keys']]  # type: ignore[list-item]
            collected = list(obs['collected'])
        else:
            # Single key fallback
            kpos = obs.get('key_pos', None)
            has_key = bool(obs.get('has_key', False))
            keys = [tuple(kpos)] if kpos is not None else [None]  # type: ignore[list-item]
            collected = [has_key]
        # Door maps to env goal
        door = tuple(obs.get('goal', (size - 1, size - 1)))  # type: ignore[assignment]
        walls_in = obs.get('walls', getattr(env, 'walls', []))
        walls: Set[Tuple[int, int]] = set(tuple(w) for w in walls_in)  # type: ignore[misc]
        self._ensure(size, num_keys=max(1, len(keys)))
        # Build fast update payload for EPCI belief
        known = {(x, y) for x in range(size) for y in range(size)}
        # normalize keys list to expected length
        klist: List[Optional[Tuple[int, int]]] = [None] * len(collected)
        for i, c in enumerate(collected):
            if not c and i < len(keys) and keys[i] is not None:
                klist[i] = tuple(keys[i])  # type: ignore[assignment]
        fast = {
            'visible': set((y, x) for (x, y) in known),
            'door': to_belief(door),
            'keys': [to_belief(p) for p in klist],
            'collected': collected,
            'walls': set(to_belief(w) for w in walls),
            'hazards': set(),
            'blocks': set(),
        }
        try:
            # Reset and update belief state in-place
            self._belief.known = set(fast['visible'])
            self._belief.free = set((y, x) for x in range(size) for y in range(size) if (x, y) not in walls)
            self._belief.walls = set(fast['walls'])
            self._belief.update_from_fast(fast)
        except Exception:
            pass
        # Plan next move
        pos = tuple(obs.get('pos', (0, 0)))  # type: ignore[assignment]
        p_act = int(self._planner.next_action(to_belief(pos)))  # type: ignore[arg-type]
        # Map to env action space (KeyDoor / MultiKeyDoor): 0R,1D,2L,3U,4Pickup
        if p_act == 0:
            return 3
        if p_act == 1:
            return 1
        if p_act == 2:
            return 2
        if p_act == 3:
            return 0
        if p_act == 5:
            # Interact -> Pickup
            return 4
        # WAIT -> simple greedy toward goal
        px, py = pos
        gx, gy = door
        if px < gx:
            return 1
        if px > gx:
            return 3
        if py < gy:
            return 0
        if py > gy:
            return 2
        return 0
