from __future__ import annotations
from typing import Optional, List, Tuple

import torch

from game.adapter import GameAdapter
from planning.short_horizon import ShortHorizonPlanner
from typing import Callable, Optional


class Skill:
    name: str = "skill"

    def can_start(self, adapter: GameAdapter, obs: torch.Tensor) -> bool:
        return True

    def is_terminal(self, adapter: GameAdapter, obs: torch.Tensor) -> bool:
        return False

    def step(self, adapter: GameAdapter, obs: torch.Tensor) -> Tuple[int, str]:
        raise NotImplementedError


class NavigateToGoal(Skill):
    name = "navigate_to_goal"

    def step(self, adapter: GameAdapter, obs: torch.Tensor) -> Tuple[int, str]:
        # For now, greedy towards goal; planner/orchestrator can modulate later
        if hasattr(adapter, 'greedy_direction_action'):
            a = adapter.greedy_direction_action()
            return a, adapter.actions[a]
        else:
            return 0, adapter.actions[0]


class NavigateToGoalModelBased(Skill):
    name = "navigate_to_goal_model_based"

    def __init__(self, planner: ShortHorizonPlanner, intrinsic_fn: Optional[Callable[[torch.Tensor], float]] = None, success_fn: Optional[Callable[[torch.Tensor], float]] = None):
        self.planner = planner
        self.intrinsic_fn = intrinsic_fn
        self.success_fn = success_fn

    def step(self, adapter: GameAdapter, obs: torch.Tensor) -> Tuple[int, str]:
        # obs here is raw env obs; assume adapter.to_stimulus returns vector
        stim = adapter.to_stimulus(obs)
        a, _ = self.planner.plan(stim, intrinsic_reward_fn=self.intrinsic_fn, success_heuristic=self.success_fn)
        return a, adapter.actions[a]


class ExploreRandom(Skill):
    name = "explore_random"

    def __init__(self, action_count: int):
        self.action_count = action_count

    def step(self, adapter: GameAdapter, obs: torch.Tensor) -> Tuple[int, str]:
        a = int(torch.randint(0, self.action_count, (1,)).item())
        return a, adapter.actions[a]


class InteractAtGoal(Skill):
    name = "interact_at_goal"

    def step(self, adapter: GameAdapter, obs: torch.Tensor) -> Tuple[int, str]:
        # If we have the method, use it to check; else infer from obs overlap
        if hasattr(adapter, 'at_goal') and adapter.at_goal():
            a = len(adapter.actions) - 1  # assume last is INTERACT
            return a, adapter.actions[a]
        # Fallback: if not at goal, navigate
        if hasattr(adapter, 'greedy_direction_action'):
            a = adapter.greedy_direction_action()
            return a, adapter.actions[a]
        return 0, adapter.actions[0]


class NavigateToKey(Skill):
    name = "navigate_to_key"

    def can_start(self, adapter: GameAdapter, obs: torch.Tensor) -> bool:
        return hasattr(adapter, 'has_key') and hasattr(adapter, 'uncollected_keys') and not adapter.has_key()

    def is_terminal(self, adapter: GameAdapter, obs: torch.Tensor) -> bool:
        # If lock order is enforced, terminal only when at the required-next key
        if hasattr(adapter, 'env') and hasattr(adapter.env, 'order') and hasattr(adapter.env, 'order_progress'):
            try:
                prog = int(adapter.env.order_progress)
                order = list(adapter.env.order)
                if prog < len(order):
                    idx = int(order[prog])
                    target = adapter.env.keys[idx]
                    return adapter.env.agent == target
            except Exception:
                pass
        # Otherwise: terminal if at any uncollected key
        if hasattr(adapter, 'uncollected_keys'):
            for k in adapter.uncollected_keys():
                if hasattr(adapter, 'env') and adapter.env.agent == k:
                    return True
        return False

    def step(self, adapter: GameAdapter, obs: torch.Tensor) -> Tuple[int, str]:
        # If lock order enforced, head to the required-next key
        if hasattr(adapter, 'env') and hasattr(adapter.env, 'order') and hasattr(adapter.env, 'order_progress') and hasattr(adapter, 'next_direction_to'):
            try:
                prog = int(adapter.env.order_progress)
                order = list(adapter.env.order)
                if prog < len(order):
                    idx = int(order[prog])
                    if idx < len(adapter.env.keys) and not adapter.env.collected[idx]:
                        target = adapter.env.keys[idx]
                        a = adapter.next_direction_to(target)
                        return a, adapter.actions[a]
            except Exception:
                pass
        # Otherwise: go to nearest uncollected key
        if hasattr(adapter, 'uncollected_keys') and hasattr(adapter, 'next_direction_to'):
            keys = adapter.uncollected_keys()
            if keys:
                ax, ay = adapter.env.agent
                keys_sorted = sorted(keys, key=lambda p: abs(p[0]-ax)+abs(p[1]-ay))
                a = adapter.next_direction_to(keys_sorted[0])
                return a, adapter.actions[a]
        if hasattr(adapter, 'greedy_direction_action'):
            a = adapter.greedy_direction_action()
            return a, adapter.actions[a]
        return 0, adapter.actions[0]


class PickKey(Skill):
    name = "pick_key"

    def can_start(self, adapter: GameAdapter, obs: torch.Tensor) -> bool:
        return hasattr(adapter, 'uncollected_keys') and True

    def is_terminal(self, adapter: GameAdapter, obs: torch.Tensor) -> bool:
        # Terminal when all keys acquired
        if hasattr(adapter, 'has_key') and adapter.has_key():
            return True
        # Respect lock order: continue only if at the required-next key
        if hasattr(adapter, 'env') and hasattr(adapter.env, 'order') and hasattr(adapter.env, 'order_progress'):
            try:
                prog = int(adapter.env.order_progress)
                order = list(adapter.env.order)
                if prog < len(order):
                    idx = int(order[prog])
                    req_pos = adapter.env.keys[idx]
                    at_required = (adapter.env.agent == req_pos) and (idx < len(adapter.env.collected) and not adapter.env.collected[idx])
                    return not at_required
            except Exception:
                pass
        # Fallback: only active while standing on any key
        if hasattr(adapter, 'at_key'):
            return not adapter.at_key()
        return True

    def step(self, adapter: GameAdapter, obs: torch.Tensor) -> Tuple[int, str]:
        # If lock order enforced, navigate to required-next key and interact only there
        if hasattr(adapter, 'env') and hasattr(adapter.env, 'order') and hasattr(adapter.env, 'order_progress'):
            try:
                prog = int(adapter.env.order_progress)
                order = list(adapter.env.order)
                if prog < len(order):
                    idx = int(order[prog])
                    req_pos = adapter.env.keys[idx]
                    if adapter.env.agent == req_pos:
                        a = len(adapter.actions) - 1
                        return a, adapter.actions[a]
                    if hasattr(adapter, 'next_direction_to'):
                        a = adapter.next_direction_to(req_pos)
                        return a, adapter.actions[a]
            except Exception:
                pass
        # Otherwise: nearest key then interact
        if hasattr(adapter, 'at_key') and adapter.at_key():
            a = len(adapter.actions) - 1
            return a, adapter.actions[a]
        if hasattr(adapter, 'uncollected_keys') and hasattr(adapter, 'next_direction_to'):
            keys = adapter.uncollected_keys()
            if keys:
                ax, ay = adapter.env.agent
                keys_sorted = sorted(keys, key=lambda p: abs(p[0]-ax)+abs(p[1]-ay))
                a = adapter.next_direction_to(keys_sorted[0])
                return a, adapter.actions[a]
        if hasattr(adapter, 'greedy_direction_action'):
            a = adapter.greedy_direction_action()
            return a, adapter.actions[a]
        return 0, adapter.actions[0]


class NavigateToDoor(Skill):
    name = "navigate_to_door"

    def can_start(self, adapter: GameAdapter, obs: torch.Tensor) -> bool:
        # Only relevant once all keys acquired
        return hasattr(adapter, 'has_key') and adapter.has_key() and not (hasattr(adapter, 'at_goal') and adapter.at_goal())

    def is_terminal(self, adapter: GameAdapter, obs: torch.Tensor) -> bool:
        return hasattr(adapter, 'at_goal') and adapter.at_goal()

    def step(self, adapter: GameAdapter, obs: torch.Tensor) -> Tuple[int, str]:
        if hasattr(adapter, 'next_direction_to'):
            a = adapter.next_direction_to(adapter.env.goal)
            return a, adapter.actions[a]
        return 0, adapter.actions[0]


class OpenDoor(Skill):
    name = "open_door"

    def can_start(self, adapter: GameAdapter, obs: torch.Tensor) -> bool:
        return hasattr(adapter, 'has_key') and adapter.has_key()

    def is_terminal(self, adapter: GameAdapter, obs: torch.Tensor) -> bool:
        # Terminal after interacting at goal; environment will end episode
        return False

    def step(self, adapter: GameAdapter, obs: torch.Tensor) -> Tuple[int, str]:
        if hasattr(adapter, 'at_goal') and adapter.at_goal():
            a = len(adapter.actions) - 1  # interact at door
            return a, adapter.actions[a]
        if hasattr(adapter, 'greedy_direction_action'):
            a = adapter.greedy_direction_action()
            return a, adapter.actions[a]
        return 0, adapter.actions[0]
