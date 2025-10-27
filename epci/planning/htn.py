from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional

import torch

from planning.skills import Skill, NavigateToGoal, NavigateToGoalModelBased, ExploreRandom, InteractAtGoal
from game.adapter import GameAdapter


@dataclass
class Goal:
    name: str
    params: Optional[dict] = None


class HTNPlanner:
    """Simple HTN with a goal stack and methods mapping to skills.

    For gridworld:
      - Goal('reach_goal') -> [NavigateToGoal]
    """

    def __init__(self, model_based_skill: Optional[Skill] = None, explore_steps: int = 0, action_count: int = 4):
        self.stack: List[Goal] = []
        self.state = {"explore_rem": explore_steps}
        self.methods = {
            'reach_goal': self._reach_goal,
            'interact_at_goal': self._interact_at_goal,
            'reach_and_interact': self._reach_and_interact,
            'explore_then_reach_and_interact': self._explore_then_reach_and_interact,
        }
        self.skills = {
            'navigate_to_goal': model_based_skill or NavigateToGoal(),
            'explore_random': ExploreRandom(action_count),
            'interact_at_goal': InteractAtGoal(),
        }

    def push_goal(self, goal: Goal):
        self.stack.append(goal)

    def _reach_goal(self, adapter: GameAdapter, obs: torch.Tensor) -> List[Skill]:
        return [self.skills['navigate_to_goal']]

    def _explore_then_reach(self, adapter: GameAdapter, obs: torch.Tensor) -> List[Skill]:
        if self.state.get("explore_rem", 0) > 0:
            self.state["explore_rem"] -= 1
            return [self.skills['explore_random']]
        return [self.skills['navigate_to_goal']]

    def _interact_at_goal(self, adapter: GameAdapter, obs: torch.Tensor) -> List[Skill]:
        return [self.skills['interact_at_goal']]

    def _reach_and_interact(self, adapter: GameAdapter, obs: torch.Tensor) -> List[Skill]:
        # If at goal, interact; else navigate
        try:
            at_goal = adapter.at_goal()
        except Exception:
            at_goal = False
        return [self.skills['interact_at_goal' if at_goal else 'navigate_to_goal']]

    def _explore_then_reach_and_interact(self, adapter: GameAdapter, obs: torch.Tensor) -> List[Skill]:
        if self.state.get("explore_rem", 0) > 0:
            self.state["explore_rem"] -= 1
            return [self.skills['explore_random']]
        return self._reach_and_interact(adapter, obs)

    def next_skill(self, adapter: GameAdapter, obs: torch.Tensor) -> Skill:
        # Ensure at least one goal
        if not self.stack:
            # Default to explore_then_reach if explore steps configured, else reach_goal
            default_goal = 'explore_then_reach_and_interact' if self.state.get('explore_rem', 0) > 0 else 'reach_and_interact'
            self.push_goal(Goal(default_goal))
        current = self.stack[-1]
        # Decompose to a sequence of skills
        if current.name in self.methods:
            skills = self.methods[current.name](adapter, obs)
            return skills[0]
        # Fallback
        return self.skills['navigate_to_goal']
