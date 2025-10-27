from __future__ import annotations
from typing import List, Optional, Tuple

import torch

from planning.skills import Skill, NavigateToGoal
from game.adapter import GameAdapter


class SimplePlanner:
    """Very simple options/HTN-like planner.

    - Chooses a single active skill based on observation and goal condition.
    - Extensible to more skills with preconditions.
    """

    def __init__(self, skills: Optional[List[Skill]] = None):
        self.skills = skills or [NavigateToGoal()]
        self.active: Optional[Skill] = None

    def select_skill(self, adapter: GameAdapter, obs: torch.Tensor) -> Skill:
        # If active still applies, keep it
        if self.active is not None and not self.active.is_terminal(adapter, obs):
            return self.active
        # Pick the first applicable
        for s in self.skills:
            if s.can_start(adapter, obs):
                self.active = s
                return s
        # Fallback
        self.active = self.skills[0]
        return self.active

    def step(self, adapter: GameAdapter, obs: torch.Tensor) -> Tuple[int, str]:
        skill = self.select_skill(adapter, obs)
        return skill.step(adapter, obs)

