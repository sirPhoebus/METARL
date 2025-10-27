from dataclasses import dataclass
from typing import List, Any, Dict


@dataclass
class Transition:
    obs: Any
    action: int
    reward: float
    next_obs: Any
    done: bool


class EpisodicBuffer:
    def __init__(self, capacity: int = 10000):
        self.capacity = capacity
        self.episodes: List[List[Transition]] = []

    def start_episode(self):
        self.episodes.append([])
        if len(self.episodes) > self.capacity:
            self.episodes.pop(0)

    def add(self, tr: Transition):
        if not self.episodes:
            self.start_episode()
        self.episodes[-1].append(tr)

    def end_episode(self) -> Dict[str, float]:
        if not self.episodes:
            return {"len": 0, "reward": 0.0}
        ep = self.episodes[-1]
        total_reward = sum(t.reward for t in ep)
        return {"len": len(ep), "reward": total_reward}

    def all(self) -> List[List[Transition]]:
        return self.episodes

