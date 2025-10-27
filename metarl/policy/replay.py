from typing import Any, Dict, List
import random

class Replay:
    def __init__(self, capacity: int = 10000):
        self.traj: List[Dict[str, Any]] = []
        self.capacity = capacity

    def add(self, transitions: List[Dict[str, Any]]):
        self.traj.extend(transitions)
        # Capacity control: FIFO eviction
        excess = len(self.traj) - self.capacity
        if excess > 0:
            del self.traj[:excess]

    def obs_only(self):
        return [t.get("obs") for t in self.traj]

    def sample_transitions(self, k: int = 64):
        if not self.traj:
            return []
        return random.sample(self.traj, k=min(k, len(self.traj)))

    def sample_obs(self, k: int = 128):
        obs = self.obs_only()
        if not obs:
            return []
        return random.sample(obs, k=min(k, len(obs)))

    def sample_labeled_obs(self, k: int = 128):
        if not self.traj:
            return []
        # Extract (obs, label) using vllm scene_description when available
        labeled = []
        for t in self.traj:
            lbl = None
            v = t.get("vllm")
            if isinstance(v, dict):
                lbl = v.get("scene_description")
            if lbl is None:
                continue
            labeled.append({"obs": t.get("obs"), "label": str(lbl)})
        if not labeled:
            return []
        return random.sample(labeled, k=min(k, len(labeled)))
