from typing import Dict, Any, Callable
import math


class IntrinsicReward:
    """Curiosity bonus from world-model prediction error in embedding space."""

    def __init__(self, encode_fn: Callable[[Dict[str, Any]], list], world_model, scale: float = 0.1):
        self.encode_fn = encode_fn
        self.world_model = world_model
        self.scale = scale

    def compute(self, transition) -> float:
        s, a, ns = transition["s"], transition["a"], transition["ns"]
        z = self.encode_fn(s["obs"])  # type: ignore[index]
        zn = self.encode_fn(ns["obs"])  # type: ignore[index]
        pred = self.world_model.predict(z, int(a))
        err = sum((pred[i] - zn[i]) ** 2 for i in range(len(pred))) / max(1, len(pred))
        return float(self.scale * err)
