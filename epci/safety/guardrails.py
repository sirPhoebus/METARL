from __future__ import annotations
from collections import deque
from typing import Deque, List


class ActionGuard:
    """Simple guardrails: avoid rapid oscillation and repeated no-progress loops.

    Keeps a history of recent actions and can veto immediate reversals.
    For gridworld: prevent LEFT immediately after RIGHT and vice versa; same for UP/DOWN.
    """

    def __init__(self, window: int = 4):
        self.window = window
        self.hist: Deque[int] = deque(maxlen=window)

    def allowed(self, action: int) -> bool:
        if not self.hist:
            return True
        last = self.hist[-1]
        # Opposite pairs in gridworld: 0<->1 (UP/DOWN), 2<->3 (LEFT/RIGHT)
        if (action == 0 and last == 1) or (action == 1 and last == 0):
            return False
        if (action == 2 and last == 3) or (action == 3 and last == 2):
            return False
        return True

    def record(self, action: int):
        self.hist.append(action)

