from typing import Any, Dict, List

class ImitationTrainer:
    """Behavior cloning trainer stub."""
    def __init__(self):
        self.loss_history: List[float] = []

    def bc_update(self, batch: List[Dict[str, Any]]) -> float:
        # Stub: pretend we compute a loss
        loss = 0.0
        self.loss_history.append(loss)
        return loss
