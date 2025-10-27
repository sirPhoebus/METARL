from typing import Dict, Any
import os
import json


class ModelRegistry:
    def __init__(self, root: str = "metarl/model_registry"):
        self.root = root
        os.makedirs(self.root, exist_ok=True)
        self.best_file = os.path.join(self.root, "best.txt")
        self.best_score = -1.0
        if os.path.exists(self.best_file):
            try:
                with open(self.best_file, "r", encoding="utf-8") as f:
                    self.best_score = float(f.read().strip() or -1.0)
            except Exception:
                self.best_score = -1.0
        self.best_policy_file = os.path.join(self.root, "best_policy.json")
        self.active_policy_file = os.path.join(self.root, "active_policy.json")

    def checkpoint_if_improved(self, results: Dict[str, Any], policy: Any = None):
        score = float(results.get("success_rate", -1.0))
        if score > self.best_score:
            self.best_score = score
            with open(self.best_file, "w", encoding="utf-8") as f:
                f.write(f"{score}\n")
            if policy is not None and hasattr(policy, "state_dict"):
                with open(self.best_policy_file, "w", encoding="utf-8") as f:
                    json.dump(policy.state_dict(), f)

    def load_best_into(self, policy: Any) -> bool:
        try:
            with open(self.best_policy_file, "r", encoding="utf-8") as f:
                state = json.load(f)
            if hasattr(policy, "load_state"):
                policy.load_state(state)
                # Update active snapshot
                with open(self.active_policy_file, "w", encoding="utf-8") as af:
                    json.dump(state, af)
                return True
        except Exception:
            return False
        return False
