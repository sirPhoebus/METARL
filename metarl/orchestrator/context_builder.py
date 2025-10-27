from typing import Dict, Any


class ContextBuilder:
    def build(self, telemetry: Dict[str, Any], task_bank: Dict[str, Any], budget: Dict[str, Any]) -> Dict[str, Any]:
        ctx = {
            "global_step": telemetry.get("steps", 0),
            "level": telemetry.get("level", 0),
            "competence": telemetry.get("competence", 0.0),
            "semantic_novelty": telemetry.get("semantic_novelty", 0.0),
            "delta_event_rate": telemetry.get("delta_event_rate", 0.0),
            "competence_slope": telemetry.get("competence_slope", 0.0),
            "interpretability": telemetry.get("interpretability", 0.0),
            "consistency": telemetry.get("consistency", 0.0),
        }
        return ctx
