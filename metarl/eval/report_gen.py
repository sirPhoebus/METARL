from typing import Dict, Any


class ReportGenerator:
    def generate(self, results: Dict[str, Any], costs: Dict[str, Any], safety: Dict[str, Any],
                 telemetry: Dict[str, Any] | None = None) -> str:
        parts = [
            f"success_rate={results.get('success_rate', 0.0):.2f}",
            f"demo_min={costs.get('demo_minutes', 0.0):.2f}",
            f"gpu_h={costs.get('gpu_hours', 0.0):.2f}",
            f"viol={safety.get('violations', 0)}"
        ]
        if telemetry is not None:
            parts.append(f"novel={telemetry.get('semantic_novelty', 0.0):.2f}")
            parts.append(f"delta_rate={telemetry.get('delta_event_rate', 0.0):.2f}")
            parts.append(f"cons={telemetry.get('consistency', 0.0):.2f}")
            if 'cat_consistency' in telemetry:
                parts.append(f"cat_cons={telemetry.get('cat_consistency', 0.0):.2f}")
            parts.append(f"interp={telemetry.get('interpretability', 0.0):.2f}")
            parts.append(f"slope={telemetry.get('competence_slope', 0.0):+.2f}")
        return " ".join(parts)
