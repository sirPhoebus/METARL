import json
import os
import time
from typing import Any, Dict


class TelemetryLogger:
    def __init__(self, root: str = "runs"):
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.join(root, f"run_{ts}")
        os.makedirs(self.run_dir, exist_ok=True)
        self.telemetry_file = os.path.join(self.run_dir, "telemetry.jsonl")
        self.csv_file = os.path.join(self.run_dir, "summary.csv")
        if not os.path.exists(self.csv_file):
            with open(self.csv_file, "w", encoding="utf-8") as f:
                f.write("episode,success,competence,novelty,delta_rate,consistency,demo_min,violations\n")

    def log(self, record: Dict[str, Any]) -> None:
        with open(self.telemetry_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        # Write CSV summary row
        ep = record.get("episode", -1)
        res = record.get("results", {})
        tel = record.get("telemetry", {})
        costs = record.get("costs", {})
        saf = record.get("safety", {})
        row = [
            str(ep),
            f"{res.get('success_rate', 0.0):.3f}",
            f"{tel.get('competence', 0.0):.3f}",
            f"{tel.get('semantic_novelty', 0.0):.3f}",
            f"{tel.get('delta_event_rate', 0.0):.3f}",
            f"{tel.get('consistency', 0.0):.3f}",
            f"{costs.get('demo_minutes', 0.0):.3f}",
            str(saf.get('violations', 0)),
        ]
        with open(self.csv_file, "a", encoding="utf-8") as f:
            f.write(",".join(row) + "\n")

    def path(self) -> str:
        return self.run_dir
