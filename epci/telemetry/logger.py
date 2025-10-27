import json
from datetime import datetime


class JSONLLogger:
    def __init__(self, path: str):
        self.path = path

    def log(self, record: dict):
        record = dict(record)
        record["ts"] = datetime.utcnow().isoformat()
        with open(self.path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record) + "\n")

