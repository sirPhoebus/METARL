from typing import Any, Dict, List, Optional
import random
import json
import os

class DAggerBuffer:
    def __init__(self):
        self.data: List[Dict[str, Any]] = []

    def add(self, demos: List[Dict[str, Any]], task_name: Optional[str] = None):
        """Add demos with optional task tagging for continual learning."""
        if task_name:
            for demo in demos:
                demo["task"] = task_name
        self.data.extend(demos)

    def sample(self, k: int = 32, task_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """Sample demos, optionally filtered by task name."""
        if task_name:
            # Filter demos for specific task
            task_demos = [d for d in self.data if d.get("task") == task_name]
            if len(task_demos) <= k:
                return task_demos
            return random.sample(task_demos, k)
        else:
            # Sample from all demos
            if len(self.data) <= k:
                return self.data
            return random.sample(self.data, k)
    
    def count_by_task(self, task_name: str) -> int:
        """Count demos for a specific task."""
        return sum(1 for d in self.data if d.get("task") == task_name)
    
    def save(self, path: str):
        """Save demo buffer to disk for continual learning."""
        dir_path = os.path.dirname(path)
        if dir_path:  # Only create directory if path includes one
            os.makedirs(dir_path, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.data, f)
    
    def load(self, path: str):
        """Load demo buffer from disk to resume continual learning."""
        if os.path.exists(path):
            with open(path, 'r') as f:
                self.data = json.load(f)
            return True
        return False
