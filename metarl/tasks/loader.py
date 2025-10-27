import json
import os
from typing import Any, Dict, Callable

from metarl.envs.gridworld import GridWorld
from metarl.envs.keydoor import KeyDoor


ENV_REGISTRY: Dict[str, Callable[..., Any]] = {
    "GridWorld": GridWorld,
    "KeyDoor": KeyDoor,
}


def load_specs(spec_dir: str = "metarl/tasks/specs") -> Dict[str, Dict[str, Any]]:
    bank: Dict[str, Dict[str, Any]] = {}
    if not os.path.isdir(spec_dir):
        return bank
    for fname in os.listdir(spec_dir):
        if not fname.endswith(".json"):
            continue
        path = os.path.join(spec_dir, fname)
        with open(path, "r", encoding="utf-8") as f:
            spec = json.load(f)
        bank[spec["name"]] = spec
    return bank


def make_env_from_spec(spec: Dict[str, Any]) -> Any:
    env_name = spec["env"]
    params = spec.get("params", {})
    ctor = ENV_REGISTRY.get(env_name)
    if ctor is None:
        raise ValueError(f"Unknown env: {env_name}")
    return ctor(**params)

