import math
from typing import Dict, Any, Callable


def mse(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum((ai - bi) ** 2 for ai, bi in zip(a, b)) / len(a)


def consistency_score(encode_fn: Callable[[Dict[str, Any]], list], world_model, transition: Dict[str, Any], vllm_delta: Dict[str, Any] | None) -> float:
    """Return a 0..1 consistency score between world-model prediction and observed next state.

    Uses encoder embeddings and world model prediction; converts MSE to a bounded score via exp(-mse).
    If vLLM provides delta_update indicating 'reached_goal', slightly upweight consistency on true positive.
    """
    s = transition["s"]["obs"]
    ns = transition["ns"]["obs"]
    a = int(transition["a"]) if "a" in transition else 0
    z = encode_fn(s)
    zn = encode_fn(ns)
    pred = world_model.predict(z, a)
    err = mse(pred, zn)
    base = math.exp(-float(err))
    if isinstance(vllm_delta, dict) and vllm_delta.get("reached_goal"):
        # If reached goal, rely more on accuracy (reward usually positive)
        base = min(1.0, base * 1.1)
    return float(base)


def categorical_consistency(transition: Dict[str, Any], vllm_delta: Dict[str, Any] | None) -> Dict[str, float]:
    """Check simple categorical agreements between env transition and vLLM delta.

    Returns rates in [0,1] for keys: moved_match, goal_match, overall
    """
    if not isinstance(vllm_delta, dict):
        return {"moved_match": 0.0, "goal_match": 0.0, "overall": 0.0}
    s = transition.get("s", {}).get("obs", {})
    ns = transition.get("ns", {}).get("obs", {})
    moved = (s.get("pos") != ns.get("pos"))
    v_moved = bool(vllm_delta.get("moved", False)) or (vllm_delta.get("from") is not None and vllm_delta.get("to") is not None)
    moved_match = 1.0 if (moved == v_moved) else 0.0

    goal_reached = (ns.get("pos") == ns.get("goal"))
    v_goal = bool(vllm_delta.get("reached_goal", False))
    goal_match = 1.0 if (goal_reached == v_goal) else 0.0

    overall = 0.5 * moved_match + 0.5 * goal_match
    return {"moved_match": moved_match, "goal_match": goal_match, "overall": overall}
