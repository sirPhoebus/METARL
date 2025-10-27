"""Test agent generalization to larger maps without additional training."""
import sys
sys.path.insert(0, '.')

from metarl.policy.policy import Policy
from metarl.eval.evaluator import Evaluator
from metarl.envs.gridworld import GridWorld
from metarl.envs.keydoor import KeyDoor
import json
import os
import time

# Toggle deterministic vs. stochastic evaluation to diagnose limit cycles
DETERMINISTIC_EVAL = False


def _load_trained_keydoor_config() -> dict:
    """Best-effort load of the last saved KeyDoor environment config.

    Falls back to the tier1_keydoor spec or sane defaults if missing.
    """
    cfg: dict = {}
    # 1) Try saved run-time env configs
    if os.path.exists("metarl_env_configs.json"):
        try:
            with open("metarl_env_configs.json", 'r') as f:
                saved = json.load(f)
            maybe = saved.get("tier1_keydoor") or {}
            if isinstance(maybe, dict):
                cfg.update(maybe)
        except Exception:
            pass

    # 2) Fill from spec if needed
    if (not cfg) or any(k not in cfg for k in ("size", "max_steps")):
        spec_path = os.path.join("metarl", "tasks", "specs", "tier1_keydoor.json")
        if os.path.exists(spec_path):
            try:
                with open(spec_path, 'r') as f:
                    spec = json.load(f)
                params = spec.get("params", {})
                cfg.setdefault("size", int(params.get("size", 5)))
                cfg.setdefault("max_steps", int(params.get("max_steps", 80)))
            except Exception:
                pass

    # 3) Provide safe defaults for missing positions and walls
    size = int(cfg.get("size", 5))
    cfg.setdefault("key_pos", [1, 1])
    cfg.setdefault("door_pos", [size - 2, size - 2])
    cfg.setdefault("start", [0, 0])
    cfg.setdefault("walls", [])

    return cfg

def load_policy():
    """Load trained policy from disk."""
    policy = Policy()
    policy_path = "metarl_policy.json"
    if os.path.exists(policy_path):
        with open(policy_path, 'r') as f:
            policy.load_state(json.load(f))
        print("Loaded trained policy")
        return policy
    else:
        print("✗ No trained policy found. Run training first.")
        return None

def test_gridworld_generalization(run_base: str):
    """Test GridWorld on progressively larger maps."""
    print("\n" + "="*60)
    print("GRIDWORLD GENERALIZATION TEST")
    print("="*60)
    
    policy = load_policy()
    if not policy:
        return
    
    evaluator = Evaluator()
    sizes = [4, 5, 6, 7, 8]  # Trained on 4x4
    
    print(f"\nTrained on: 4x4 GridWorld")
    print(f"Testing on: {sizes}")
    print()
    
    for size in sizes:
        max_steps = size*size*3 if size >= 7 else size*size*2
        env_ctor = lambda s=size, ms=max_steps: GridWorld(size=s, max_steps=ms)
        rec_dir = os.path.join(run_base, f"gridworld_{size}x{size}")
        results = evaluator.run(
            policy, env_ctor, n_episodes=10,
            record_failures=True,
            record_dir=rec_dir,
            tag=f"GridWorld {size}x{size}",
            deterministic=DETERMINISTIC_EVAL,
        )
        
        status = "OK" if results['success_rate'] >= 0.8 else "FAIL"
        print(f"{status} {size}x{size}: success_rate={results['success_rate']:.2f}  recordings={rec_dir}")

def test_keydoor_generalization(run_base: str):
    """Test KeyDoor on progressively larger maps."""
    print("\n" + "="*60)
    print("KEYDOOR GENERALIZATION TEST")
    print("="*60)
    
    policy = load_policy()
    if not policy:
        return
    
    # Load actual trained configuration
    trained_config = _load_trained_keydoor_config()
    print(f"\nTrained config: {trained_config}")
    
    evaluator = Evaluator()
    
    # Test 1: Same size, same config (should work perfectly)
    print("\n--- Test 1: Exact trained configuration ---")
    try:
        env_ctor = lambda: KeyDoor(
            size=int(trained_config.get("size", 5)),
            max_steps=int(trained_config.get("max_steps", 80)),
            key_pos=tuple(trained_config.get("key_pos", [1, 1])),
            door_pos=tuple(trained_config.get("door_pos", [3, 3])),
            start=tuple(trained_config.get("start", [0, 0])),
            walls=set(tuple(w) for w in trained_config.get("walls", [])),
        )
        rec_dir = os.path.join(run_base, "keydoor_trained")
        results = evaluator.run(
            policy, env_ctor, n_episodes=10,
            record_failures=True,
            record_dir=rec_dir,
            tag="KeyDoor trained-config",
            deterministic=DETERMINISTIC_EVAL,
        )
        status = "OK" if results['success_rate'] >= 0.8 else "FAIL"
        print(f"{status} {trained_config.get('size', 5)}x{trained_config.get('size', 5)} (trained): success_rate={results['success_rate']:.2f}  recordings={rec_dir}")
    except Exception as e:
        print(f"SKIP Test 1 (trained config) due to missing/invalid config: {e}")
    
    # Test 2: Same size, different positions (generalization within size)
    print("\n--- Test 2: Same size, different positions ---")
    test_configs = [
        ((1, 1), (3, 3)),
        ((0, 2), (4, 2)),
        ((2, 0), (2, 4)),
    ]
    for key_pos, door_pos in test_configs:
        env_ctor = lambda k=key_pos, d=door_pos: KeyDoor(
            size=5, max_steps=80,
            key_pos=k, door_pos=d,
            start=(0, 0), walls=set()
        )
        tag = f"KeyDoor 5x5 key={key_pos} door={door_pos}"
        safe_k = f"{key_pos[0]}_{key_pos[1]}" if isinstance(key_pos, tuple) else str(key_pos)
        safe_d = f"{door_pos[0]}_{door_pos[1]}" if isinstance(door_pos, tuple) else str(door_pos)
        rec_dir = os.path.join(run_base, f"keydoor_5x5_k{safe_k}_d{safe_d}")
        results = evaluator.run(
            policy, env_ctor, n_episodes=10,
            record_failures=True,
            record_dir=rec_dir,
            tag=tag,
            deterministic=DETERMINISTIC_EVAL,
        )
        status = "OK" if results['success_rate'] >= 0.8 else "FAIL"
        print(f"{status} 5x5: success_rate={results['success_rate']:.2f}, key={key_pos}, door={door_pos}  recordings={rec_dir}")
    
    # Test 3: Larger maps with proportional positions
    print("\n--- Test 3: Larger maps (proportional scaling) ---")
    for size in [6, 7, 8]:
        # Scale positions proportionally
        scale = size / 5.0
        key_pos = (int(trained_config["key_pos"][0] * scale), 
                   int(trained_config["key_pos"][1] * scale))
        door_pos = (int(trained_config["door_pos"][0] * scale),
                    int(trained_config["door_pos"][1] * scale))
        start = (int(trained_config["start"][0] * scale),
                 int(trained_config["start"][1] * scale))
        
        kd_max = size*size*3 if size >= 7 else size*size*2
        env_ctor = lambda s=size, k=key_pos, d=door_pos, st=start, ms=kd_max: KeyDoor(
            size=s, max_steps=ms,
            key_pos=k, door_pos=d,
            start=st, walls=set()
        )
        rec_dir = os.path.join(run_base, f"keydoor_scaled_{size}x{size}")
        results = evaluator.run(
            policy, env_ctor, n_episodes=10,
            record_failures=True,
            record_dir=rec_dir,
            tag=f"KeyDoor scaled {size}x{size}",
            deterministic=DETERMINISTIC_EVAL,
        )
        status = "OK" if results['success_rate'] >= 0.8 else "FAIL"
        print(f"{status} {size}x{size}: success_rate={results['success_rate']:.2f}, key={key_pos}, door={door_pos}  recordings={rec_dir}")

def main():
    ts = time.strftime("%Y%m%d_%H%M%S")
    run_base = os.path.join("runs", f"generalization_{ts}")
    os.makedirs(run_base, exist_ok=True)
    print("\n" + "="*60)
    print("GENERALIZATION TEST: Larger Maps Without Retraining")
    print("="*60)
    print("\nThis tests if the agent can generalize to larger maps")
    print("using only the knowledge from smaller training maps.")
    print("\nExpected: Agent should generalize well because features")
    print("are relative (gx-px, gy-py) rather than absolute positions.")
    
    test_gridworld_generalization(run_base)
    test_keydoor_generalization(run_base)
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print("If success rates remain high (>80%), the agent demonstrates")
    print("strong generalization - a key advantage over the algorithmic")
    print("teacher which would need reconfiguration for each map size.")

if __name__ == "__main__":
    main()
