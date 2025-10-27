import argparse
import json
import os
import sys
import random
import base64
from typing import Dict, Any, Tuple, List
from PIL import Image, ImageEnhance

# Ensure project root is on path when running as a script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from metarl.envs.gridworld import GridWorld
from metarl.envs.keydoor import KeyDoor
from metarl.imitation.teacher import Teacher


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def label_from_transition(env_name: str, s: Dict[str, Any], a: int, ns: Dict[str, Any]) -> Dict[str, Any]:
    # scene_description
    pos = ns["obs"].get("pos")
    scene = f"{env_name}: agent at {pos}"
    # delta_update
    delta = None
    if s["obs"].get("pos") != ns["obs"].get("pos"):
        delta = {"moved": True, "from": s["obs"].get("pos"), "to": ns["obs"].get("pos"), "action": a}
    if ns["obs"].get("pos") == ns["obs"].get("goal"):
        delta = {"reached_goal": True, "pos": ns["obs"].get("pos"), "action": a}
    if env_name == "KeyDoor":
        key_pos = ns["obs"].get("key_pos")
        if (s["obs"].get("pos") == key_pos or ns["obs"].get("has_key")) and a == 4:
            delta = {"picked_key": True, "door_openable": True, "pos": ns["obs"].get("pos"), "action": a}

    # entities
    entities: List[Dict[str, Any]] = []
    entities.append({"id": "agent", "type": "agent", "attributes": {"pos": ns["obs"].get("pos")}, "relations": []})
    if "goal" in ns["obs"]:
        entities.append({"id": "goal", "type": "goal", "attributes": {"pos": ns["obs"]["goal"]}, "relations": []})
    if env_name == "KeyDoor":
        entities.append({"id": "key", "type": "key", "attributes": {"pos": ns["obs"].get("key_pos")}, "relations": []})
        entities.append({"id": "door", "type": "door", "attributes": {"pos": ns["obs"].get("door_pos"), "open": bool(ns["obs"].get("has_key"))}, "relations": []})

    # affordances
    aff: Dict[str, List[str]] = {}
    # agent moves allowed (subset)
    aff["agent"] = ["up", "down", "left", "right"]
    if env_name == "KeyDoor":
        if ns["obs"].get("pos") == ns["obs"].get("key_pos") and not s["obs"].get("has_key"):
            aff.setdefault("key", []).append("pickup")
        if ns["obs"].get("has_key"):
            aff.setdefault("door", []).append("open")

    return {
        "scene_description": scene,
        "delta_update": delta,
        "entities": entities,
        "affordances": aff,
        "confidence": 0.9,
    }
    


def make_env(env_name: str, rng: random.Random):
    if env_name == "GridWorld":
        size = rng.choice([4, 5, 6])
        start = (rng.randrange(0, size), rng.randrange(0, size))
        goal = (size - 1, size - 1)
        env = GridWorld(size=size, max_steps=50, start=start)
        env.goal = goal
        return env
    elif env_name == "KeyDoor":
        size = rng.choice([5, 6, 7])
        # sample distinct positions
        def sample_cell():
            return (rng.randrange(0, size), rng.randrange(0, size))
        start = sample_cell()
        key_pos = sample_cell()
        door_pos = sample_cell()
        env = KeyDoor(size=size, max_steps=80, key_pos=key_pos, door_pos=door_pos, start=start)
        return env
    else:
        raise ValueError(env_name)


def run(args):
    rng = random.Random(args.seed)
    out_dir = args.out
    img_dir = os.path.join(out_dir, "images")
    ensure_dir(out_dir)
    ensure_dir(img_dir)
    teacher = Teacher()

    n = args.n
    env_choices = [e.strip() for e in args.envs.split(",") if e.strip()]
    jsonl_path = os.path.join(out_dir, "labels.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as jf:
        idx = 0
        while idx < n:
            env_name = rng.choice(env_choices)
            env = make_env(env_name, rng)
            s = env.reset()
            done = s["done"]
            # positions are included in obs for KeyDoor
            steps = 0
            while not done and idx < n:
                # choose action (teacher for more meaningful transitions; else random)
                a = teacher.act_for_obs(env, s["obs"]) if rng.random() < 0.8 else rng.randrange(0, 5)
                ns = env.step(a)
                # render frame path
                fname = f"{idx:06d}.png"
                fpath = os.path.join(img_dir, fname)
                # Decode data URL
                frame_b64 = ns.get("frame").split(",", 1)[1]
                img_bytes = base64.b64decode(frame_b64)
                img = Image.open(__import__("io").BytesIO(img_bytes)).convert("RGB")
                # Optional augmentation
                if args.augment:
                    c = 0.9 + rng.random() * 0.2
                    b = 0.9 + rng.random() * 0.2
                    k = 0.9 + rng.random() * 0.2
                    img = ImageEnhance.Color(img).enhance(c)
                    img = ImageEnhance.Brightness(img).enhance(b)
                    img = ImageEnhance.Contrast(img).enhance(k)
                img.save(fpath)

                label = label_from_transition(env_name if env_name == "GridWorld" else "KeyDoor", s, a, ns)
                rec = {
                    "image_path": os.path.relpath(fpath, out_dir),
                    "env": env_name,
                    "action": int(a),
                    "obs": s["obs"],
                    "next_obs": ns["obs"],
                    "label": label,
                    "confidence": label.get("confidence", 0.9),
                }
                jf.write(json.dumps(rec) + "\n")
                idx += 1
                s = ns
                done = ns["done"]
                steps += 1


def main():
    ap = argparse.ArgumentParser(description="Generate synthetic vLLM supervision from GridWorld/KeyDoor")
    ap.add_argument("--out", type=str, default=os.path.join("runs", "synth_vllm"))
    ap.add_argument("--n", type=int, default=1500, help="Number of frames (1k-5k typical)")
    ap.add_argument("--envs", type=str, default="GridWorld,KeyDoor")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--augment", action="store_true", help="Apply light color/brightness/contrast jitter")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
