from __future__ import annotations

import os
import sys
import json
import random
import argparse
from typing import List, Dict, Any

THIS_DIR = os.path.dirname(__file__)
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
EPCI_ROOT = os.path.join(REPO_ROOT, "epci")
for p in (REPO_ROOT, EPCI_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from metarl.imitation.teacher_epci import EpciPlannerTeacher
from metarl.policy.policy_gru import GRUPolicy


def build_env(size: int, walls: float, keys: int, seed: int, vision: int, max_steps: int | None = None, ensure_solvable: bool = False):
    from metarl.envs.keydoor import KeyDoor
    from metarl.envs.multikeydoor import MultiKeyDoor
    rng = random.Random(seed)
    goal = (size - 1, size - 1)
    exclude = {(0, 0), goal}
    key_positions: List[tuple[int, int]] = []
    if keys > 1:
        cells = [(x, y) for x in range(size) for y in range(size) if (x, y) not in exclude]
        rng.shuffle(cells)
        key_positions = cells[:keys]
        exclude |= set(key_positions)
    def _neighbors(p: tuple[int,int]) -> list[tuple[int,int]]:
        x, y = p
        cand = [(x, y+1), (x+1, y), (x, y-1), (x-1, y)]
        out: list[tuple[int,int]] = []
        for nx, ny in cand:
            if 0 <= nx < size and 0 <= ny < size:
                out.append((nx, ny))
        return out

    def _bfs(start: tuple[int,int], goal: tuple[int,int], walls_local: set[tuple[int,int]]) -> bool:
        from collections import deque
        q = deque([start])
        seen = {start}
        while q:
            p = q.popleft()
            if p == goal:
                return True
            for nb in _neighbors(p):
                if nb in seen or nb in walls_local:
                    continue
                seen.add(nb)
                q.append(nb)
        return False

    walls_set: set[tuple[int,int]] = set()
    if keys > 1:
        walls_set = KeyDoor.generate_walls(size, exclude, density=float(walls), rng=rng) if walls > 0 else set()
        return MultiKeyDoor(size=size, max_steps=(max_steps or size*size*4), keys=key_positions, walls=walls_set, obs_radius=vision)
    else:
        door_pos = (size - 2, size - 1)
        tries = 0
        while True:
            tries += 1
            cells = [(x, y) for x in range(size) for y in range(size) if (x, y) not in exclude]
            k = rng.choice(cells) if cells else (0, max(0, size-2))
            ex2 = set(exclude) | {k, door_pos}
            walls_set = KeyDoor.generate_walls(size, ex2, density=float(walls), rng=rng) if walls > 0 else set()
            if not ensure_solvable:
                break
            ok1 = _bfs((0,0), k, walls_set | {door_pos})
            ok2 = _bfs(k, goal, walls_set)
            if ok1 and ok2:
                break
            if tries > 200:
                break
        return KeyDoor(size=size, max_steps=(max_steps or size*size*4), key_pos=k, walls=walls_set, obs_radius=vision)


def collect_demos(target_successes: int, size: int, walls: float, keys: int, vision: int, seed: int, *, max_steps_cap: int, success_only: bool = True, solvable: bool = False) -> List[Dict[str, Any]]:
    teacher = EpciPlannerTeacher()
    demos: List[Dict[str, Any]] = []
    successes = 0
    attempts = 0
    print("Collecting demos... target_successes", target_successes, "size", size, "walls", walls, "keys", keys, "vision", vision, "cap", max_steps_cap)
    while successes < target_successes and attempts < target_successes * 10:
        env = build_env(size, walls, keys, seed + attempts, vision, max_steps=max_steps_cap, ensure_solvable=solvable)
        s = env.reset()
        done = bool(s.get('done'))
        steps = 0
        ep_traj: List[Dict[str, Any]] = []
        while not done and steps < max_steps_cap:
            a = teacher.act_for_obs(env, s.get('obs', {}))
            ep_traj.append({'obs': s.get('obs', {}), 'act': int(a)})
            s = env.step(int(a))
            done = bool(s.get('done'))
            steps += 1
        pos = tuple(s.get('obs', {}).get('pos', (-1, -1)))
        has_key = bool(s.get('obs', {}).get('has_key', True))
        success = (pos == env.goal) and has_key
        timed_out = (steps >= max_steps_cap) and not success
        if success or not success_only:
            demos.extend(ep_traj)
            if success:
                successes += 1
        attempts += 1
        print("  Attempt", attempts, "successes", successes, "/", target_successes, "steps", steps, "success", success, "timeout", timed_out)
    print("Collected {} transitions from {} attempts ({} successes).".format(len(demos), attempts, successes))
    return demos


def make_sequences(demos: List[Dict[str, Any]], seq_len: int = 32) -> List[Dict[str, Any]]:
    seqs: List[Dict[str, Any]] = []
    cur_obs: List[Dict[str, Any]] = []
    cur_act: List[int] = []
    for d in demos:
        cur_obs.append(d['obs'])
        cur_act.append(int(d['act']))
        if len(cur_obs) >= seq_len:
            seqs.append({'obs': cur_obs, 'act': cur_act})
            cur_obs = []
            cur_act = []
    if cur_obs:
        seqs.append({'obs': cur_obs, 'act': cur_act})
    return seqs


def main():
    ap = argparse.ArgumentParser(description='Train GRU policy by behavior cloning from EPCI teacher')
    ap.add_argument('--episodes', type=int, default=50)
    ap.add_argument('--size', type=int, default=40)
    ap.add_argument('--walls', type=float, default=0.10)
    ap.add_argument('--keys', type=int, default=1)
    ap.add_argument('--vision', type=int, default=2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--seq-len', type=int, default=32)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--out', type=str, default='metarl/model_registry/gru_policy.json')
    ap.add_argument('--success-only', action='store_true')
    ap.add_argument('--max-steps', type=int, default=0, help='Cap per-episode steps during collection; 0 uses 2*N*N')
    ap.add_argument('--solvable', action='store_true', help='Regenerate maps until solvable (start->key and key->goal)')
    args = ap.parse_args()

    cap = int(args.max_steps) if int(args.max_steps) > 0 else int(args.size) * int(args.size) * 2
    demos = collect_demos(args.episodes, args.size, args.walls, max(1, int(args.keys)), args.vision, args.seed, max_steps_cap=cap, success_only=bool(args.success_only), solvable=bool(args.solvable))
    seqs = make_sequences(demos, args.seq_len)
    random.shuffle(seqs)
    pi = GRUPolicy(action_n=5, hidden=64, lr=1e-3)

    def batches(lst, bs):
        for i in range(0, len(lst), bs):
            yield lst[i:i+bs]

    print("Training GRU on {} sequences (len~{}), epochs={}, batch={}...".format(len(seqs), args.seq_len, args.epochs, args.batch))
    for ep in range(args.epochs):
        total = 0.0
        count = 0
        random.shuffle(seqs)
        for batch in batches(seqs, args.batch):
            loss = pi.bc_update_sequences(batch)
            total += loss
            count += 1
        avg = total / max(1, count)
        print("epoch {}/{} bc_loss={:.4f}".format(ep+1, args.epochs, avg))

    # Save JSON weights
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(pi.state_dict_json(), f)
    print("Saved GRU policy to {}".format(args.out))


if __name__ == '__main__':
    main()
