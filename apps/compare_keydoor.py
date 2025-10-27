from __future__ import annotations

import os
import sys
import argparse
import random
from typing import Tuple, Set, List, Optional

# Ensure repo root and epci on path
THIS_DIR = os.path.dirname(__file__)
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
EPCI_ROOT = os.path.join(REPO_ROOT, "epci")
for p in (REPO_ROOT, EPCI_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)


def build_env(size: int, walls_density: float, keys: int, seed: int, lock_order: Optional[List[int]], vision: int = 1):
    from metarl.envs.keydoor import KeyDoor
    from metarl.envs.multikeydoor import MultiKeyDoor
    goal = (size - 1, size - 1)
    rng = random.Random(seed)
    walls: Set[Tuple[int, int]] = set()
    exclude: Set[Tuple[int, int]] = {(0, 0), goal}
    kpos: List[Tuple[int, int]] = []
    if keys > 1:
        # Randomly sample unique key positions away from start/goal
        all_cells = [(x, y) for x in range(size) for y in range(size) if (x, y) not in exclude]
        rng.shuffle(all_cells)
        kpos = all_cells[:keys]
        exclude |= set(kpos)
    if walls_density > 0:
        try:
            walls = KeyDoor.generate_walls(size, exclude, density=float(walls_density), rng=rng)
        except Exception:
            walls = set()
    if keys > 1:
        env = MultiKeyDoor(size=size, max_steps=size * size * 4, keys=kpos, walls=walls, lock_order=lock_order, obs_radius=int(vision))
    else:
        # Randomize single key position as well
        all_cells = [(x, y) for x in range(size) for y in range(size) if (x, y) not in exclude]
        k = rng.choice(all_cells) if all_cells else (0, max(0, size - 2))
        env = KeyDoor(size=size, max_steps=size * size * 4, key_pos=k, walls=walls, obs_radius=int(vision))
    return env


def run_teacher(env, lock_order: Optional[List[int]]):
    from metarl.imitation.teacher_epci import EpciPlannerTeacher
    teacher = EpciPlannerTeacher(lock_order=lock_order)
    s = env.reset()
    done = bool(s.get('done'))
    steps = 0
    total_r = 0.0
    while not done and steps < getattr(env, 'max_steps', 10000):
        a = teacher.act_for_obs(env, s.get('obs', {}))
        s = env.step(int(a))
        total_r += float(s.get('reward', 0.0))
        done = bool(s.get('done'))
        steps += 1
    success = done and (tuple(s.get('obs', {}).get('pos', (-1, -1))) == env.goal)
    if hasattr(env, 'collected'):
        success = success and all(getattr(env, 'collected'))
    return {'steps': steps, 'reward': total_r, 'success': bool(success)}


def run_policy(env, policy_file: Optional[str], use_registry: bool = True, render: bool = True, fps: float = 12.0, cell: int = 10):
    from metarl.policy.policy import Policy
    from metarl.model_registry.registry import ModelRegistry
    from metarl.agents.memory_mapper import SimpleMapper
    # Build policy and try to load weights
    pi = Policy(action_n=5)
    loaded = False
    if policy_file and os.path.exists(policy_file):
        import json
        try:
            with open(policy_file, 'r', encoding='utf-8') as f:
                state = json.load(f)
            pi.load_state(state)
            loaded = True
        except Exception:
            loaded = False
    if (not loaded) and use_registry:
        try:
            reg = ModelRegistry()
            loaded = reg.load_best_into(pi)
        except Exception:
            loaded = False

    s = env.reset()
    done = bool(s.get('done'))
    steps = 0
    total_r = 0.0
    # Online mapper (novelty memory)
    mapper = SimpleMapper(size=getattr(env, 'size', s.get('obs', {}).get('size', 10)))
    renderer = None
    if render:
        try:
            from epci.game.pygame_renderer import GridworldPygameRenderer  # type: ignore
            renderer = GridworldPygameRenderer(env.size, env.size, cell=max(4, int(cell)), margin=12, fps=float(fps))
            renderer.minimal_render = True if env.size >= 60 else False
            renderer.hud_throttle = 3 if env.size >= 60 else 2
            renderer.fog_throttle = 2 if env.size >= 60 else 1
        except Exception:
            renderer = None
            render = False

    t = 0
    try:
        while not done and steps < getattr(env, 'max_steps', 10000):
            obs = s.get('obs', {})
            mapper.update(obs)
            valid = s.get('info', {}).get('valid_actions') if isinstance(s.get('info'), dict) else None
            # Get policy distribution then bias it with novelty to avoid oscillations
            p = pi.dist(obs)
            a = mapper.score_actions(p, valid, obs, beta=0.65, anti_backtrack=0.5)
            s = env.step(int(a))
            total_r += float(s.get('reward', 0.0))
            done = bool(s.get('done'))
            steps += 1
            if render and renderer is not None:
                pos = tuple(s.get('obs', {}).get('pos', (0, 0)))
                gx, gy = env.goal
                has_key = bool(s.get('obs', {}).get('has_key', False))
                walls = list(getattr(env, 'walls', []))
                key_pos = s.get('obs', {}).get('key_pos', None)
                keys = []
                coll = []
                if 'keys' in s.get('obs', {}) and 'collected' in s.get('obs', {}):
                    keys = list(s['obs']['keys'])
                    coll = list(s['obs']['collected'])
                else:
                    if key_pos is not None and not has_key:
                        keys = [key_pos]
                        coll = [False]
                    else:
                        keys = []
                        coll = [True]
                keep = renderer.render(
                    ax=pos[0], ay=pos[1], gx=gx, gy=gy, t=t,
                    skill='Policy', action=f'a={a}', reward=float(s.get('reward', 0.0)), total_reward=total_r,
                    walls=walls, hazards=[], keys=keys, collected=coll, known=set(mapper.known),
                    door_known=True, free=None, blocks=[], turrets=[], beams=[], status_text=f"Policy eval t={t}",
                )
                if not keep:
                    break
            t += 1
    finally:
        if renderer is not None:
            try:
                renderer.close()
            except Exception:
                pass
    success = done and (tuple(s.get('obs', {}).get('pos', (-1, -1))) == env.goal)
    if hasattr(env, 'collected'):
        success = success and all(getattr(env, 'collected'))
    return {'steps': steps, 'reward': total_r, 'success': bool(success)}


def main():
    parser = argparse.ArgumentParser(description='Compare EPCI Teacher vs Policy on KeyDoor/MultiKeyDoor')
    parser.add_argument('--size', type=int, default=40)
    parser.add_argument('--walls', type=float, default=0.10)
    parser.add_argument('--keys', type=int, default=1)
    parser.add_argument('--lock-order', type=str, default='')
    parser.add_argument('--seed', type=int, default=-1, help='Seed; <0 picks a random seed each run')
    parser.add_argument('--policy-file', type=str, default='')
    parser.add_argument('--no-registry', action='store_true', help='Do not try to load best policy from registry')
    parser.add_argument('--render', action='store_true', help='Render the policy run with Pygame')
    parser.add_argument('--fps', type=float, default=12.0)
    parser.add_argument('--cell', type=int, default=10)
    parser.add_argument('--vision', type=int, default=2, help='Local observation radius (cells)')
    args = parser.parse_args()

    lock_order = None
    if args.lock_order:
        try:
            lock_order = [int(x.strip()) for x in args.lock_order.split(',') if x.strip() != '']
        except Exception:
            lock_order = None

    # Resolve seed: if negative, choose a new random seed
    if args.seed is None or int(args.seed) < 0:
        run_seed = random.randint(0, 2**31 - 1)
        print(f"Random seed selected: {run_seed}")
    else:
        run_seed = int(args.seed)
    env_t = build_env(args.size, args.walls, max(1, int(args.keys)), seed=run_seed, lock_order=lock_order, vision=args.vision)
    tr = run_teacher(env_t, lock_order)
    print(f"Teacher: success={tr['success']} steps={tr['steps']} reward={tr['reward']:.2f}")

    env_p = build_env(args.size, args.walls, max(1, int(args.keys)), seed=run_seed, lock_order=lock_order, vision=args.vision)
    pr = run_policy(env_p, policy_file=(args.policy_file or None), use_registry=(not args.no_registry), render=args.render, fps=args.fps, cell=args.cell)
    print(f"Policy:  success={pr['success']} steps={pr['steps']} reward={pr['reward']:.2f}")

    if tr['success'] and pr['success']:
        diff = pr['steps'] - tr['steps']
        print(f"Delta steps (policy - teacher) = {diff}")


if __name__ == '__main__':
    main()
