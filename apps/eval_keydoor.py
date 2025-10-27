from __future__ import annotations

import os
import sys
import time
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
    if keys > 1:
        # default spread of keys along top row near right side
        kpos: List[Tuple[int, int]] = []
        for i in range(keys):
            x = min(size - 2, i)
            y = max(0, size - 2)
            kpos.append((x, y))
        exclude |= set(kpos)
    if walls_density > 0:
        try:
            walls = KeyDoor.generate_walls(size, exclude, density=float(walls_density), rng=rng)
        except Exception:
            walls = set()
    if keys > 1:
        env = MultiKeyDoor(size=size, max_steps=size * size * 4, keys=kpos, walls=walls, lock_order=lock_order, obs_radius=int(vision))
    else:
        env = KeyDoor(size=size, max_steps=size * size * 4, walls=walls, obs_radius=int(vision))
    return env


def run_episode(env, teacher, render: bool = False, fps: float = 12.0, cell: int = 10) -> dict:
    s = env.reset()
    done = bool(s.get('done'))
    steps = 0
    total_r = 0.0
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
    start_t = time.time()
    try:
        while not done and steps < getattr(env, 'max_steps', 10000):
            a = teacher.act_for_obs(env, s.get('obs', {}))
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
                    skill='KeyDoor', action=f'a={a}', reward=float(s.get('reward', 0.0)), total_reward=total_r,
                    walls=walls, hazards=[], keys=keys, collected=coll, known={(x, y) for x in range(env.size) for y in range(env.size)},
                    door_known=True, free=None, blocks=[], turrets=[], beams=[], status_text=f"Eval t={t}",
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
    dur = time.time() - start_t
    success = bool(s.get('done')) and (tuple(s.get('obs', {}).get('pos', (-1, -1))) == env.goal) and (bool(s.get('obs', {}).get('has_key', True)))
    return {'steps': steps, 'reward': total_r, 'success': success, 'seconds': dur}


def main():
    parser = argparse.ArgumentParser(description='Evaluate EPCI MapPlanner on KeyDoor/MultiKeyDoor')
    parser.add_argument('--size', type=int, default=100)
    parser.add_argument('--walls', type=float, default=0.10)
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--keys', type=int, default=1, help='Number of keys (>1 uses MultiKeyDoor)')
    parser.add_argument('--lock-order', type=str, default='', help='Comma-separated key order indices (e.g., 0,1,2)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--vision', type=int, default=2, help='Local observation radius (cells)')
    parser.add_argument('--fps', type=float, default=12.0)
    parser.add_argument('--cell', type=int, default=8)
    args = parser.parse_args()

    lock_order = None
    if args.lock_order:
        try:
            lock_order = [int(x.strip()) for x in args.lock_order.split(',') if x.strip() != '']
        except Exception:
            lock_order = None

    # Teacher
    from metarl.imitation.teacher_epci import EpciPlannerTeacher
    teacher = EpciPlannerTeacher(lock_order=lock_order)

    # Episodes
    results = []
    for i in range(args.episodes):
        env = build_env(args.size, args.walls, max(1, int(args.keys)), seed=args.seed + i, lock_order=lock_order, vision=args.vision)
        res = run_episode(env, teacher, render=args.render and i == 0, fps=args.fps, cell=args.cell)
        results.append(res)
        print(f"Episode {i+1}/{args.episodes}: steps={res['steps']} reward={res['reward']:.2f} success={res['success']} secs={res['seconds']:.2f}")

    succ = sum(1 for r in results if r['success'])
    avg_steps = sum(r['steps'] for r in results) / max(1, len(results))
    avg_secs = sum(r['seconds'] for r in results) / max(1, len(results))
    print(f"Summary: success_rate={succ}/{len(results)} avg_steps={avg_steps:.1f} avg_secs={avg_secs:.2f}")


if __name__ == '__main__':
    main()
