from __future__ import annotations

import os
import sys
import json
import random
import argparse
from typing import Optional, List, Tuple, Set

THIS_DIR = os.path.dirname(__file__)
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
EPCI_ROOT = os.path.join(REPO_ROOT, "epci")
for p in (REPO_ROOT, EPCI_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from metarl.imitation.teacher_epci import EpciPlannerTeacher
from metarl.policy.policy import Policy
from metarl.policy.policy_gru import GRUPolicy
from metarl.agents.memory_mapper import SimpleMapper


def build_env(size: int, walls_density: float, keys: int, seed: int, vision: int, max_steps: int | None = None):
    from metarl.envs.keydoor import KeyDoor
    from metarl.envs.multikeydoor import MultiKeyDoor
    rng = random.Random(seed)
    goal = (size - 1, size - 1)
    exclude: Set[Tuple[int, int]] = {(0, 0), goal}
    # Keys
    kpos: List[Tuple[int, int]] = []
    if keys > 1:
        cells = [(x, y) for x in range(size) for y in range(size) if (x, y) not in exclude]
        rng.shuffle(cells)
        kpos = cells[:keys]
        exclude |= set(kpos)
    # Walls
    walls = KeyDoor.generate_walls(size, exclude, density=float(walls_density), rng=rng) if walls_density > 0 else set()
    # Env
    if keys > 1:
        env = MultiKeyDoor(size=size, max_steps=(max_steps or size*size*4), keys=kpos, walls=walls, obs_radius=vision)
    else:
        cells = [(x, y) for x in range(size) for y in range(size) if (x, y) not in exclude]
        k = rng.choice(cells) if cells else (0, max(0, size-2))
        env = KeyDoor(size=size, max_steps=(max_steps or size*size*4), key_pos=k, walls=walls, obs_radius=vision)
    return env


def run_teacher(env) -> dict:
    teacher = EpciPlannerTeacher()
    s = env.reset()
    done = bool(s.get('done'))
    steps = 0
    total = 0.0
    while not done and steps < getattr(env, 'max_steps', 10000):
        a = teacher.act_for_obs(env, s.get('obs', {}))
        s = env.step(int(a))
        total += float(s.get('reward', 0.0))
        done = bool(s.get('done'))
        steps += 1
    success = done and (tuple(s.get('obs', {}).get('pos', (-1, -1))) == env.goal)
    if hasattr(env, 'collected'):
        success = success and all(getattr(env, 'collected'))
    return {'steps': steps, 'reward': total, 'success': bool(success)}


def run_runtime_mapper(env, render: bool, fps: float, cell: int) -> dict:
    s = env.reset()
    pi = Policy(action_n=5)
    mapper = SimpleMapper(size=getattr(env, 'size', s.get('obs', {}).get('size', 10)))
    renderer = None
    if render:
        try:
            from epci.game.pygame_renderer import GridworldPygameRenderer  # type: ignore
            renderer = GridworldPygameRenderer(env.size, env.size, cell=max(4, int(cell)), margin=12, fps=float(fps))
            renderer.minimal_render = True if env.size >= 60 else False
            renderer.hud_throttle = 3 if env.size >= 60 else 2
            renderer.fog_throttle = 2 if env.size >= 60 else 1
        except Exception as e:
            print(f"Warning: render requested but failed to init pygame renderer: {e}")
            renderer = None
            render = False
    t = 0
    done = bool(s.get('done'))
    steps = 0
    total = 0.0
    try:
        while not done and steps < getattr(env, 'max_steps', 10000):
            obs = s.get('obs', {})
            mapper.update(obs)
            valid = s.get('info', {}).get('valid_actions') if isinstance(s.get('info'), dict) else None
            p = pi.dist(obs)
            a = mapper.score_actions(p, valid, obs, beta=0.65, anti_backtrack=0.5)
            s = env.step(int(a))
            total += float(s.get('reward', 0.0))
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
                keep = renderer.render(ax=pos[0], ay=pos[1], gx=gx, gy=gy, t=t,
                                       skill='RuntimeMapper', action=f'a={a}', reward=float(s.get('reward', 0.0)), total_reward=total,
                                       walls=walls, hazards=[], keys=keys, collected=coll, known=set(mapper.known),
                                       door_known=True, free=None, blocks=[], turrets=[], beams=[], status_text=f"t={t}")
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
    return {'steps': steps, 'reward': total, 'success': bool(success)}


def run_gru(env, policy_path: str, render: bool, fps: float, cell: int, step_cap: int | None = None, use_loop: bool = True, map_first: bool = True, map_target: float = 0.9) -> dict:
    s = env.reset()
    pi = GRUPolicy(action_n=5, hidden=64)
    mapper = SimpleMapper(size=getattr(env, 'size', s.get('obs', {}).get('size', 10)))
    if policy_path and os.path.exists(policy_path):
        try:
            with open(policy_path, 'r', encoding='utf-8') as f:
                state = json.load(f)
            pi.load_state_json(state)
        except Exception:
            print("Warning: could not load GRU policy; running with random init")
    else:
        print("GRU weights not found; skipping GRU run. Train via apps/train_bc_gru.py or pass --gru.")
        return {'steps': 0, 'reward': 0.0, 'success': False}
    pi.reset_state()
    renderer = None
    if render:
        try:
            from epci.game.pygame_renderer import GridworldPygameRenderer  # type: ignore
            renderer = GridworldPygameRenderer(env.size, env.size, cell=max(4, int(cell)), margin=12, fps=float(fps))
            renderer.minimal_render = True if env.size >= 60 else False
            renderer.hud_throttle = 3 if env.size >= 60 else 2
            renderer.fog_throttle = 2 if env.size >= 60 else 1
        except Exception as e:
            print(f"Warning: render requested but failed to init pygame renderer: {e}")
            renderer = None
            render = False
    t = 0
    done = bool(s.get('done'))
    steps = 0
    total = 0.0
    max_allow = min(getattr(env, 'max_steps', 10000), int(step_cap) if step_cap else 10_000_000)
    # Wider loop detector/backtracker
    from collections import deque, Counter
    recent_positions = deque(maxlen=40)  # longer horizon
    recent_edges = deque(maxlen=80)      # track traversed edges (pos->next)
    visit_count: dict[tuple[int, int], int] = {}
    move_dirs = {0: (0, 1), 1: (1, 0), 2: (0, -1), 3: (-1, 0)}  # right, down, left, up
    try:
        while not done and steps < max_allow:
            obs = s.get('obs', {})
            pos = tuple(obs.get('pos', (0, 0)))
            # Update mapper and compute coverage
            mapper.update(obs)
            coverage = 0.0
            try:
                coverage = len(mapper.known) / float(getattr(env, 'size', obs.get('size', 1)) ** 2)
            except Exception:
                coverage = 0.0
            recent_positions.append(pos)
            visit_count[pos] = visit_count.get(pos, 0) + 1
            valid = s.get('info', {}).get('valid_actions') if isinstance(s.get('info'), dict) else None
            # Policy distribution for tie-breaking
            p = pi.dist(obs)
            # Key-first heuristic: if not holding key, prefer grabbing/approaching it
            has_key = bool(obs.get('has_key', False))
            key_pos = obs.get('key_pos', None)
            a = None
            if not has_key:
                # If standing on key, pick it up
                if key_pos is not None and tuple(key_pos) == pos and (valid is None or 4 in valid):
                    a = 4
                # Otherwise, try to move closer toward known key position
                elif key_pos is not None and isinstance(key_pos, (list, tuple)):
                    kx, ky = int(key_pos[0]), int(key_pos[1])
                    px, py = int(pos[0]), int(pos[1])
                    cand = []
                    if kx > px:
                        cand.append(1)
                    elif kx < px:
                        cand.append(3)
                    if ky > py:
                        cand.append(0)
                    elif ky < py:
                        cand.append(2)
                    # keep only valid moves
                    if valid is not None:
                        cand = [c for c in cand if c in valid]
                    # choose by highest policy prob among candidates
                    if cand:
                        cand.sort(key=lambda aa: p[aa] if 0 <= aa < len(p) else -1.0, reverse=True)
                        a = cand[0]
            # Exploration-first override: map before heading to goal (and before key unless on it)
            if map_first and coverage < float(map_target):
                # Use mapper to choose exploration-biased action
                a = mapper.exploration_action(p, valid, obs)
            # Fall back to policy when no heuristic/map-first action chosen
            if a is None:
                a = pi.act(obs, valid_actions=valid, deterministic=False)
            # Optional loop detection and backtracking heuristic
            if use_loop:
                # Detect repeated patterns of length 2..6 at the tail
                loop_pattern = False
                if len(recent_positions) >= 8:
                    for k in range(2, 7):
                        if len(recent_positions) >= 2 * k:
                            if list(recent_positions)[-k:] == list(recent_positions)[-2*k:-k]:
                                loop_pattern = True
                                break
                # Low-novelty in a long window
                novelty_low = (
                    len(recent_positions) == recent_positions.maxlen and
                    (len(set(recent_positions)) / float(len(recent_positions))) <= 0.35
                )
                # Excessive edge reuse in the window
                edge_counts = Counter(recent_edges)
                heavy_edge = any(cnt >= 3 for cnt in edge_counts.values())
                if loop_pattern or novelty_low or heavy_edge:
                    cand = list(valid) if isinstance(valid, (list, tuple)) else [0, 1, 2, 3, 4]
                    move_cand = [c for c in cand if c in move_dirs]
                    if move_cand:
                        # Score: (edge_penalty, visits, -policy_prob)
                        scored: list[tuple[int, int, float, int, tuple[int,int]]] = []
                        for aa in move_cand:
                            dx, dy = move_dirs[aa]
                            nx, ny = pos[0] + dx, pos[1] + dy
                            v = visit_count.get((nx, ny), 0)
                            prob = float(p[aa]) if 0 <= aa < len(p) else 0.0
                            edge = (pos, (nx, ny))
                            edge_pen = 1 if edge in edge_counts else 0
                            scored.append((edge_pen, v, -prob, aa, (nx, ny)))
                        scored.sort()
                        a = scored[0][3]
                # Update recent_edges with the chosen action if it moves
            # Record chosen edge after action is selected
            s = env.step(int(a))
            try:
                if a in move_dirs:
                    dx, dy = move_dirs[a]
                    nxt_pos = (pos[0] + dx, pos[1] + dy)
                    recent_edges.append((pos, nxt_pos))
            except Exception:
                pass
            total += float(s.get('reward', 0.0))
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
                keep = renderer.render(ax=pos[0], ay=pos[1], gx=gx, gy=gy, t=t,
                                       skill='GRU', action=f'a={a}', reward=float(s.get('reward', 0.0)), total_reward=total,
                                       walls=walls, hazards=[], keys=keys, collected=coll, known=None,
                                       door_known=True, free=None, blocks=[], turrets=[], beams=[], status_text=f"t={t}")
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
    return {'steps': steps, 'reward': total, 'success': bool(success)}


def main():
    ap = argparse.ArgumentParser(description='Compare Teacher vs RuntimeMapper vs GRU policy')
    ap.add_argument('--size', type=int, default=60)
    ap.add_argument('--walls', type=float, default=0.10)
    ap.add_argument('--keys', type=int, default=1)
    ap.add_argument('--vision', type=int, default=2)
    ap.add_argument('--seed', type=int, default=-1, help='Seed; <0 picks a random seed per run')
    ap.add_argument('--render', action='store_true')
    ap.add_argument('--fps', type=float, default=12.0)
    ap.add_argument('--cell', type=int, default=10)
    ap.add_argument('--gru', type=str, default='metarl/model_registry/gru_policy.json')
    ap.add_argument('--max-steps', type=int, default=0, help='Cap per-episode steps (applies to all runs when >0)')
    ap.add_argument('--only-gru', action='store_true', help='Run only the GRU policy (respects --render)')
    ap.add_argument('--no-gru-loop', action='store_true', help='Disable GRU loop detector/backtracking')
    ap.add_argument('--gru-map-first', action='store_true', help='Bias GRU to map the maze before heading for goal/key')
    ap.add_argument('--gru-map-target', type=float, default=0.9, help='Coverage target [0..1] before GRU switches from mapping to task pursuit')
    args = ap.parse_args()

    if args.seed is None or int(args.seed) < 0:
        run_seed = random.randint(0, 2**31 - 1)
        print(f"Random seed selected: {run_seed}")
    else:
        run_seed = int(args.seed)

    cap = int(args.max_steps) if int(args.max_steps) > 0 else None
    if args.only_gru:
        env_g = build_env(args.size, args.walls, max(1, int(args.keys)), run_seed, args.vision, max_steps=cap)
        gr = run_gru(env_g, args.gru, render=args.render, fps=args.fps, cell=args.cell, step_cap=cap, use_loop=(not args.no_gru_loop), map_first=bool(args.gru_map_first), map_target=float(args.gru_map_target))
        print(f"GRU Policy:      success={gr['success']} steps={gr['steps']} reward={gr['reward']:.2f}")
        return

    env_t = build_env(args.size, args.walls, max(1, int(args.keys)), run_seed, args.vision, max_steps=cap)
    tr = run_teacher(env_t)
    print(f"Teacher:         success={tr['success']} steps={tr['steps']} reward={tr['reward']:.2f}")

    env_rm = build_env(args.size, args.walls, max(1, int(args.keys)), run_seed, args.vision, max_steps=cap)
    rr = run_runtime_mapper(env_rm, render=args.render, fps=args.fps, cell=args.cell)
    print(f"Runtime-Mapper:  success={rr['success']} steps={rr['steps']} reward={rr['reward']:.2f}")

    env_g = build_env(args.size, args.walls, max(1, int(args.keys)), run_seed, args.vision, max_steps=cap)
    gr = run_gru(env_g, args.gru, render=args.render, fps=args.fps, cell=args.cell, step_cap=cap, use_loop=(not args.no_gru_loop), map_first=bool(args.gru_map_first), map_target=float(args.gru_map_target))
    print(f"GRU Policy:      success={gr['success']} steps={gr['steps']} reward={gr['reward']:.2f}")

    if tr['success'] and rr['success']:
        print(f"Delta steps (RM - Teacher) = {rr['steps'] - tr['steps']}")
    if tr['success'] and gr['success']:
        print(f"Delta steps (GRU - Teacher) = {gr['steps'] - tr['steps']}")


if __name__ == '__main__':
    main()
