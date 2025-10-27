from __future__ import annotations

import os
import sys
import argparse
from typing import Tuple, Set, List

# Ensure repo root and epci/ on path when launched from anywhere
THIS_DIR = os.path.dirname(__file__)
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
EPCI_ROOT = os.path.join(REPO_ROOT, "epci")
for p in (REPO_ROOT, EPCI_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)


def main():
    parser = argparse.ArgumentParser(description="KeyDoor with EPCI MapPlanner + Pygame renderer")
    parser.add_argument("--size", type=int, default=20, help="Grid size (NxN)")
    parser.add_argument("--walls", type=float, default=0.10, help="Wall density 0..0.5 (random walls)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for walls")
    parser.add_argument("--fps", type=float, default=12.0, help="Render FPS")
    parser.add_argument("--cell", type=int, default=16, help="Cell size in pixels (try 8..32 for large grids)")
    parser.add_argument("--max-steps", type=int, default=2000, help="Max steps before terminating run")
    args = parser.parse_args()

    try:
        import pygame  # noqa: F401
    except Exception:
        print("Pygame not installed. Install with: pip install pygame")
        sys.exit(1)

    # METARL env (KeyDoor)
    from metarl.envs.keydoor import KeyDoor

    # EPCI planner + renderer
    # Note: epci modules use relative imports like `from memory...`,
    # so we added epci/ to sys.path above. Importing either way is fine.
    try:
        from epci.memory.belief_map import BeliefMap  # type: ignore
        from epci.planning.map_planner import MapPlanner  # type: ignore
        from epci.game.pygame_renderer import GridworldPygameRenderer  # type: ignore
    except Exception:
        from memory.belief_map import BeliefMap  # type: ignore
        from planning.map_planner import MapPlanner  # type: ignore
        from game.pygame_renderer import GridworldPygameRenderer  # type: ignore

    size = int(max(4, args.size))
    goal = (size - 1, size - 1)

    # Optional random walls
    rng = None
    try:
        import random as _r
        _r.seed(int(args.seed))
        rng = _r
    except Exception:
        pass

    walls: Set[Tuple[int, int]] = set()
    if args.walls and float(args.walls) > 0:
        exclude = {(0, 0), goal, (0, size - 2), (size - 2, size - 1)}
        try:
            walls = KeyDoor.generate_walls(size, exclude, density=float(args.walls), rng=rng)
        except Exception:
            walls = set()

    env = KeyDoor(size=size, max_steps=args.max_steps, walls=walls)
    s = env.reset()

    # Belief map for MapPlanner (1-key abstraction)
    belief = BeliefMap(width=size, height=size, num_keys=1)
    planner = MapPlanner(belief)
    # For single-key KeyDoor: treat BeliefMap.door as the final goal cell
    belief.door = goal

    # Renderer
    renderer = GridworldPygameRenderer(size, size, cell=max(4, int(args.cell)), margin=12, fps=float(args.fps))
    # Make renderer lighter for very large grids
    try:
        renderer.minimal_render = True if size >= 60 else False
        renderer.hud_throttle = 3 if size >= 60 else 2
        renderer.fog_throttle = 2 if size >= 60 else 1
    except Exception:
        pass

    def _to_belief(p: Tuple[int, int]) -> Tuple[int, int]:
        # Env uses (row=x, col=y); belief expects (col, row)
        x, y = p
        return (y, x)

    def update_belief_from_env():
        # No fog in this env; mark entire grid as known/free except walls
        known = {(x, y) for x in range(size) for y in range(size)}
        free = {(x, y) for x in range(size) for y in range(size) if (x, y) not in env.walls}
        kpos = (_to_belief(env.key_pos) if (env.key_pos is not None and not env.has_key) else None)
        fast = {
            "visible": known,
            "door": _to_belief(goal),  # door concept -> final goal in this env
            "keys": [kpos],
            "collected": [env.has_key],
            "walls": set(_to_belief(p) for p in env.walls),
            "hazards": set(),
            "blocks": set(),
        }
        belief.known = set(known)
        belief.free = set(_to_belief(p) for p in free)
        belief.walls = set(_to_belief(p) for p in env.walls)
        belief.update_from_fast(fast)

    def planner_to_env_action(p_act: int) -> int:
        # MapPlanner actions: 0=UP,1=DOWN,2=LEFT,3=RIGHT,4=WAIT,5=INTERACT
        # KeyDoor actions:    0=Right,1=Down,2=Left,3=Up,4=Pickup
        if p_act == 0:
            return 3
        if p_act == 1:
            return 1
        if p_act == 2:
            return 2
        if p_act == 3:
            return 0
        if p_act == 5:
            # Interact -> pickup if on key and not holding
            if env.pos == env.key_pos and not env.has_key:
                return 4
            # Otherwise no-op fallback to a safe move: try to step towards goal
            return greedy_toward(env.pos, goal)
        # WAIT or unknown -> safe fallback
        return greedy_toward(env.pos, goal)

    def greedy_toward(pos: Tuple[int, int], tgt: Tuple[int, int]) -> int:
        px, py = pos
        gx, gy = tgt
        if px < gx:
            return 1  # Down
        if px > gx:
            return 3  # Up
        if py < gy:
            return 0  # Right
        if py > gy:
            return 2  # Left
        return 0

    total_reward = 0.0
    t = 0
    running = True
    try:
        while running:
            # Update belief for planner
            update_belief_from_env()
            ax, ay = env.pos
            # Plan next action
            p_act = planner.next_action(_to_belief((ax, ay)))
            a = planner_to_env_action(int(p_act))
            # Debug: log planner/env action and positions
            try:
                print(f"t={t} pos={env.pos} key={env.key_pos} has_key={env.has_key} p_act={p_act} a={a}")
            except Exception:
                pass

            ns = env.step(int(a))
            total_reward += float(ns.get("reward", 0.0))
            done = bool(ns.get("done"))

            # Render
            has_key = bool(ns.get("obs", {}).get("has_key", env.has_key))
            key_pos = tuple(ns.get("obs", {}).get("key_pos", env.key_pos)) if not has_key else None  # type: ignore[assignment]
            # Known entire grid for this env (no fog)
            known = {(x, y) for x in range(size) for y in range(size)}
            # Minimal action label
            act_label = f"planner={p_act} env_a={a}"
            keep = renderer.render(
                ax=ns.get("obs", {}).get("pos", env.pos)[0],
                ay=ns.get("obs", {}).get("pos", env.pos)[1],
                gx=goal[0],
                gy=goal[1],
                t=t,
                skill="KeyDoor",
                action=act_label,
                reward=float(ns.get("reward", 0.0)),
                total_reward=total_reward,
                comm_symbols="",
                comm_seq="",
                token_probs=None,
                plan_vec=None,
                reason_vec=None,
                action_log=None,
                key_pos=key_pos,
                has_key=has_key,
                walls=list(env.walls),
                hazards=[],
                keys=([env.key_pos] if (not has_key and env.key_pos is not None) else []),
                collected=[has_key],
                known=known,
                door_known=True,
                free=list(belief.free) if belief.free else None,
                blocks=[],
                turrets=[],
                beams=[],
                picked_key_index=(0 if (has_key and key_pos is not None) else None),
                keys_collected=(1 if has_key else 0),
                keys_total=1,
                status_text=f"KeyDoor on {size}x{size}",
                agents=None,
            )
            if not keep:
                break

            t += 1
            if done:
                # Briefly keep the final frame visible until user closes
                # Continue rendering idle frames so window stays responsive
                post = 0
                while post < 60:
                    keep = renderer.render(
                        ax=env.pos[0], ay=env.pos[1], gx=goal[0], gy=goal[1], t=t,
                        skill="KeyDoor", action="done", reward=0.0, total_reward=total_reward,
                        walls=list(env.walls), hazards=[], keys=[], collected=[env.has_key],
                        known=known, door_known=True, free=list(belief.free) if belief.free else None,
                        blocks=[], turrets=[], beams=[], status_text="Done",
                    )
                    if not keep:
                        break
                    post += 1
                break
    finally:
        try:
            renderer.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
