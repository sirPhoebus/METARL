from __future__ import annotations

import sys
import os
import json
import argparse
import re
import random
from collections import deque

from agent import make_gridworld_agent


def _coerce_grid_size(value):
    if isinstance(value, tuple):
        if len(value) == 2:
            return (int(value[0]), int(value[1]))
        if len(value) == 1:
            v = int(value[0])
            return (v, v)
    if isinstance(value, list):
        return _coerce_grid_size(tuple(value))
    if isinstance(value, str):
        s = value.strip()
        if not s:
            raise ValueError("size cannot be empty")
        if s.startswith("(") and s.endswith(")"):
            s = s[1:-1]
        s = s.replace("x", ",").replace("X", ",").replace("*", ",")
        if "," in s:
            raw = [p for p in s.split(",") if p.strip()]
        else:
            raw = [p for p in s.split() if p.strip()]
        if len(raw) == 2:
            return (int(raw[0]), int(raw[1]))
        if len(raw) == 1:
            v = int(raw[0])
            return (v, v)
        raise ValueError("size requires two integers")
    if isinstance(value, int):
        return (int(value), int(value))
    raise ValueError("invalid size value")


def _parse_grid_size(value):
    try:
        cols, rows = _coerce_grid_size(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if cols <= 0 or rows <= 0:
        raise argparse.ArgumentTypeError("size dimensions must be positive")
    return (cols, rows)


def _split_size_flags(argv):
    out: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg.startswith('--size'):
            tail = arg[len('--size'):]
            pieces = [tail] if tail else []
            i += 1
            while i < len(argv) and not argv[i].startswith('-'):
                pieces.append(argv[i])
                i += 1
            text = ' '.join(pieces)
            dims = re.findall(r'\d+', text)
            if not dims:
                raise argparse.ArgumentTypeError("--size expects numeric columns and rows")
            cols = int(dims[0])
            rows = int(dims[1]) if len(dims) > 1 else cols
            out.extend(['--size', str(cols), str(rows)])
            continue
        out.append(arg)
        i += 1
    return out


#python demo_gridworld_pygame.py --size 100 --hazards 25 --keys 4 --vision 3 --fps 24 --walls 0.25  --cell 10 --lock-order 0,1,2,3

def main():
    argv = _split_size_flags(sys.argv[1:])
    parser = argparse.ArgumentParser(description="Gridworld Pygame Demo")
    parser.add_argument('--size', type=int, nargs='*', default=[20, 20], help='Grid size as columns rows (accepts single value for square)')
    parser.add_argument('--hazards', type=int, default=3, help='Number of monsters')
    parser.add_argument('--walls', type=float, default=0.25, help='Wall density (0..0.5)')
    parser.add_argument('--keys', type=int, default=4, help='Number of keys')
    parser.add_argument('--blocks', type=int, default=0, help='Number of pushable blocks')
    parser.add_argument('--lock-order', type=str, default='', help='Comma-separated key order by index, e.g., 0,1,2,3')
    parser.add_argument('--vision', type=int, default=4, help='Fog-of-war Chebyshev radius; use 0 to disable')
    parser.add_argument('--hazard-interval', type=int, default=3, help='Hazards move every N steps')
    parser.add_argument('--fps', type=float, default=6.0, help='Render FPS')
    parser.add_argument('--agents', type=int, default=1, help='Number of agents sharing comm/knowledge')
    parser.add_argument('--agent', type=int, dest='agents', help='Alias for --agents')
    parser.add_argument('--cell', type=int, default=0, help='Cell size in pixels (0=auto)')
    parser.add_argument('--load', type=str, default='', help='Load custom grid by name or path (saved via grid editor)')
    parser.add_argument('--grids-dir', type=str, default=os.path.join('game', 'custom_grids'), help='Directory for custom grids')
    parser.add_argument('--turrets', type=int, default=0, help='Number of shooter turrets (ignored if custom grid provides them)')
    parser.add_argument('--turret-period', type=int, default=6, help='Turret firing period (steps)')
    parser.add_argument('--turret-duration', type=int, default=2, help='Turret active duration (steps)')
    # Performance/planning knobs
    parser.add_argument('--astar-pad', type=int, default=16, help='Padding around agent->target for bounded A* search')
    parser.add_argument('--hud-throttle', type=int, default=2, help='Update heavy HUD every N frames (1=every frame)')
    parser.add_argument('--fog-throttle', type=int, default=1, help='Update fog overlay every N frames (1=every frame)')
    parser.add_argument('--replan-interval', type=int, default=1, help='Only replan path every N steps unless obstructed (1=every step)')
    parser.add_argument('--minimal-render', action='store_true', help='Reduce rendering cost (no fog/free cells/heavy HUD)')
    args = parser.parse_args(argv)
    size_vals = list(args.size)
    if not size_vals:
        parser.error("--size requires at least one integer")
    if len(size_vals) == 1:
        size_vals = [size_vals[0], size_vals[0]]
    if len(size_vals) < 2:
        parser.error("--size requires two dimensions")
    args.size = (int(size_vals[0]), int(size_vals[1]))

    # Lazy import to allow headless usage without pygame
    try:
        import pygame  # noqa: F401
    except Exception:
        print("Pygame not installed. Install with: pip install pygame")
        sys.exit(1)

    from game.pygame_renderer import GridworldPygameRenderer

    # Optional: load custom grid to determine size ahead of agent creation
    loaded = None
    if args.load:
        # Resolve file path: explicit path or <grids-dir>/<name>.json
        cand = args.load
        if not os.path.isfile(cand):
            name = cand
            if not name.lower().endswith('.json'):
                name = name + '.json'
            cand = os.path.join(args.grids_dir, name)
        try:
            with open(cand, 'r', encoding='utf-8') as f:
                loaded = json.load(f)
        except Exception as e:
            print('Could not load custom grid:', cand, e)
            sys.exit(1)
        # Override size from loaded file
        try:
            args.size = _parse_grid_size(loaded.get('size', args.size))
        except Exception:
            pass

    # Build shared adapter and shared communication module for multi-agent
    from game.adapter import GridworldAdapter, GridworldAdapterConfig
    from zones.communication import CommunicationModule
    base_adapter = GridworldAdapter(GridworldAdapterConfig(size=args.size))
    shared_comm = CommunicationModule(
        vocab=["UP", "DOWN", "LEFT", "RIGHT", "GO", "STOP"],
        input_dim=base_adapter.stimulus_dim,
        latent_dim=24,
        embed_dim=24,
        k=3,
        use_attention=True,
        temperature=1.0,
    )
    # First agent (others created after env is fully configured)
    agent = make_gridworld_agent(size=args.size, attach_model_planners=False, adapter=base_adapter, shared_comm=shared_comm)
    env = agent.adapter.env

    def parse_cli_lock_order():
        if args.lock_order:
            try:
                return [int(x.strip()) for x in args.lock_order.split(',') if x.strip() != '']
            except Exception:
                return None
        return None

    def apply_loaded_layout(layout: dict):
        # Basic fields
        env.cfg.max_steps = None
        # If layout has vision_radius as null/None, fall back to CLI --vision
        _vr = layout.get('vision_radius') if isinstance(layout, dict) else None
        if _vr is None:
            env.cfg.vision_radius = (None if int(args.vision) <= 0 else int(args.vision))
        else:
            try:
                env.cfg.vision_radius = int(_vr)
            except Exception:
                env.cfg.vision_radius = None
        # Fixed layout objects
        env.agent = tuple(layout.get('agent', env.agent))
        env.goal = tuple(layout.get('door', env.goal))
        env.walls = set(tuple(p) for p in layout.get('walls', []))
        env.hazards = [tuple(p) for p in layout.get('hazards', [])]
        env.blocks = set(tuple(p) for p in layout.get('blocks', []))
        # Turrets
        env.turrets = [tuple(p) for p in layout.get('turrets', [])]
        env.turret_phase = [0 for _ in getattr(env, 'turrets', [])]
        # Keys
        env.keys = [tuple(p) for p in layout.get('keys', [])]
        K = len(env.keys)
        env.collected = [False] * K
        # Determine lock order: prefer file, else CLI, else default sequential
        order = layout.get('lock_order', None)
        cli_order = parse_cli_lock_order()
        chosen = None
        if isinstance(order, list) and len(order) == K:
            chosen = [int(x) for x in order]
        elif isinstance(cli_order, list) and len(cli_order) == K:
            chosen = [int(x) for x in cli_order]
        else:
            chosen = list(range(K))
        env.order = chosen
        env.order_progress = 0
        # Config knobs consistent with layout
        env.cfg.use_key_door = True
        env.cfg.num_keys = int(K)
        env.cfg.lock_order = list(env.order)
        env.cfg.wall_density = 0.0
        env.cfg.blocks = int(len(env.blocks))
        env.cfg.hazards = int(len(env.hazards))
        env.cfg.hazards_move = env.cfg.hazards > 0
        env.cfg.hazards_move_every = int(layout.get('hazards_move_every', max(1, int(args.hazard_interval))))
        # Turret config
        env.cfg.turrets = int(len(getattr(env, 'turrets', [])))
        env.cfg.turret_period = int(layout.get('turret_period', args.turret_period))
        env.cfg.turret_duration = int(layout.get('turret_duration', args.turret_duration))
        # Reset step counter
        env.steps = 0

    if loaded is not None:
        # Initialize env with loaded layout directly
        apply_loaded_layout(loaded)
        # Configure multi-agent avatars for loaded layouts
        try:
            env.cfg.num_agents = int(args.agents)
        except Exception:
            env.cfg.num_agents = 1
        try:
            env.num_agents = int(env.cfg.num_agents)
        except Exception:
            pass
        try:
            env.agents = [tuple(env.agent)]
            extra = max(0, int(env.cfg.num_agents) - 1)
            attempts_total = 0
            while extra > 0 and attempts_total < 1000:
                attempts_total += 1
                a = (random.randrange(env.width), random.randrange(env.height))
                if a == env.goal:
                    continue
                if a in env.walls or a in env.blocks or a in env.hazards or a in getattr(env, 'turrets', []) or a in getattr(env, 'keys', []):
                    continue
                if a in env.agents:
                    continue
                env.agents.append(a)
                extra -= 1
        except Exception:
            pass
        # Freeze reset to keep this layout when agent resets
        def _frozen_reset():
            # ensure adapter sees correct obs without re-randomizing
            return env._obs(), {}
        env.reset = _frozen_reset  # type: ignore
    else:
        # Apply environment config from CLI and reset
        env.cfg.wall_density = max(0.0, min(0.5, float(args.walls)))
        env.cfg.hazards = max(0, int(args.hazards))
        env.cfg.hazards_move = env.cfg.hazards > 0
        env.cfg.hazards_move_every = max(1, int(args.hazard_interval))
        env.cfg.num_keys = max(0, int(args.keys))
        env.cfg.blocks = max(0, int(args.blocks))
        # Shooter turrets from CLI
        env.cfg.turrets = max(0, int(args.turrets))
        env.cfg.turret_period = max(1, int(args.turret_period))
        env.cfg.turret_duration = max(1, int(args.turret_duration))
        # Parse lock-order
        if args.lock_order:
            try:
                order = [int(x.strip()) for x in args.lock_order.split(',') if x.strip() != '']
                env.cfg.lock_order = order
            except Exception:
                env.cfg.lock_order = None
        env.cfg.max_steps = None  # disable environment step cap; use ESC to quit
        # Multi-agent avatars
        try:
            env.cfg.num_agents = int(args.agents)
        except Exception:
            env.cfg.num_agents = 1
        # Keep env.num_agents in sync with cfg for reset()
        try:
            env.num_agents = int(env.cfg.num_agents)
        except Exception:
            pass
        env.cfg.vision_radius = None if int(args.vision) <= 0 else int(args.vision)
        # Re-reset env to apply changed layout knobs (walls/keys/hazards)
        env.reset()

    # Install shared knowledge after env is configured
    try:
        from memory.shared_knowledge import SharedKnowledge
        shared_knowledge = SharedKnowledge(width=env.width, height=env.height, num_keys=int(env.cfg.num_keys))
        agent.shared_knowledge = shared_knowledge
    except Exception:
        shared_knowledge = None

    # Spawn additional agents if requested, sharing comm and knowledge
    other_agents: list = []
    if int(args.agents) > 1:
        for _ in range(int(args.agents) - 1):
            a = make_gridworld_agent(size=args.size, attach_model_planners=False, adapter=base_adapter, shared_comm=shared_comm, shared_knowledge=shared_knowledge)
            # Ensure belief/map planner installed if fog-of-war
            if env.cfg.vision_radius is not None:
                try:
                    from memory.belief_map import BeliefMap
                    from planning.map_planner import MapPlanner
                    a.belief = BeliefMap(width=env.width, height=env.height, num_keys=int(env.cfg.num_keys))
                    a.map_planner = MapPlanner(a.belief)
                except Exception:
                    pass
            other_agents.append(a)

    # Ensure belief + map planner are installed now that fog is enabled
    if env.cfg.vision_radius is not None:
        try:
            from memory.belief_map import BeliefMap
            from planning.map_planner import MapPlanner
            agent.belief = BeliefMap(width=env.width, height=env.height, num_keys=int(env.cfg.num_keys))
            agent.map_planner = MapPlanner(agent.belief)
        except Exception:
            pass

    # Choose cell size
    cell = int(args.cell)
    if cell <= 0:
        # Try to fit roughly within ~800px width; allow tiny cells for huge grids
        target = 800
        cell = max(2, min(64, target // max(1, max(env.width, env.height))))

    renderer = GridworldPygameRenderer(env.width, env.height, cell=cell, margin=12, fps=float(args.fps))
    # Configure HUD throttle if supported
    try:
        renderer.hud_throttle = max(1, int(args.hud_throttle))
    except Exception:
        pass
    try:
        renderer.fog_throttle = max(1, int(args.fog_throttle))
    except Exception:
        pass
    try:
        renderer.minimal_render = bool(args.minimal_render)
    except Exception:
        pass
    recent: list[str] = []
    last_goal_desc = {'value': None}
    logged_hazards: set[tuple[int, int]] = set()
    logged_keys: set[int] = set()
    logged_door = False

    def step_cb(info):
        nonlocal logged_door
        t = info['t']
        skill = info['skill']
        action = info['action']
        reward = info['reward']
        total = info['total_reward']
        comm_symbols = " ".join(info.get('comm_symbols', [])[:6])
        comm_seq = " ".join(info.get('comm_seq', [])[:12])
        token_probs = info.get('token_probs', [])
        plan_vec = info.get('plan_vec', [])
        reason_vec = info.get('reason_vec', [])

        def add_log(message: str):
            recent.append(message)
            if len(recent) > 600:
                del recent[:len(recent) - 600]

        nav_actions = {"UP", "DOWN", "LEFT", "RIGHT"}
        if action.upper() not in nav_actions:
            add_log(f"[Action] t={t}: {skill} -> {action} (r={reward:.2f}, total={total:.2f})")

        belief = getattr(agent, 'belief', None)
        if belief is not None:
            for key_idx in sorted(belief.newly_seen_keys):
                if key_idx in logged_keys:
                    continue
                pos = belief.keys[key_idx]
                if pos is not None:
                    add_log(f"[Discovery] t={t}: Spotted key #{key_idx + 1} at {pos}")
                    logged_keys.add(key_idx)
            for pos in sorted(belief.newly_seen_hazards):
                if pos in logged_hazards:
                    continue
                add_log(f"[Discovery] t={t}: Hazard spotted at {pos}")
                logged_hazards.add(pos)
            if belief.newly_seen_door and belief.door is not None and not logged_door:
                add_log(f"[Discovery] t={t}: Located door at {belief.door}")
                logged_door = True
        # Multi-agent: union of known cells for fog overlay
        known_union = set()
        try:
            for a in [agent] + other_agents:
                b = getattr(a, 'belief', None)
                if b is not None and getattr(b, 'known', None) is not None:
                    known_union |= set(b.known)
        except Exception:
            known_union = set(belief.known) if belief is not None else None

        ax, ay = env.agent
        # Door position: if any agent knows it, use that; else fall back to env goal but mark unknown
        door_pos = None
        try:
            for a in [agent] + other_agents:
                b = getattr(a, 'belief', None)
                if b is not None and b.door is not None:
                    door_pos = b.door
                    break
        except Exception:
            door_pos = belief.door if belief is not None else None
        if door_pos is not None:
            gx, gy = door_pos
            door_known = True
        else:
            gx, gy = env.goal
            door_known = False
        # Active beams from turrets
        try:
            beams = list(env.active_beam_cells())
        except Exception:
            beams = []
        # Describe planner objective for HUD footer
        goal_desc = None
        planner = getattr(agent, 'map_planner', None)
        if planner is not None:
            obj = getattr(planner, 'last_obj', None)
            if obj == 'key':
                goal_desc = "Collect next key"
                order = getattr(planner, 'lock_order', None)
                progress = getattr(planner, 'lock_progress', 0)
                if order and progress < len(order):
                    goal_desc += f" (target index {order[progress]})"
            elif obj == 'door':
                goal_desc = "Unlock the door"
            elif obj == 'frontier':
                goal_desc = "Explore unexplored frontier"
            elif obj == 'fallback':
                goal_desc = "Fallback safe move"
        if goal_desc is None:
            goal_desc = f"Skill focus: {skill}"
        if goal_desc != last_goal_desc['value']:
            add_log(f"[Goal] t={t}: {goal_desc}")
            last_goal_desc['value'] = goal_desc
        picked_idx = info.get('picked_key_index')
        if picked_idx is not None:
            add_log(f"[Event] t={t}: Picked key #{picked_idx + 1}")
        term_reason = info.get('term_reason')
        if term_reason == 'success':
            add_log(f"[Event] t={t}: Door opened")
        elif term_reason == 'hazard_collision':
            add_log(f"[Event] t={t}: Hazard collision")
        total_agents = 1 + len(other_agents)
        # Build list of agent positions for multi-avatar rendering
        agents_list = []
        try:
            agents_list = list(getattr(env, 'agents', []))
        except Exception:
            agents_list = []
        # Let renderer handle viewport culling and caching; pass full sets/lists
        return renderer.render(
            ax, ay, gx, gy, t, skill, action, reward, total,
            comm_symbols=comm_symbols,
            comm_seq=comm_seq,
            token_probs=token_probs,
            plan_vec=plan_vec,
            reason_vec=reason_vec,
            action_log=list(recent),
            key_pos=None,
            has_key=(hasattr(env, 'collected') and all(env.collected) and len(env.collected) > 0),
            # Prefer belief when fog-of-war enabled; otherwise fall back to full env state
            walls=(list(agent.belief.walls) if getattr(agent, 'belief', None) is not None else list(env.walls)),
            hazards=list(env.hazards),
            keys=(list(agent.belief.keys) if getattr(agent, 'belief', None) is not None else list(getattr(env, 'keys', []))),
            collected=(list(agent.belief.collected) if getattr(agent, 'belief', None) is not None else list(getattr(env, 'collected', []))),
            known=known_union if known_union else None,
            door_known=door_known,
            free=(list(agent.belief.free) if getattr(agent, 'belief', None) is not None else None),
            # Always render blocks from env so they don't disappear under fog
            blocks=list(env.blocks),
            turrets=list(getattr(env, 'turrets', [])),
            beams=list(beams),
            picked_key_index=info.get('picked_key_index'),
            keys_collected=info.get('keys_collected'),
            keys_total=info.get('keys_total'),
            status_text=f"Agents: {total_agents} • {goal_desc}",
            agents=agents_list,
        )

    try:
        # Unified runner (works for 1+ agents)
        if True:
            # Multi-agent runner: step all avatars each tick (even if one agent)
            done = False
            t = 0
            # Ensure shared knowledge exists
            if getattr(agent, 'shared_knowledge', None) is None:
                from memory.shared_knowledge import SharedKnowledge
                agent.shared_knowledge = SharedKnowledge(width=env.width, height=env.height, num_keys=int(env.cfg.num_keys))
                for a in other_agents:
                    a.shared_knowledge = agent.shared_knowledge
            active_idx = 0
            # Recent position history per agent to detect oscillations/cycles
            try:
                agent_count = len(getattr(env, 'agents', [env.agent]))
            except Exception:
                agent_count = 1
            recent_pos = [deque(maxlen=20) for _ in range(agent_count)]
            toggle_count = [0 for _ in range(agent_count)]
            loop_hits = [0 for _ in range(agent_count)]
            escape_cooldown = [0 for _ in range(agent_count)]

            def detect_cycle(history: deque, max_pattern: int = 6) -> int:
                size = len(history)
                if size < 4:
                    return 0
                max_len = min(max_pattern, size // 2)
                seq = list(history)
                for length in range(2, max_len + 1):
                    if seq[-2 * length:-length] == seq[-length:]:
                        return length
                return 0
            # Cached paths per agent
            def make_cache():
                return {
                    'path': [],         # list[(x,y)] from next cell to target
                    'target': None,     # (x,y)
                    'cooldown': 0,      # steps until next optional replan
                }
            # Will be sized after seeing current agents
            path_cache: list[dict] = []
            while not done:
                # Compose per-agent observations and update beliefs + shared knowledge
                # Use fast obs when fog-of-war enabled, else full obs
                if env.cfg.vision_radius is not None:
                    obs_list = [env.obs_for_fast(i) for i in range(len(getattr(env, 'agents', [env.agent])))]
                else:
                    obs_list = [env.obs_for(i) for i in range(len(getattr(env, 'agents', [env.agent])))]
                n_agents = len(getattr(env, 'agents', [env.agent]))
                if not path_cache or len(path_cache) != n_agents:
                    path_cache = [make_cache() for _ in range(n_agents)]
                actions = [4] * n_agents  # all WAIT by default
                beliefs: list = []
                for idx, a in enumerate([agent] + other_agents):
                    # Update this agent's belief map from its own observation
                    try:
                        if a.belief is not None:
                            if env.cfg.vision_radius is not None and isinstance(obs_list[idx], dict):
                                a.belief.update_from_fast(obs_list[idx])
                            else:
                                a.belief.update_from_obs(obs_list[idx])
                            if a.shared_knowledge is not None:
                                a.shared_knowledge.publish_from_belief(a.belief)
                        beliefs.append(a.belief)
                    except Exception:
                        beliefs.append(None)
                # Merge shared knowledge back into each belief so door/keys propagate for planning/HUD
                try:
                    sk = getattr(agent, 'shared_knowledge', None)
                    if sk is not None:
                        for a in [agent] + other_agents:
                            if a.belief is not None:
                                sk.merge_into(a.belief)
                except Exception:
                    pass
                combined_known = set()
                combined_free = set()
                combined_walls = set()
                combined_blocks = set()
                combined_current_hazards = set()
                combined_seen_hazards = set()
                for b in beliefs:
                    if b is None:
                        continue
                    combined_known |= getattr(b, 'known', set())
                    combined_free |= getattr(b, 'free', set())
                    combined_walls |= getattr(b, 'walls', set())
                    combined_blocks |= getattr(b, 'blocks', set())
                    combined_current_hazards |= getattr(b, 'current_hazards', set())
                    combined_seen_hazards |= getattr(b, 'seen_hazards', set())
                for b in beliefs:
                    if b is None:
                        continue
                    b.known |= combined_known
                    b.free |= combined_free
                    b.walls |= combined_walls
                    b.blocks |= combined_blocks
                    b.current_hazards |= combined_current_hazards
                    b.seen_hazards |= combined_seen_hazards
                # Decide target for the active agent only (turn-based)
                def manhattan(p, q):
                    return abs(p[0]-q[0]) + abs(p[1]-q[1])
                keys_known = []
                door_pos = None
                sk = getattr(agent, 'shared_knowledge', None)
                if sk is not None:
                    for i, pos in enumerate(sk.keys):
                        if not sk.collected[i] and pos is not None:
                            keys_known.append((i, pos))
                    door_pos = sk.door
                if door_pos is None:
                    door_pos = env.goal
                # Respect lock order: target only the next required key if order is enforced
                expected_idx = None
                try:
                    if getattr(env, 'order', None):
                        prog = int(getattr(env, 'order_progress', 0))
                        if 0 <= prog < len(env.order):
                            expected_idx = int(env.order[prog])
                except Exception:
                    expected_idx = None
                if expected_idx is not None:
                    keys_known = [kv for kv in keys_known if kv[0] == expected_idx]
                # A* with optional bounding box
                walls = set(env.walls) | set(getattr(env, 'turrets', []))
                blocks = set(env.blocks)
                hazards_now = set(env.hazards)
                beams = set(env.active_beam_cells())
                def astar_path(start, target, occupied, pad: int = 12):
                    if start == target:
                        return []
                    import heapq
                    dirs = [(0,-1),(0,1),(-1,0),(1,0)]
                    def h(p, q):
                        return abs(p[0]-q[0]) + abs(p[1]-q[1])
                    # Bounding box around start/target with padding
                    minx = max(0, min(start[0], target[0]) - pad)
                    maxx = min(env.width - 1, max(start[0], target[0]) + pad)
                    miny = max(0, min(start[1], target[1]) - pad)
                    maxy = min(env.height - 1, max(start[1], target[1]) + pad)
                    def in_bounds(p):
                        return (minx <= p[0] <= maxx) and (miny <= p[1] <= maxy)
                    open_set = [(h(start, target), 0, start)]  # (f, g, node)
                    came = {start: None}
                    gscore = {start: 0}
                    visited = set()
                    while open_set:
                        f, g, cur = heapq.heappop(open_set)
                        if cur in visited:
                            continue
                        visited.add(cur)
                        if cur == target:
                            # reconstruct full path (excluding start)
                            path = []
                            c = cur
                            while came[c] is not None:
                                path.append(c)
                                c = came[c]
                            path.reverse()
                            return path
                        x, y = cur
                        for k,(dx,dy) in enumerate(dirs):
                            nx, ny = x+dx, y+dy
                            np = (nx, ny)
                            if not in_bounds(np):
                                continue
                            if np in walls or np in blocks or np in hazards_now or np in beams or np in occupied:
                                continue
                            tentative = g + 1
                            if tentative < gscore.get(np, 1e18):
                                gscore[np] = tentative
                                came[np] = cur
                                heapq.heappush(open_set, (tentative + h(np, target), tentative, np))
                    return []  # no path
                # Compute action for one agent this tick; rotate across agents up to once to avoid spin
                agent_positions = list(getattr(env, 'agents', [env.agent]))
                dirs = [(0,-1),(0,1),(-1,0),(1,0)]
                decided = False
                for attempt in range(n_agents):
                    idx = (active_idx + attempt) % n_agents
                    pos = agent_positions[idx]
                    # Cooldown tick for escape behavior
                    if escape_cooldown[idx] > 0:
                        escape_cooldown[idx] -= 1
                    # Select target for this idx
                    if keys_known:
                        target = keys_known[0][1]
                    else:
                        b = beliefs[idx] if idx < len(beliefs) else None
                        frontiers = []
                        try:
                            if b is not None:
                                frontiers = b.frontier_cells()
                        except Exception:
                            frontiers = []
                        try:
                            all_keys_collected = all(getattr(env, 'collected', []))
                        except Exception:
                            all_keys_collected = False
                        if frontiers:
                            frontiers = [f for f in frontiers if f != pos]
                        if all_keys_collected:
                            target = door_pos
                        elif frontiers:
                            target = min(frontiers, key=lambda p: manhattan(pos, p))
                        else:
                            target = door_pos
                    # If at target, decide INTERACT (unless door and keys remain)
                    if pos == target:
                        if target == door_pos and not all(getattr(env, 'collected', [])):
                            # Can't interact yet; try next agent this tick
                            continue
                        actions[idx] = 5
                        active_idx = idx
                        decided = True
                        break
                    # Else, compute a move with path caching
                    occupied = set(agent_positions); occupied.discard(pos)
                    cache = path_cache[idx]
                    need_replan = False
                    if cache['target'] != target or not cache['path']:
                        need_replan = True
                    else:
                        # If next step is invalid due to dynamic obstacles, replan
                        nxt = cache['path'][0]
                        if nxt in occupied or nxt in walls or nxt in blocks or nxt in hazards_now or nxt in beams:
                            need_replan = True
                    # Honor replan interval when not strictly necessary
                    if not need_replan and cache.get('cooldown', 0) > 0:
                        cache['cooldown'] -= 1
                    if need_replan or cache.get('cooldown', 0) <= 0:
                        pad = max(0, int(getattr(args, 'astar_pad', 16)))
                        path = astar_path(pos, target, occupied, pad=pad)
                        cache['path'] = path
                        cache['target'] = target
                        # Reset cooldown
                        interval = max(1, int(getattr(args, 'replan_interval', 1)))
                        cache['cooldown'] = interval - 1
                    # Take next step from cache
                    if cache['path']:
                        nx, ny = cache['path'][0]
                        # Pop only if we move
                        dx = nx - pos[0]; dy = ny - pos[1]
                        if (dx, dy) == (1, 0):
                            a0 = 3
                        elif (dx, dy) == (-1, 0):
                            a0 = 2
                        elif (dx, dy) == (0, 1):
                            a0 = 1
                        elif (dx, dy) == (0, -1):
                            a0 = 0
                        else:
                            a0 = 4
                        if a0 != 4:
                            # Commit step
                            cache['path'].pop(0)
                    else:
                        # Fallback to WAIT if no path
                        a0 = 4
                    # Predict next cell; detect oscillation for this idx
                    predicted = pos
                    if a0 in (0,1,2,3):
                        dx, dy = dirs[a0]
                        predicted = (pos[0] + dx, pos[1] + dy)
                    if not recent_pos[idx] or recent_pos[idx][-1] != pos:
                        recent_pos[idx].append(pos)
                    # 2-cycle detection (A<->B)
                    if len(recent_pos[idx]) >= 2 and predicted == recent_pos[idx][-2]:
                        toggle_count[idx] += 1
                    else:
                        toggle_count[idx] = 0
                    # General cycle detection on history
                    cyc_len = detect_cycle(recent_pos[idx])
                    a_final = a0
                    if toggle_count[idx] >= 1 or cyc_len >= 2:
                        # Build candidate list and score them to avoid recent cycles/backtracks
                        cycle_cells = set(list(recent_pos[idx])[-2 * cyc_len:]) if cyc_len >= 2 else set()
                        last_pos = recent_pos[idx][-1] if recent_pos[idx] else None
                        prev_pos = recent_pos[idx][-2] if len(recent_pos[idx]) >= 2 else None
                        candidates = []
                        for cand in (0,1,2,3):
                            dx, dy = dirs[cand]
                            nx, ny = pos[0] + dx, pos[1] + dy
                            np = (nx, ny)
                            if not (0 <= nx < env.width and 0 <= ny < env.height):
                                continue
                            if np in walls or np in blocks or np in hazards_now or np in beams or np in occupied:
                                continue
                            # Score: distance to target + penalties
                            score = manhattan(np, target)
                            # Penalize going back to previous and stepping into cycle cells
                            if prev_pos and np == prev_pos:
                                score += 5
                            if np in cycle_cells:
                                score += 3
                            # Penalize very recent cells to break loops
                            if last_pos and np == last_pos:
                                score += 2
                            # Light penalty for being close to many recently visited cells
                            recent_set = set(recent_pos[idx])
                            if np in recent_set:
                                score += 2
                            candidates.append((score, cand))
                        if candidates:
                            candidates.sort()
                            # Prefer an option different from the naive a0 if available
                            for _, c in candidates:
                                if c != a0:
                                    a_final = c
                                    break
                            else:
                                a_final = candidates[0][1]
                            loop_hits[idx] = 0
                            escape_cooldown[idx] = max(escape_cooldown[idx], 3)
                        else:
                            # No safe move besides WAIT
                            a_final = 4
                            loop_hits[idx] += 1
                            # If repeated cycles without good escape, pass relay to next agent immediately
                            if loop_hits[idx] >= 2:
                                continue
                    if a_final != 4:
                        actions[idx] = a_final
                        active_idx = idx
                        decided = True
                        break
                # Fallback: if no agent found a non-WAIT action this tick, nudge the active agent safely (or WAIT)
                if not decided:
                    idx = active_idx
                    pos = agent_positions[idx]
                    occupied = set(agent_positions); occupied.discard(pos)
                    a_final = 4
                    prev_pos = recent_pos[idx][-2] if len(recent_pos[idx]) >= 2 else None
                    best = None
                    for cand in (0,1,2,3):
                        dx, dy = dirs[cand]
                        nx, ny = pos[0] + dx, pos[1] + dy
                        np = (nx, ny)
                        if not (0 <= nx < env.width and 0 <= ny < env.height):
                            continue
                        if np in walls or np in blocks or np in hazards_now or np in beams or np in occupied:
                            continue
                        score = manhattan(np, target)
                        if prev_pos and np == prev_pos:
                            score += 5
                        best = (score, cand) if best is None or score < best[0] else best
                    if best is not None:
                        a_final = best[1]
                    actions[idx] = a_final
                # Step environment with all actions
                # Use fast stepping to avoid building heavy observations every tick
                if env.cfg.vision_radius is not None:
                    _, rew, done, info = env.step_multi_fast(actions, return_obs=False)
                else:
                    obs_next, rew, done, info = env.step_multi(actions)
                # Update recent positions after move
                try:
                    for i, p in enumerate(getattr(env, 'agents', [env.agent])):
                        if not recent_pos[i] or recent_pos[i][-1] != p:
                            recent_pos[i].append(p)
                except Exception:
                    pass
                # Share pickup instantly so planners don't keep interacting on a non-allowed or already-collected key
                try:
                    if isinstance(info, dict) and 'picked_key_index' in info and info['picked_key_index'] is not None:
                        if getattr(agent, 'shared_knowledge', None) is not None:
                            agent.shared_knowledge.publish_key_pickup(int(info['picked_key_index']))
                        # Activate next agent turn
                        active_idx = (active_idx + 1) % n_agents
                except Exception:
                    pass
                # Render and HUD
                cont = step_cb({
                    't': t,
                    'skill': 'multi',
                    'action': ','.join([agent.adapter.actions[a] for a in actions]) if hasattr(agent.adapter, 'actions') else str(actions),
                    'reward': rew,
                    'total_reward': 0.0,
                    'comm_symbols': [],
                    'comm_seq': [],
                    'plan_vec': [],
                    'reason_vec': [],
                    'token_probs': [],
                    'picked_key_index': info.get('picked_key_index'),
                    'keys_collected': info.get('keys_collected'),
                    'keys_total': info.get('keys_total'),
                    'term_reason': info.get('term_reason')
                })
                if cont is False:
                    break
                t += 1
            print('Episode result:', {'term_reason': info.get('term_reason', None), 'steps': t})
    finally:
        renderer.close()


if __name__ == "__main__":
    main()
