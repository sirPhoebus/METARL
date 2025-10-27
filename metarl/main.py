from typing import Dict, Any, List, Tuple
import argparse
import os
import json
import random
from metarl.envs.gridworld import GridWorld
from metarl.policy.policy import Policy
from metarl.policy.replay import Replay
from metarl.imitation.imitation_trainer import ImitationTrainer
from metarl.imitation.dagger_buffer import DAggerBuffer
from metarl.imitation.teacher import Teacher
from metarl.ssl.ssl_encoder import SSLEncoder
from metarl.ssl.intrinsic_reward import IntrinsicReward
from metarl.ssl.world_model import WorldModel
from metarl.orchestrator.orchestrator import Orchestrator
from metarl.orchestrator.context_builder import ContextBuilder
from metarl.curriculum.scheduler import Curriculum
from metarl.eval.evaluator import Evaluator
from metarl.eval.report_gen import ReportGenerator
from metarl.visual_llm.interface import VisualLLM
from metarl.model_registry.registry import ModelRegistry
from metarl.imitation.uncertainty_gate import UncertaintyGate
from metarl.tasks.loader import load_specs, make_env_from_spec
from metarl.logging.telemetry import TelemetryLogger
from metarl.logging.recorder import EpisodeRecorder
from metarl.metrics.consistency import consistency_score
from metarl.metrics.consistency import categorical_consistency
from metarl.scheduling.refresh import EncoderRefresh
from metarl.envs.keydoor import KeyDoor


def collect(policy: Policy, env: GridWorld, vllm: VisualLLM | None, intrinsic_bonus: bool = False, intr=None,
            dagger: bool = False, teacher=None, gate: UncertaintyGate | None = None, demo_buffer=None,
            seen_scenes: set | None = None, encode_fn=None, world_model=None,
            recorder: EpisodeRecorder | None = None, task_name: str | None = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    traj: List[Dict[str, Any]] = []
    s = env.reset()
    done = s["done"]
    last_summary = {"obs": s["obs"]}
    deltas = 0
    novel = 0
    steps = 0
    conf_sum = 0.0
    cons_sum = 0.0
    cat_cons_match = 0.0
    blocked_viol = 0
    # record initial frame
    if recorder is not None:
        recorder.add_frame(s.get("frame"), caption="t=0 init")
    while not done:
        valid = s.get("info", {}).get("valid_actions") if isinstance(s.get("info"), dict) else None
        a = policy.act(s["obs"], valid_actions=valid)  # masked act if provided
        ns = env.step(a)
        if vllm is not None:
            desc = vllm.describe({"obs": ns["obs"], "last_state_summary": last_summary, "agent_action": a, "frame_t": ns.get("frame")})
        else:
            desc = {}
        if recorder is not None:
            cap = f"a={a} r={ns.get('reward',0):.2f} pos={ns.get('obs',{}).get('pos')}"
            recorder.add_frame(ns.get("frame"), caption=cap)
        if desc.get("delta_update") is not None:
            deltas += 1
        # count safety violation for KeyDoor
        info = ns.get("info", {})
        if info.get("blocked"):
            blocked_viol += 1
        # accumulate interpretability confidence
        try:
            conf_sum += float(desc.get("confidence", 0.0))
        except Exception:
            pass
        if seen_scenes is not None:
            sd = str(desc.get("scene_description"))
            if sd not in seen_scenes:
                seen_scenes.add(sd)
                novel += 1
        last_summary = {"obs": ns["obs"]}
        # DAgger: request label on high-uncertainty states
        if dagger and gate is not None and teacher is not None and demo_buffer is not None:
            u = policy.entropy(s["obs"])  # normalized 0..1
            if gate.needs_teacher(u):
                expert_a = teacher.act_for_obs(env, s["obs"])  # type: ignore[arg-type]
                demo_buffer.add([{ "obs": s["obs"], "act": int(expert_a) }], task_name=task_name)

        tr = {"s": s, "a": a, "ns": ns}
        bonus = intr.compute(tr) if intrinsic_bonus and intr else 0.0
        # consistency wrt vLLM delta
        if encode_fn is not None and world_model is not None:
            cons_sum += consistency_score(encode_fn, world_model, tr, desc.get("delta_update"))
            cat = categorical_consistency(tr, desc.get("delta_update"))
            cat_cons_match += cat.get("overall", 0.0)
        traj.append({"obs": s["obs"], "act": a, "rew": ns["reward"] + bonus, "next": ns["obs"], "vllm": desc})
        s = ns
        done = ns["done"]
        steps += 1
    # metrics from this rollout
    _metrics = {
        "delta_event_rate": (deltas / max(1, steps)),
        "semantic_novelty": (novel / max(1, steps)),
        "interpretability": (conf_sum / max(1, steps)),
        "consistency": (cons_sum / max(1, steps)),
        "cat_consistency": (cat_cons_match / max(1, steps)),
        "violations": blocked_viol,
    }
    return traj, _metrics


def build_context(telemetry: Dict[str, Any], task_bank: Dict[str, Any], budget: Dict[str, Any]) -> Dict[str, Any]:
    return ContextBuilder().build(telemetry, task_bank, budget)


def main():
    ap = argparse.ArgumentParser(description="MetaRL training loop")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--start-level", type=int, default=None, dest="start_level")
    ap.add_argument("--task", type=str, default=None, help="Force a task name like tier1_keydoor")
    ap.add_argument("--postsolve-rl", type=int, default=0, dest="postsolve_rl",
                    help="Run N RL episodes after competence > 0.95")
    ap.add_argument("--randomize-config", type=str, default=None, dest="randomize_config",
                    help="Randomize environment configurations: 'always', 'after:N' (e.g. 'after:10'), or None")
    ap.add_argument("--no-vllm", action="store_true", help="Disable Visual LLM calls even if configured")
    ap.add_argument("--policy-mlp", type=int, default=0, help="Use a 1-hidden-layer MLP policy head with this hidden size (0 = linear)")
    ap.add_argument("--grid-size-range", type=str, default=None,
                    help="For GridWorld training, vary size over inclusive range 'min:max' (e.g., '4:8')")
    ap.add_argument("--keydoor-size-range", type=str, default=None,
                    help="For KeyDoor training, vary size over inclusive range 'min:max' (e.g., '5:8')")
    ap.add_argument("--force-keydoor-wall-density", type=float, default=None,
                    help="Override KeyDoor wall density for all generated configs (e.g., 0.12)")
    ap.add_argument("--bc-steps", type=int, default=20,
                    help="Behavior Cloning gradient steps per BC episode (default: 20)")
    ap.add_argument("--reset", action="store_true", help="Remove saved policy, demo buffer, and env configs before starting")
    ap.add_argument("--large-size-focus", action="store_true", help="Bias size selection to the upper end of the configured range")
    ap.add_argument("--keydoor-wall-density-range", type=str, default=None,
                    help="Range 'min:max' to sample KeyDoor wall density each resample (e.g., '0.0:0.18')")
    ap.add_argument("--include-corridor-config", action="store_true",
                    help="Include targeted KeyDoor corridor config (5x5: key=(2,0), door=(2,4), start=(0,0)) periodically")
    ap.add_argument("--force-corridor-episodes", type=int, default=0,
                    help="For the first N episodes, force the corridor config whenever KeyDoor size is 5 (overrides periodic injection)")
    ap.add_argument("--resample-interval", type=int, default=5,
                    help="Resample environment configuration every N episodes when randomize-config is set (default: 5)")
    ap.add_argument("--intrinsic-scale", type=float, default=0.1, help="Scale for intrinsic curiosity bonus during RL episodes")
    ap.add_argument("--rl-ratio", type=float, default=0.0, help="Force a fraction (0..1) of episodes to RL+Curiosity")
    ap.add_argument("--ensure-solvable", action="store_true", help="Regenerate walls until teacher can solve (KeyDoor)")
    ap.add_argument("--entropy-bonus", type=float, default=0.0, help="Entropy bonus coefficient for policy gradient updates")
    ap.add_argument("--randomize-grid-start-goal", action="store_true", help="Randomize GridWorld start position per resample")
    args = ap.parse_args()
    # Optional reset of saved artifacts
    if args.reset:
        for f in ("metarl_policy.json", "metarl_demo_buffer.json", "metarl_env_configs.json"):
            if os.path.exists(f):
                try:
                    os.remove(f)
                    print(f"Removed {f}")
                except Exception:
                    pass
        print("Reset complete\n")

    # Setup components
    env = GridWorld()
    policy = Policy(hidden=(args.policy_mlp if args.policy_mlp and args.policy_mlp > 0 else None), entropy_coeff=float(args.entropy_bonus))
    # Load policy from disk for continual learning
    policy_path = "metarl_policy.json"
    if os.path.exists(policy_path):
        with open(policy_path, 'r') as f:
            policy.load_state(json.load(f))
        print(f"Loaded policy from previous runs")
    replay = Replay()
    demo_buffer = DAggerBuffer()
    # Load demo buffer from disk for continual learning
    demo_buffer_path = "metarl_demo_buffer.json"
    if demo_buffer.load(demo_buffer_path):
        print(f"Loaded {len(demo_buffer.data)} demos from previous runs")
    imitation = ImitationTrainer()
    teacher = Teacher()
    ssl = SSLEncoder(embed_dim=8, lr=0.05)
    world_model = WorldModel(embed_dim=8, action_n=5, lr=0.05)
    intr = IntrinsicReward(encode_fn=ssl.encode, world_model=world_model, scale=float(args.intrinsic_scale))
    orchestrator = Orchestrator()
    orchestrator.load_from_disk()
    curriculum = Curriculum()
    evaluator = Evaluator()
    reporter = ReportGenerator()
    # Visual LLM optional
    try:
        vllm = None if args.no_vllm else VisualLLM()
    except Exception:
        vllm = None
    registry = ModelRegistry()
    telemetry_logger = TelemetryLogger()
    gate = UncertaintyGate(threshold=0.7)

    telemetry: Dict[str, Any] = {"steps": 0, "level": 0, "competence": 0.0, "semantic_novelty": 0.0, "delta_event_rate": 0.0, "interpretability": 0.0, "competence_slope": 0.0}
    recent_success: List[float] = []
    seen_scenes: set = set()
    task_bank: Dict[str, Any] = load_specs()
    budget: Dict[str, Any] = {"episodes": 10}

    # For evaluator, will set env_ctor per sampled task
    env_ctor = lambda: GridWorld()

    episodes = int(args.episodes)
    refresh = EncoderRefresh(interval=5, duration=1, warmup=0)
    # Optional GridWorld size schedule
    grid_range: tuple[int, int] | None = None
    if args.grid_size_range:
        try:
            parts = args.grid_size_range.split(":")
            lo, hi = int(parts[0]), int(parts[1])
            if lo > 0 and hi >= lo:
                grid_range = (lo, hi)
                print(f"GridWorld size schedule: {lo}..{hi}")
        except Exception:
            grid_range = None
    # Optional KeyDoor size schedule
    keydoor_range: tuple[int, int] | None = None
    if args.keydoor_size_range:
        try:
            parts = args.keydoor_size_range.split(":")
            lo, hi = int(parts[0]), int(parts[1])
            if lo > 0 and hi >= lo:
                keydoor_range = (lo, hi)
                print(f"KeyDoor size schedule: {lo}..{hi}")
        except Exception:
            keydoor_range = None
    # Optional KeyDoor wall density range
    keydoor_wall_range: tuple[float, float] | None = None
    if args.keydoor_wall_density_range:
        try:
            parts = args.keydoor_wall_density_range.split(":")
            lo, hi = float(parts[0]), float(parts[1])
            if hi < lo:
                lo, hi = hi, lo
            lo = max(0.0, lo)
            hi = min(0.9, hi)
            keydoor_wall_range = (lo, hi)
            print(f"KeyDoor wall density range: {lo:.2f}..{hi:.2f}")
        except Exception:
            keydoor_wall_range = None
    # Optional: set initial level or force task for the whole run
    forced_task_name = None
    if args.start_level is not None:
        curriculum.level = max(0, int(args.start_level))
    if args.task:
        forced_task_name = args.task.strip()
    prev_strategy: str | None = None
    postsolve_started = False
    postsolve_remaining = 0
    # Cache task-specific environment configuration to ensure consistency across episodes AND runs
    env_config_path = "metarl_env_configs.json"
    cached_env_config: Dict[str, Any] = {}
    randomize_after_episode = None
    if args.randomize_config:
        if args.randomize_config == "always":
            randomize_after_episode = 0
            print("Randomization: ALWAYS (every episode)")
        elif args.randomize_config.startswith("after:"):
            randomize_after_episode = int(args.randomize_config.split(":")[1])
            print(f"Randomization: After episode {randomize_after_episode} (curriculum approach)")
    else:
        if os.path.exists(env_config_path):
            with open(env_config_path, 'r') as f:
                cached_env_config = json.load(f)
            print(f"Loaded environment configs for {len(cached_env_config)} tasks")
    for ep in range(episodes):
        # reset per-episode cost accumulators
        costs_demo_minutes = 0.0
        ctx = build_context(telemetry, task_bank, budget)
        decision = orchestrator.pick(ctx)
        # Periodic encoder refresh: force SSL-only on schedule
        if refresh.should_refresh(ep):
            decision = {"strategy": "SSL-only", "level": decision.get("level", 0)}
        # Exploration ratio: force some episodes to RL+Curiosity
        try:
            if 0.0 < float(args.rl_ratio) <= 1.0:
                if random.random() < float(args.rl_ratio):
                    decision = {"strategy": "RL+Curiosity", "level": decision.get("level", 0)}
        except Exception:
            pass
        # Determine task first
        if forced_task_name:
            task = {"name": forced_task_name, "level": curriculum.level}
        else:
            task = curriculum.sample(level=decision.get("level", 0))
        # Warm-start: even for forced tasks or higher start levels, do a minimal warm-start
        # If starting at level 0 and no forced task: episodes 0-1 Ask-Teacher, 2-3 BC
        # If forced task or start-level >=1: episode 0 Ask-Teacher (unless buffer has demos), episodes 1-3 BC
        # Skip asking teacher if demo buffer already has sufficient demos FOR THIS TASK (continual learning)
        task_demo_count = demo_buffer.count_by_task(task["name"])
        has_sufficient_demos = task_demo_count >= 40
        if forced_task_name is None and (args.start_level is None or int(args.start_level) == 0):
            if ep < 2 and not has_sufficient_demos:
                decision = {"strategy": "Ask-Teacher", "level": decision.get("level", 0)}
            elif ep < 4:
                decision = {"strategy": "BC", "level": decision.get("level", 0)}
        else:
            if ep == 0 and not has_sufficient_demos:
                decision = {"strategy": "Ask-Teacher", "level": decision.get("level", 0)}
            elif 1 <= ep < 4:
                decision = {"strategy": "BC", "level": decision.get("level", 0)}
        spec = task_bank.get(task["name"]) if task_bank else None
        config_changed = False  # Track if environment configuration changed this episode
        if spec is not None:
            if task["name"] == "tier1_keydoor":
                # Sub-curriculum configuration for KeyDoor
                cfg = curriculum.get_level_config(1)
                size = spec.get("params", {}).get("size", 5)
                desired_size = size
                if keydoor_range is not None:
                    lo, hi = keydoor_range
                    if args.large_size_focus:
                        desired_size = hi
                    else:
                        span = max(1, hi - lo + 1)
                        desired_size = lo + (ep % span)
                # Sample positions: once per task (default) or based on randomization schedule
                # Randomize every k episodes (not every episode) to give agent time to learn each config
                k = max(1, int(args.resample_interval))
                should_randomize = (randomize_after_episode is not None and 
                                   ep >= randomize_after_episode and 
                                   ((ep - randomize_after_episode) % k) == 0)
                prev_cfg = cached_env_config.get(task["name"]) if cached_env_config else None
                size_changed = (prev_cfg is not None and int(prev_cfg.get("size", desired_size)) != int(desired_size))
                should_resample = (task["name"] not in cached_env_config) or should_randomize or size_changed
                config_changed = should_randomize or size_changed  # Track if config changed this episode
                if should_resample:
                    # Curriculum: hand-crafted configurations with increasing diversity
                    # Define curriculum configurations (key_pos, door_pos, start)
                    curriculum_configs = [
                        # Config 0: Simple - key and door in opposite corners
                        ((1, 1), (3, 3), (0, 0)),
                        # Config 1: Medium - key left, door right
                        ((1, 3), (3, 1), (2, 2)),
                        # Config 2: Medium - key top, door bottom
                        ((3, 1), (1, 3), (0, 0)),
                        # Config 3: Hard - key and door adjacent
                        ((2, 1), (2, 2), (4, 4)),
                        # Config 4: Hard - key far, door center
                        ((0, 4), (2, 2), (4, 0)),
                    ]
                    
                    # Config index: 0 for initial, then 1,2,3,4 for curriculum
                    if randomize_after_episode is None or ep < randomize_after_episode:
                        config_idx = 0  # Initial config
                    else:
                        config_idx = min(((ep - randomize_after_episode) // 5) + 1, len(curriculum_configs) - 1)
                    
                    key_pos, door_pos, start = curriculum_configs[config_idx]
                    force_corridor = False
                    if args.include_corridor_config and int(desired_size) == 5:
                        # Strong forcing in the first N episodes
                        if ep < int(args.force_corridor_episodes):
                            key_pos, door_pos, start = (2, 0), (2, 4), (0, 0)
                            force_corridor = True
                        else:
                            base = (randomize_after_episode or 0)
                            if ((ep - base) % 2) == 0:
                                key_pos, door_pos, start = (2, 0), (2, 4), (0, 0)
                                force_corridor = True
                    size = int(desired_size)
                    if config_idx == 0:
                        print(f"  Curriculum config 0 (initial): key={key_pos}, door={door_pos}, start={start}")
                    else:
                        print(f"  Curriculum config {config_idx}/{len(curriculum_configs)-1}: key={key_pos}, door={door_pos}, start={start}")
                    # Walls excluding critical cells
                    exclude = {start, key_pos, door_pos, (size - 1, size - 1)}
                    # Use forced corridor case without walls to focus behavior
                    if force_corridor:
                        wall_density = 0.0
                        walls = set()
                    else:
                        # Use forced wall density if provided; else sample from range; else curriculum value
                        forced = args.force_keydoor_wall_density
                        if forced is not None:
                            wall_density = float(forced)
                        elif keydoor_wall_range is not None:
                            wall_density = random.uniform(keydoor_wall_range[0], keydoor_wall_range[1])
                        else:
                            wall_density = float(cfg.get("wall_density", 0.0))
                        # Ensure solvable if requested by validating teacher can produce a demo
                        attempts = 0
                        while True:
                            walls = KeyDoor.generate_walls(size=size, exclude=exclude, density=wall_density)
                            if not args.ensure_solvable:
                                break
                            try:
                                t_env = KeyDoor(size=size, max_steps=50, key_pos=key_pos, door_pos=door_pos, start=start, walls=walls)
                                s0 = t_env.reset()
                                # quick teacher roll
                                ok = False
                                for _ in range(200):
                                    a_t = teacher.act_for_obs(t_env, s0["obs"])  # type: ignore[arg-type]
                                    ns_t = t_env.step(a_t)
                                    if ns_t.get("done") and ns_t.get("reward", 0.0) > 0:
                                        ok = True
                                        break
                                    s0 = ns_t
                                if ok or attempts >= 10:
                                    break
                            except Exception:
                                break
                            attempts += 1
                    cached_env_config[task["name"]] = {
                        "size": size,
                        "max_steps": 50,  # Reduced from 80 to fail faster during evaluation
                        "key_pos": key_pos,
                        "door_pos": door_pos,
                        "start": start,
                        "walls": walls,
                        "wall_density": wall_density,
                    }
                # Use cached configuration
                config = cached_env_config[task["name"]]
                # Convert walls from list to set if loaded from JSON
                walls = config["walls"]
                if isinstance(walls, list):
                    walls = set(tuple(w) if isinstance(w, list) else w for w in walls)
                env = KeyDoor(size=config["size"], max_steps=config["max_steps"],
                               key_pos=tuple(config["key_pos"]), door_pos=tuple(config["door_pos"]),
                               start=tuple(config["start"]), walls=walls)
                env_ctor = (lambda cfg=config, w=walls:
                            KeyDoor(size=cfg["size"], max_steps=cfg["max_steps"],
                                    key_pos=tuple(cfg["key_pos"]), door_pos=tuple(cfg["door_pos"]),
                                    start=tuple(cfg["start"]), walls=w))
            elif task["name"] == "tier0_gridworld" and grid_range is not None:
                # Vary GridWorld size across episodes to encourage scale generalization
                lo, hi = grid_range
                if args.large_size_focus:
                    size = hi
                else:
                    span = max(1, hi - lo + 1)
                    size = lo + (ep % span)
                max_steps = int(size * size * 2)
                gw_start = (0, 0)
                if args.randomize_grid_start_goal:
                    gw_start = (random.randint(0, size-1), random.randint(0, size-1))
                env = GridWorld(size=size, max_steps=max_steps, start=gw_start)
                env_ctor = (lambda s=size, st=gw_start: GridWorld(size=s, max_steps=s * s * 2, start=st))
                print(f"  GridWorld size={size} max_steps={max_steps} start={gw_start}")
            else:
                env = make_env_from_spec(spec)
                env_ctor = (lambda s=spec: make_env_from_spec(s))

        # Describe current scene with Visual LLM (stub)
        r0 = env.reset()
        obs0 = r0["obs"]
        if vllm is not None and getattr(vllm, "enabled", False):
            _ = vllm.describe({"obs": obs0, "last_state_summary": {"obs": obs0}, "agent_action": None, "frame_t": r0.get("frame")})

        # Track training phase and encoder freeze flag
        telemetry["phase"] = decision["strategy"]
        telemetry["encoder_frozen"] = (decision["strategy"] != "SSL-only")

        # Override strategy if configuration changed (randomization kicked in)
        # Agent needs new demos for the new configuration
        if config_changed and decision["strategy"] not in ["Ask-Teacher", "BC"]:
            decision["strategy"] = "Ask-Teacher"
            print("  Config changed -> switching to Ask-Teacher for new configuration")

        # If competence is high, avoid asking for demos; prefer RL
        # BUT: Don't override if config just changed (agent needs demos for new config)
        if telemetry.get("competence", 0.0) > 0.95 and decision.get("strategy") == "Ask-Teacher" and not config_changed:
            decision["strategy"] = "RL+Curiosity"
        # If previous episode asked for demos and competence still low, force BC to consume demos
        if (prev_strategy == "Ask-Teacher") and telemetry.get("competence", 0.0) <= 0.9:
            decision["strategy"] = "BC"
        # RL fallback: if replay is empty after several episodes and competence is low, force RL+Curiosity
        if len(replay.traj) == 0 and ep >= 5 and telemetry.get("competence", 0.0) <= 0.2:
            decision["strategy"] = "RL+Curiosity"
        # Post-solve RL bias: when competence crosses threshold once, force N RL episodes
        if (not postsolve_started) and telemetry.get("competence", 0.0) > 0.95 and args.postsolve_rl > 0:
            postsolve_started = True
            postsolve_remaining = int(args.postsolve_rl)
        if postsolve_started and postsolve_remaining > 0:
            decision["strategy"] = "RL+Curiosity"
            postsolve_remaining -= 1

        if decision["strategy"] == "BC":
            # Multiple epochs of BC training for better learning
            # Sample task-specific demos for continual learning
            bc_loss = 0.0
            bc_steps = max(1, int(args.bc_steps))
            for _ in range(bc_steps):
                batch = demo_buffer.sample(k=64, task_name=task["name"])
                if batch:  # Only update if we have data
                    bc_loss += policy.bc_update(batch)
                    imitation.bc_update(batch)
            if bc_steps > 0:
                bc_loss /= bc_steps

        elif decision["strategy"] == "RL+Curiosity":
            # Record this episode rollout
            rec = EpisodeRecorder(telemetry_logger.path(), ep, tag=f"{task['name']}_RL")
            traj, m = collect(policy, env, vllm=vllm if (vllm is not None and getattr(vllm, "enabled", False)) else None, intrinsic_bonus=True, intr=intr,
                              dagger=True, teacher=teacher, gate=gate, demo_buffer=demo_buffer,
                              seen_scenes=seen_scenes, encode_fn=ssl.encode, world_model=world_model,
                              recorder=rec, task_name=task.get("name"))
            telemetry["delta_event_rate"] = m.get("delta_event_rate", 0.0)
            telemetry["semantic_novelty"] = m.get("semantic_novelty", 0.0)
            telemetry["interpretability"] = m.get("interpretability", 0.0)
            telemetry["consistency"] = m.get("consistency", 0.0)
            telemetry["cat_consistency"] = m.get("cat_consistency", 0.0)
            replay.add(traj)
            # Update world model on latest transitions for better curiosity
            world_model.update(traj, encode_fn=ssl.encode)
            # Policy gradient update from this rollout
            policy.reinforce_update(traj)
            rec.finalize()

        elif decision["strategy"] == "SSL-only":
            # Use both plain obs and vLLM-labeled obs for hybrid SSL
            ssl.update(replay.sample_obs(k=128))
            ssl.update_with_labels(replay.sample_labeled_obs(k=64))
            # Optionally also train dynamics on recent replay
            world_model.update(replay.sample_transitions(k=64), encode_fn=ssl.encode)

        elif decision["strategy"] == "Ask-Teacher":
            # Use more demos during warm-start
            warm = (ep < 2) or (forced_task_name is not None and ep == 0)
            demos_k = 20 if warm else 10
            demos = teacher.demos(env_ctor, k=demos_k)
            # If teacher failed to generate any demos, configuration is unsolvable - skip this episode
            if len(demos) == 0:
                print(f"  Teacher failed to solve configuration - skipping episode {ep}")
                continue
            demo_buffer.add(demos, task_name=task["name"])
            costs_demo_minutes = 0.05 * len(demos)
            # Record one teacher episode for visualization
            try:
                rec = EpisodeRecorder(telemetry_logger.path(), ep, tag=f"{task['name']}_TEACHER")
                # Rollout one episode with teacher policy for recording only
                env_vis = env_ctor()
                s_vis = env_vis.reset()
                rec.add_frame(s_vis.get("frame"), caption="t=0 init")
                done_vis = s_vis["done"]
                steps_vis = 0
                while not done_vis and steps_vis < 200:
                    a_vis = teacher.act_for_obs(env_vis, s_vis["obs"])  # type: ignore[arg-type]
                    ns_vis = env_vis.step(a_vis)
                    rec.add_frame(ns_vis.get("frame"), caption=f"a={a_vis} r={ns_vis.get('reward',0):.2f}")
                    s_vis = ns_vis
                    done_vis = ns_vis["done"]
                    steps_vis += 1
                rec.finalize()
            except Exception:
                pass

        elif decision["strategy"] == "Curriculum Advance":
            curriculum.advance(task.get("name"))

        elif decision["strategy"] == "Curriculum Regress":
            curriculum.regress(task.get("name"))

        results = evaluator.run(policy, env_ctor, n_episodes=2)
        costs = {"gpu_hours": 0.0, "demo_minutes": locals().get("costs_demo_minutes", 0.0)}
        safety = {"violations": int(m.get("violations", 0)) if 'm' in locals() else 0}

        telemetry["steps"] = telemetry.get("steps", 0) + 1
        telemetry["competence"] = results.get("success_rate", 0.0)
        telemetry["demo_buffer_size"] = len(demo_buffer.data)
        telemetry["replay_size"] = len(replay.traj)
        recent_success.append(telemetry["competence"])
        if len(recent_success) > 5:
            recent_success.pop(0)
        if len(recent_success) >= 2:
            telemetry["competence_slope"] = (recent_success[-1] - recent_success[0]) / (len(recent_success) - 1)

        # Update curriculum with observed competence
        try:
            from metarl.curriculum.scheduler import Curriculum as _C
            curriculum.update(telemetry["competence"])
        except Exception:
            pass

        # Reward proxy: success_rate minus costs and inconsistency penalty
        cons = telemetry.get("consistency", 1.0)
        reward = (
            results.get("success_rate", 0.0)
            - 0.1 * costs["demo_minutes"]
            - 0.01 * costs["gpu_hours"]
            - 0.05 * safety["violations"]
            - 0.1 * (1.0 - float(cons))
        )
        orchestrator.learn(ctx, reward, costs, safety)

        report = reporter.generate(results, costs, safety, telemetry)
        print(f"[ep {ep}] decision={decision} report={report}")

        registry.checkpoint_if_improved(results, policy=policy)
        orchestrator.save_to_disk()

        telemetry_logger.log({
            "episode": ep,
            "decision": decision,
            "results": results,
            "costs": costs,
            "safety": safety,
            "telemetry": dict(telemetry),
        })

        prev_strategy = decision.get("strategy")
    
    # Save policy, demo buffer, and env configs for continual learning across runs
    with open(policy_path, 'w') as f:
        json.dump(policy.state_dict(), f)
    demo_buffer.save(demo_buffer_path)
    # Convert sets to lists for JSON serialization
    env_config_serializable = {}
    for task_name, config in cached_env_config.items():
        config_copy = dict(config)
        if 'walls' in config_copy and isinstance(config_copy['walls'], set):
            config_copy['walls'] = list(config_copy['walls'])
        env_config_serializable[task_name] = config_copy
    with open(env_config_path, 'w') as f:
        json.dump(env_config_serializable, f)
    print(f"Saved policy, {len(demo_buffer.data)} demos, and {len(cached_env_config)} env configs for continual learning")


if __name__ == "__main__":
    main()
