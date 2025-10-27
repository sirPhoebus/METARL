from __future__ import annotations
from typing import Optional, List, Dict, Any, Callable, Tuple
from collections import deque
import time

import torch

from orchestrator import Orchestrator
from planning.planner import SimplePlanner
from planning.short_horizon import ShortHorizonPlanner, RolloutConfig
from planning.htn import HTNPlanner, Goal
from planning.skills import (
    NavigateToGoalModelBased,
    NavigateToGoal,
    InteractAtGoal,
    NavigateToKey,
    PickKey,
    NavigateToDoor,
    OpenDoor,
)
from game.adapter import GameAdapter, GridworldAdapter, GridworldAdapterConfig
from game.deepmind_lab_adapter import DeepMindLabAdapter, DMLabConfig
from memory.episodic import EpisodicBuffer, Transition
from memory.retrieval import EpisodicRetriever
from models.world_model import WorldModel, WorldModelConfig
from safety.guardrails import ActionGuard
from telemetry.logger import JSONLLogger
from memory.belief_map import BeliefMap
from planning.map_planner import MapPlanner


class Agent:
    def __init__(self, adapter: GameAdapter, orchestrator: Orchestrator, planner: Optional[SimplePlanner] = None, shared_knowledge: Optional['SharedKnowledge'] = None):
        self.adapter = adapter
        self.orchestrator = orchestrator
        self.planner = planner or SimplePlanner()
        self.htn: Optional[HTNPlanner] = None
        self.buffer = EpisodicBuffer()
        self.retriever = EpisodicRetriever(obs_dim=self.adapter.stimulus_dim)
        self.guard = ActionGuard()
        self.logger = JSONLLogger('runs.jsonl')
        # World model + short-horizon planner (optional)
        self.world: Optional[WorldModel] = None
        self.sh_planner: Optional[ShortHorizonPlanner] = None
        # Belief map + map planner (optional, when fog-of-war enabled)
        self.belief: Optional[BeliefMap] = None
        self.map_planner: Optional[MapPlanner] = None
        # Shared world knowledge (multi-agent)
        self.shared_knowledge = shared_knowledge

    def run_episode(
        self,
        max_steps: Optional[int] = 100,
        render: bool = False,
        greedy_policy: bool = True,
        temperature: float = 1.0,
        render_fps: float = 5.0,
        use_policy: bool = False,
        step_callback: Optional[Callable[[Dict[str, Any]], bool]] = None,
        explain_comm: bool = False,
    ) -> Dict[str, Any]:
        obs = self.adapter.reset()
        self.orchestrator.eval()
        self.orchestrator.set_batch_size(1)

        total_reward = 0.0
        path: list[str] = []
        term_info = {}
        stuck_counter = 0
        stuck_threshold = max(6, int(getattr(self.adapter.env.cfg, 'push_retry_limit', 8)))
        escape_override: Optional[int] = None
        recent_moves: deque[Tuple[Tuple[int, int], int]] = deque(maxlen=64)

        def detect_loop(history: deque[Tuple[Tuple[int, int], int]], max_pattern: int = 6) -> int:
            size = len(history)
            if size < 4:
                return 0
            max_len = min(max_pattern, size // 2)
            seq = list(history)
            for length in range(2, max_len + 1):
                if seq[-2 * length:-length] == seq[-length:]:
                    return length
            return 0
        t = 0
        while True:
            env = getattr(self.adapter, 'env', None)
            ax0, ay0 = getattr(env, 'agent', (0, 0)) if env is not None else (0, 0)
            stim = self.adapter.to_stimulus(obs).unsqueeze(0)  # [1, D]
            # Update retriever
            self.retriever.observe(stim.squeeze(0))
            # Merge shared knowledge into local belief before planning
            if self.shared_knowledge is not None and self.belief is not None:
                try:
                    self.shared_knowledge.merge_into(self.belief)
                except Exception:
                    pass
            # Optional real-time render of the environment state
            if render and hasattr(self.adapter, 'render_ascii'):
                print(self.adapter.render_ascii())
            # Prefer map-based planner under fog-of-war, else learned policy, else HTN/SH, else simple planner
            skill_label = None
            comm_symbols: List[str] = []
            comm_seq: List[str] = []
            plan_vec_list: List[float] = []
            reason_vec_list: List[float] = []
            token_probs: List[tuple] = []
            if explain_comm:
                try:
                    orch = self.orchestrator.step(stim)
                    if hasattr(self.orchestrator, 'emergence_metrics'):
                        metrics = self.orchestrator.emergence_metrics(reset=False)
                        if metrics:
                            token_probs.append(('emergence', float(metrics.get('practical_synergy', 0.0))))
                    # Expect lists per batch element
                    so = orch.get('symbols_out', [])
                    sq = orch.get('seq_out', [])
                    p_vec = orch.get('plan_vector', None)
                    r_vec = orch.get('reason_vector', None)
                    if isinstance(so, list) and len(so) > 0:
                        comm_symbols = [str(x) for x in so[0]]
                    if isinstance(sq, list) and len(sq) > 0:
                        comm_seq = [str(x) for x in sq[0]]
                    if hasattr(p_vec, 'detach'):
                        plan_vec_list = p_vec.detach().cpu().squeeze(0).tolist()
                    if hasattr(r_vec, 'detach'):
                        reason_vec_list = r_vec.detach().cpu().squeeze(0).tolist()
                        # Top-k tokens with probabilities from reason vector
                        try:
                            probs = self.orchestrator.comm.vector_to_symbols(r_vec, top_k=5, return_probs=True)
                            if isinstance(probs, list) and len(probs) > 0:
                                token_probs = [(str(tok), float(p)) for tok, p in probs[0]]
                        except Exception:
                            pass
                except Exception:
                    pass
            # Update belief map from current observation for map planner
            if self.belief is not None:
                try:
                    flat_obs = self.adapter.observe().tolist()
                    self.belief.update_from_obs(flat_obs)
                    # Publish new discoveries to shared knowledge bus for other agents
                    if self.shared_knowledge is not None:
                        self.shared_knowledge.publish_from_belief(self.belief)
                except Exception:
                    pass
            selected_escape = False
            if escape_override is not None and self.map_planner is not None:
                a_idx = escape_override
                a_name = self.adapter.actions[a_idx]
                skill_label = "deadlock_escape"
                selected_escape = True
            elif self.map_planner is not None and self.belief is not None:
                # Update lock-order state from environment if available
                try:
                    lock_order = getattr(self.adapter.env.cfg, 'lock_order', None)
                    progress = getattr(self.adapter.env, 'order_progress', 0)
                    self.map_planner.update_lock_state(lock_order, progress)
                except Exception:
                    pass
                ax, ay = getattr(self.adapter.env, 'agent', (0, 0))
                a_idx = self.map_planner.next_action((ax, ay))
                a_name = self.adapter.actions[a_idx]
                skill_label = "map_planner"
            elif use_policy and getattr(self.orchestrator, 'policy', None) is not None:
                a_idx = int(self.orchestrator.act(stim, greedy=greedy_policy, temperature=temperature).item())
                a_name = self.adapter.actions[a_idx]
                skill_label = "policy"
            else:
                if self.htn is not None:
                    skill = self.htn.next_skill(self.adapter, obs)
                    a_idx, a_name = skill.step(self.adapter, obs)
                    skill_label = getattr(skill, 'name', 'htn')
                elif self.sh_planner is not None and self.world is not None:
                    a_idx, _ = self.sh_planner.plan(stim.squeeze(0), intrinsic_reward_fn=lambda o: self.retriever.novelty(o), success_heuristic=self._grid_success_heuristic)
                    a_name = self.adapter.actions[a_idx]
                    skill_label = "short_horizon"
                else:
                    a_idx, a_name = self.planner.step(self.adapter, obs)
                    if getattr(self.planner, 'active', None) is not None:
                        skill_label = getattr(self.planner.active, 'name', 'planner')
                    else:
                        skill_label = 'planner'
            # Turret safety veto: if chosen move would step into a beam next tick, adapt
            try:
                if env is not None and hasattr(env, 'beam_cells_offset'):
                    ax0, ay0 = getattr(env, 'agent', (0, 0))
                    env_width = getattr(env, 'width', getattr(env, 'n', 0))
                    env_height = getattr(env, 'height', getattr(env, 'n', 0))
                    beams_next = set(env.beam_cells_offset(1))
                    # If WAIT but current cell will be beamed, prefer to sidestep if possible
                    if a_idx == 4 and (ax0, ay0) in beams_next:
                        for alt in (0, 1, 2, 3):
                            dx, dy = [(0, -1), (0, 1), (-1, 0), (1, 0)][alt]
                            nx, ny = ax0 + dx, ay0 + dy
                            np = (nx, ny)
                            if 0 <= nx < env_width and 0 <= ny < env_height and np not in getattr(env, 'walls', set()) and np not in getattr(env, 'blocks', set()) and np not in beams_next:
                                a_idx = alt
                                a_name = self.adapter.actions[a_idx]
                                skill_label = (skill_label or '') + "+turret_sidestep"
                                break
                    # If moving into a cell that will be beamed, wait or sidestep
                    if a_idx in (0, 1, 2, 3):
                        dx, dy = [(0, -1), (0, 1), (-1, 0), (1, 0)][a_idx]
                        nx, ny = ax0 + dx, ay0 + dy
                        if (nx, ny) in beams_next:
                            # Prefer WAIT if safe; else try sidestep
                            if (ax0, ay0) not in beams_next:
                                a_idx = 4
                                a_name = self.adapter.actions[a_idx]
                                skill_label = (skill_label or '') + "+turret_wait"
                            else:
                                for alt in (2, 3, 0, 1):
                                    dx2, dy2 = [(0, -1), (0, 1), (-1, 0), (1, 0)][alt]
                                    sx, sy = ax0 + dx2, ay0 + dy2
                                    sp = (sx, sy)
                                    if 0 <= sx < env_width and 0 <= sy < env_height and sp not in getattr(env, 'walls', set()) and sp not in getattr(env, 'blocks', set()) and sp not in beams_next:
                                        a_idx = alt
                                        a_name = self.adapter.actions[a_idx]
                                        skill_label = (skill_label or '') + "+turret_sidestep"
                                        break
            except Exception:
                pass
            # Guardrails
            if not self.guard.allowed(a_idx):
                if selected_escape:
                    pass
                else:
                    # Fallback to planner if vetoed
                    a_idx, a_name = self.planner.step(self.adapter, obs)
                    selected_escape = False
            self.guard.record(a_idx)
            recent_moves.append(((ax0, ay0), a_idx))
            next_obs, rew, done, info = self.adapter.act(a_idx)
            ax1, ay1 = getattr(self.adapter.env, 'agent', (ax0, ay0)) if env is not None else (ax0, ay0)
            if selected_escape and (ax1, ay1) != (ax0, ay0):
                escape_override = None
            if (ax1, ay1) == (ax0, ay0) and a_idx in (0, 1, 2, 3):
                stuck_counter += 1
                dx, dy = [(0, -1), (0, 1), (-1, 0), (1, 0)][a_idx]
                block_pos = (ax0 + dx, ay0 + dy)
                belief = getattr(self, 'belief', None)
                if belief is not None:
                    if 0 <= block_pos[0] < belief.width and 0 <= block_pos[1] < belief.height:
                        belief.free.discard(block_pos)
                        belief.known.add(block_pos)
                    target_pos = (block_pos[0] + dx, block_pos[1] + dy)
                    if 0 <= target_pos[0] < belief.width and 0 <= target_pos[1] < belief.height:
                        belief.walls.add(target_pos)
                        belief.free.discard(target_pos)
                planner = getattr(self, 'map_planner', None)
                if planner is not None:
                    planner.register_deadlock((ax0, ay0), a_idx)
                    try:
                        planner.deadlock_cells.add((ax0, ay0))
                    except Exception:
                        pass
                opposite = {0: 1, 1: 0, 2: 3, 3: 2}.get(a_idx)
                if opposite is not None:
                    escape_override = opposite
                    stuck_counter = 0
            else:
                stuck_counter = 0
            if stuck_counter >= stuck_threshold and getattr(self, 'map_planner', None) is not None:
                try:
                    self.map_planner.last_obj = 'frontier'
                except Exception:
                    pass
            if self.map_planner is not None:
                loop_len = detect_loop(recent_moves)
                if loop_len:
                    seq = list(recent_moves)[-2 * loop_len:]
                    planner = self.map_planner
                    involved_positions = {pos for pos, _ in seq}
                    for pos, action in seq:
                        planner.deadlock_cells.add(pos)
                        planner.direction_deadlocks.setdefault(pos, set()).add(action)
                    planner.deadlock_cells.add((ax1, ay1))
                    try:
                        planner.last_obj = 'frontier'
                    except Exception:
                        pass
                    forbidden = planner.direction_deadlocks.get((ax1, ay1), set())
                    escape = planner.escape_step((ax1, ay1), forbidden)
                    if escape is not None:
                        escape_override = escape
                    else:
                        fallback = {0: 1, 1: 0, 2: 3, 3: 2}.get(a_idx)
                        if fallback is not None:
                            escape_override = fallback
                    recent_moves.clear()
                    stuck_counter = 0
            # Log transition
            if t == 0:
                self.buffer.start_episode()
            self.buffer.add(Transition(obs=obs, action=a_idx, reward=rew, next_obs=next_obs, done=done))
            obs = next_obs
            total_reward += rew
            path.append(a_name)
            if render:
                if skill_label:
                    print(f"t={t} skill={skill_label} action={a_name} reward={rew}")
                else:
                    print(f"t={t} action={a_name} reward={rew}")
                # Slow down to make the animation readable
                if render_fps > 0:
                    time.sleep(1.0 / render_fps)
            if step_callback is not None:
                # Key/door progress for HUD
                keys_collected = None
                keys_total = None
                try:
                    if hasattr(self.adapter.env, 'collected'):
                        keys_total = len(self.adapter.env.collected)
                        keys_collected = sum(1 for c in self.adapter.env.collected if c)
                except Exception:
                    pass
                # Share key pickup events immediately
                try:
                    if isinstance(info, dict) and 'picked_key_index' in info and info['picked_key_index'] is not None:
                        if self.shared_knowledge is not None:
                            self.shared_knowledge.publish_key_pickup(int(info['picked_key_index']))
                        if self.belief is not None:
                            idx = int(info['picked_key_index'])
                            if 0 <= idx < len(self.belief.collected):
                                self.belief.collected[idx] = True
                                if 0 <= idx < len(self.belief.keys):
                                    self.belief.keys[idx] = None
                except Exception:
                    pass
                cont = step_callback({
                    't': t,
                    'skill': skill_label or '',
                    'action': a_name,
                    'reward': rew,
                    'total_reward': total_reward,
                    'comm_symbols': comm_symbols,
                    'comm_seq': comm_seq,
                    'plan_vec': plan_vec_list,
                    'reason_vec': reason_vec_list,
                    'token_probs': token_probs,
                    'known_cells': list(self.belief.known) if self.belief is not None else None,
                    'picked_key_index': (info.get('picked_key_index') if isinstance(info, dict) else None),
                    'keys_collected': keys_collected,
                    'keys_total': keys_total,
                })
                if cont is False:
                    break
            if done:
                term_info = info or {}
                break
            t += 1
            if max_steps is not None and t >= max_steps:
                # Artificial cap from caller side (separate from env cap)
                break
        ep_stats = self.buffer.end_episode()
        # Derive human-readable termination reason
        reason = term_info.get('term_reason') if isinstance(term_info, dict) else None
        if reason is None and total_reward <= 0 and (max_steps is not None and len(path) >= max_steps):
            reason = 'max_steps'
        rec = {"reward": total_reward, "steps": len(path), "actions": path, "episode": ep_stats, "reason": reason}
        if isinstance(term_info, dict):
            rec.update({k: term_info.get(k) for k in ['keys_collected', 'keys_total', 'agent_pos', 'goal_pos'] if k in term_info})
        try:
            self.logger.log({"type": "episode", **rec})
        except Exception:
            pass
        # Print a concise termination summary in terminal
        if reason and reason != 'success':
            kc = rec.get('keys_collected')
            kt = rec.get('keys_total')
            extra = f" keys={kc}/{kt}" if kc is not None and kt is not None else ""
            print(f"Episode ended: reason={reason}{extra} steps={rec['steps']} reward={rec['reward']}")
        elif reason == 'success':
            kc = rec.get('keys_collected')
            kt = rec.get('keys_total')
            extra = f" keys={kc}/{kt}" if kc is not None and kt is not None else ""
            print(f"Episode success:{extra} steps={rec['steps']} reward={rec['reward']}")
        return rec


def make_gridworld_agent(
    size: int | tuple[int, int] = 4,
    attach_model_planners: bool = False,
    adapter: GridworldAdapter | None = None,
    shared_comm: Optional['CommunicationModule'] = None,
    shared_knowledge: Optional['SharedKnowledge'] = None,
) -> Agent:
    adapter = adapter or GridworldAdapter(GridworldAdapterConfig(size=size))
    vocab = ["UP", "DOWN", "LEFT", "RIGHT", "GO", "STOP"]
    orch = Orchestrator(
        input_dim=adapter.stimulus_dim,
        plan_hidden=32,
        reason_hidden=24,
        action_dim=len(adapter.actions),
        vocab=vocab,
        shared_comm=shared_comm,
    )
    # Simple skill chaining: navigate, then interact
    # If key-door puzzle is enabled in env, use multi-skill chain; else simple navigate->interact
    if getattr(adapter.env.cfg, 'use_key_door', False):
        planner = SimplePlanner(skills=[NavigateToKey(), PickKey(), NavigateToDoor(), OpenDoor()])
    else:
        planner = SimplePlanner(skills=[NavigateToGoal(), InteractAtGoal()])
    agent = Agent(adapter, orch, planner=planner, shared_knowledge=shared_knowledge)
    # Install belief map + map planner if fog-of-war enabled
    if getattr(adapter.env.cfg, 'vision_radius', None) is not None:
        K = int(getattr(adapter.env.cfg, 'num_keys', 0))
        agent.belief = BeliefMap(width=adapter.env.width, height=adapter.env.height, num_keys=K)
        agent.map_planner = MapPlanner(agent.belief)
    if attach_model_planners:
        # Attach a world model and short-horizon planner (optional)
        from models.world_model import WorldModelConfig
        wm = WorldModel(WorldModelConfig(obs_dim=adapter.stimulus_dim, action_dim=len(adapter.actions)))
        agent.world = wm
        agent.sh_planner = ShortHorizonPlanner(
            wm,
            action_dim=len(adapter.actions),
            cfg=RolloutConfig(horizon=4, num_seqs=64, intrinsic_scale=0.1, use_cem=True, cem_iters=3, cem_elite_frac=0.25),
        )
        # Install HTN with model-based navigate skill using SH planner
        mb_skill = NavigateToGoalModelBased(
            agent.sh_planner,
            intrinsic_fn=lambda o: agent.retriever.novelty(o),
            success_fn=agent._grid_success_heuristic,
        )
        agent.htn = HTNPlanner(model_based_skill=mb_skill, explore_steps=5, action_count=len(adapter.actions))
    return agent

def make_dmlab_agent(level: str = 'nav_maze_random_goal_01', width: int = 84, height: int = 84, frame_skip: int = 4) -> Agent:
    adapter = DeepMindLabAdapter(DMLabConfig(level=level, width=width, height=height, frame_skip=frame_skip))
    vocab = ["FORWARD", "BACK", "LEFT", "RIGHT", "TURN_LEFT", "TURN_RIGHT", "LOOK_UP", "LOOK_DOWN", "JUMP"]
    orch = Orchestrator(input_dim=adapter.stimulus_dim, plan_hidden=256, reason_hidden=128, action_dim=len(adapter.actions), vocab=vocab)
    return Agent(adapter, orch)

# Heuristic: success bonus from gridworld observation (agent/goal overlap)
def _grid_success_from_obs(obs: torch.Tensor) -> float:
    # obs is [2*N*N]: first half agent one-hot, second half goal one-hot
    L = obs.numel()
    half = L // 2
    a = obs[:half]
    g = obs[half:]
    return float(torch.dot(a, g).item())

# Attach as method to Agent for use in lambdas
def _agent_success_heuristic(self, obs: torch.Tensor) -> float:
    return _grid_success_from_obs(obs)

Agent._grid_success_heuristic = _agent_success_heuristic
