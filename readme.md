1) System Overview

Core idea: Maintain a portfolio of learners (imitation, RL, self-supervised representation learner, planner/world-model) and a meta-orchestrator that, at each step, selects what to learn next (task difficulty, data source) and how to learn (which learner, which objective, which exploration bonus).

Key modules

Task & Goal API – Unified schema for tasks (input space, constraints, reward, success criteria, complexity tag).

Curriculum Scheduler – Progresses from easy → hard; adapts difficulty by competence progress.

Teacher–Student (Imitation) Module – Behavioral cloning + DAgger-style aggregation; supports human or model teachers.

RL Module – On-policy (PPO) or off-policy (SAC/TD3) with intrinsic motivation (curiosity/novelty/empowerment).

Self-Supervised Learner (SSL) – Learns representations & world models (contrastive, next-state prediction, masked modeling); generates synthetic labels.

World Model / Planner (optional but powerful) – Predictive model used for imagination rollouts, value estimation, and data selection.

Meta-Orchestrator – Non-stationary contextual bandit (or Bayesian controller) selecting: {strategy, task level, data source} given telemetry.

Evaluation & Feedback Loop – Unified metrics, test harness, error taxonomy, ablations, checkpointing, rollback.

Safety & Guardrails – Action filters, uncertainty gates, HEaL (“Human-Escalate-at-Limit”) triggers, reward-tampering checks.

2) Data & Telemetry Contracts

TaskSpec: {obs_space, act_space, reward_fn, constraints, success_threshold, complexity_level, domain_tag}

EpisodeLog: {policy_id, strategy, env_id, returns, success, length, safety_flags, uncertainty, intrinsic_reward, compute_cost}

ProgressSignal (per task): competence (success rate), learning-speed (Δsuccess/Δsteps), stability (variance), sample efficiency (success/steps)

Exploration Signal: state visitation novelty, prediction error, disagreement among ensemble heads.

Cost Signal: wall-clock, GPU hours, demonstration minutes used.

3) Curriculum Learning

Mechanism

Start with level 0 tasks (short horizon, dense reward, limited action set).

Progress when competence over a rolling window exceeds threshold and stability is acceptable.

If competence plateaus, regress 1–2 levels or add scaffolds (hints, action masking, demonstrations).

Policies

Competence-based advancement: use ALP-GMM style progress or simple UCB on “learning progress.”

Automatic scaffolding: reduce stochasticity, add shaped rewards, or shrink action set temporarily.

4) Teacher–Student / Imitation Learning

Techniques

BC for warm-start: supervised cloning on trajectories.

DAgger: iterative data aggregation where teacher corrects student rollouts.

Confidence-aware querying: only ask the teacher when epistemic uncertainty > τ (cost-aware active learning).

When to use

Cold start on new skills, sparse rewards, or safety-critical subtasks.

5) Iterative Refinement Loop

Loop

Test on held-out seeds / tasks.

Analyze: failure modes (misperception vs. planning vs. exploration), safety events, data gaps.

Update: pick strategy + hyperparams; retrain/finetune; adjust curriculum.

Repeat with automatic checkpointing and regression tests.

Artifacts

Runbook per iteration (inputs, decisions, outcomes).

Dashboards: competence curves, exploration coverage, intrinsic vs. extrinsic reward mix, compute budget.

6) Self-Supervised Learning (SSL)

Objectives

Representation learning: contrastive (SimCLR/MoCo), masked modeling, VICReg-style.

World modeling: next-state/action-conditioned prediction; latent dynamics (Dreamer-style).

Self-training: use confident model outputs as pseudo-labels under goal constraints.

Uses

Improve sample efficiency for RL and BC.

Provide uncertainty via ensemble disagreement or predictive variance.

Support intrinsic rewards from prediction error / novelty.

7) Intrinsic Motivation & Exploration

Signals (choose 1–2 to start)

Curiosity (IPE): intrinsic = prediction error of learned dynamics.

Novelty/State-visitation: count-based or density-model bonuses.

Disagreement: variance across ensemble models as exploration bonus.

Empowerment (advanced): mutual information between actions and future states.

Stability tips

Normalize intrinsic reward; anneal weighting as extrinsic competence improves.

Clip large intrinsic spikes to avoid derailment.

8) Meta-Learning Orchestration

Problem framing: At step t, pick (strategy, task_level, data_source) to maximize mid-horizon improvement under budget and safety constraints.

Controller inputs (context)

Task descriptors (horizon, reward density, partial observability).

Online telemetry: competence, learning-speed, uncertainty, intrinsic/extrinsic ratio, safety incidents.

Budget: teacher minutes, compute.

History: which strategies worked on similar tasks.

Controller algorithms (start simple → evolve)

Contextual Bandit (LinUCB or Thompson Sampling) over discrete actions:

Actions: {Imitation, RL+Curiosity, RL vanilla, SSL pretrain, Curriculum advance/regress, Ask-for-Demo}

Reward: Δcompetence over next N evaluations − λ·cost − μ·safety_penalty.

Bayesian Optimization for continuous knobs (intrinsic weight, learning rate, entropy bonus).

Meta-gradient (advanced): learn to set algorithmic hyperparams via gradients from validation performance.

Safeguards

Hard constraints: no action that violates safety limits.

Early stopping if validation degrades beyond α for β iterations.

9) Prototyping Plan (Matches Your Steps)
A. Define Simple → Complex Tasks

Tier 0: Gridworld navigation with dense reward; discrete actions.

Tier 1: Sparse key-door navigation; partial observability.

Tier 2: Continuous control (CartPole → HalfCheetah); shaped then sparse rewards.

Tier 3: Long-horizon composite tasks (multi-room puzzles or multi-tool manipulation).

Deliverables: TaskSpec JSONs; success thresholds; max episode lengths.

B. Implement Imitation Module

BC training loop on Tier 0–1 demos (scripted teacher to start; human later).

DAgger: run student, query teacher when entropy/uncertainty high; aggregate dataset.

Deliverables: imitation_trainer.py, uncertainty_gate.py, dagger_buffer/.

C. Create Iterative Feedback Loop

Evaluation harness with fixed seeds; metrics logger.

Automated report per iteration: competence table, safety flags, learning curves.

One-click rollback to best checkpoint.

Deliverables: evaluator.py, report_gen.py, model_registry/.

D. Add Self-Supervision

Contrastive encoder trained on replay buffer (obs only).

Dynamics head for next-state prediction; produce curiosity bonus.

Periodic representation refresh; freeze encoder for BC/RL heads.

Deliverables: ssl_encoder.py, world_model.py, intrinsic_reward.py.

E. Integrate Orchestrator

Start with LinUCB contextual bandit.

Action set: {BC, RL+Curiosity, SSL-only epoch, Curriculum Advance, Curriculum Regress, Ask-Teacher}.

Reward proxy: (Δsuccess@task − 0.1·minutes_of_demo − 0.01·GPUhrs − safety_penalty) measured over the next evaluation window.

Deliverables: orchestrator.py, context_builder.py, policy_portfolio.yaml.

10) Reference Training Loop (pseudocode)

while not budget.exhausted():
    ctx = build_context(telemetry, task_bank, budget)
    decision = orchestrator.pick(ctx)  # e.g., ("RL+Curiosity", level=1)
    task = curriculum.sample(level=decision.level)

    if decision.strategy == "BC":
        batch = demo_buffer.sample(task)
        policy.bc_update(batch)

    elif decision.strategy == "RL+Curiosity":
        traj = collect(policy, task, intrinsic_bonus=True)
        replay.add(traj)
        policy.rl_update(replay, encoder)

    elif decision.strategy == "SSL-only":
        ssl.update(replay.obs_only())

    elif decision.strategy == "Ask-Teacher":
        demos = teacher.provide(task, k=K(ctx))
        demo_buffer.add(demos)

    elif decision.strategy == "Curriculum Advance":
        curriculum.advance(task.domain)

    elif decision.strategy == "Curriculum Regress":
        curriculum.regress(task.domain)

    results = evaluator.run(policy, validation_suite)
    telemetry.update(results, costs, safety)
    orchestrator.learn(ctx, results.delta_competence(), costs, safety)
    registry.checkpoint_if_improved(results)

11) Metrics & Success Criteria

Primary: success rate by task tier; time-to-threshold; sample efficiency.

Learning dynamics: competence progress (slope), stability (variance), regret vs. oracle chooser.

Exploration: state coverage; intrinsic/extrinsic reward ratio; novelty over time.

Imitation: policy cloning loss; teacher queries per episode.

Safety: violation count; uncertainty-gated interventions.

Compute/Cost: GPU hours, demo minutes.

12) Practical Choices

Stack: PyTorch + Gymnasium + RLlib/cleanRL; Hydra for configs; Weights & Biases for telemetry.

Defaults: PPO (discrete/continuous), SAC (continuous), SimCLR-style encoder, 3-head ensemble for uncertainty.

Replay: Prioritize high-error, rare-state, and teacher-corrected transitions.

Hyperparam knobs exposed to orchestrator: intrinsic weight β, entropy coef, LR, demo budget, curriculum thresholds.

13) Safety & Governance

Action filters; rule-based constraints in the env.

Uncertainty thresholds to pause/ask-human.

Canary tests before curriculum advances.

Reward-tampering monitors (e.g., detecting degenerate loops).

Reproducibility: seed logs, deterministic eval path.

14) Milestones (6–8 weeks, can compress/extend)

Week 1–2: Tier 0–1 tasks, BC + PPO baseline, eval harness, dashboards.

Week 3: SSL encoder + curiosity bonus; integrate into PPO.

Week 4: DAgger with uncertainty-gated teacher queries.

Week 5: Curriculum scheduler w/ competence gating.

Week 6: Contextual bandit orchestrator + ablations (with/without SSL/curiosity/teacher).

Week 7–8: Scale to Tier 2–3 tasks; safety hardening; documentation.

15) What to Test (Ablations)

With vs. without SSL pretraining.

Curiosity types: prediction error vs. disagreement.

Orchestrator vs. fixed strategy schedules.

BC warm-start vs. RL-from-scratch.

Curriculum advance policies (competence-based vs. static).

Teacher query policies (entropy vs. ensemble uncertainty).

16) Minimal Interfaces (sketch)
class Orchestrator:
    def pick(self, context) -> Decision: ...
    def learn(self, context, delta_competence, costs, safety): ...

class Curriculum:
    def sample(self, level): ...
    def advance(self, domain): ...
    def regress(self, domain): ...

class IntrinsicBonus:
    def compute(self, obs, next_obs, action) -> float: ...

class Teacher:
    def provide(self, task, k) -> List[Trajectory]: ...


17) First Experiments to Run

Cold-start: BC 5k steps on Tier 0; switch to PPO+curiosity; measure time-to-90% success.

Plateau recovery: Intentionally stall learning; verify orchestrator regresses curriculum or requests demos.

Cost-aware tradeoff: Give a tight demo budget; ensure orchestrator learns to ration queries.

Safety gate: Inject risky states; verify escalation/filters trigger and learning continues safely.

Core Principles (added/updated)

Plasticity-first: The architecture is not predefined. New neurons, connections, and even submodules (“experts”) are created on demand via neurogenesis policies. Topology evolves online based on experience.

Healthy sparsity: Continuous structured pruning removes inactive or redundant units/paths to prevent “dead zones”; alive regularization ensures each kept unit carries load.

No fallbacks: The system does not switch to template heuristics or canned baselines when performance dips. All recovery actions (grow/prune/rewire/retune) are chosen by the Orchestrator using the same learning signals, not by ad-hoc backups.

Unified control: The Meta-Orchestrator now controls both learning strategies (imitation/RL/SSL) and structural actions (grow/prune/rewire/freeze/sparsify).

GPU-native: All modules run on CUDA tensors; growth/pruning preserve device residency; allocations are batched to minimize fragmentation.

Updated Module Graph

Task & Goal API (unchanged)

Curriculum Scheduler (unchanged semantics; exposes difficulty as a context to structural policies)

Teacher–Student (unchanged APIs; now also provides structural hints from demonstration complexity)

RL + Intrinsic Motivation (unchanged APIs; supplies saliency & novelty maps to plasticity)

Self-Supervised Learner (SSL) (unchanged APIs; its embedding gradients feed importance scores for pruning/rewiring)

World Model (optional) (if used, also subject to growth/pruning)

Plasticity Manager (NEW)

Neurogenesis: add neurons/channels/experts when capacity is the bottleneck

Rewiring: reinitialize or re-route sparse connections guided by importance/disagreement

Consolidation: protect important weights (EWC/orthogonal gradients)

Pruning Manager (NEW)

Structured (channels/heads/experts) and unstructured (weights) pruning

Alive Regularization + Dead Zone Detector

Meta-Orchestrator (UPGRADED)

Action space now includes: {Learn(Imitation/RL/SSL), Grow, Prune, Rewire, Freeze, Curriculum Advance/Regress}

Objective: maximize mid-horizon competence gain − cost, under no-fallback constraint

Eval/Feedback Loop (unchanged, now also audits structure metrics)

Plasticity & Pruning Policies
Triggers (event-driven, GPU-friendly)

Capacity trigger: rolling plateaus + high gradient norms/local curvature ⇒ Grow

Redundancy trigger: low movement + low importance + low activation ⇒ Prune

Routing trigger: high ensemble disagreement ⇒ Rewire or spawn an expert

Stability trigger: catastrophic interference spikes ⇒ Consolidate or Freeze subset

Growth (Neurogenesis)

Granularity:

MLP/CNN: add channels/neurons per layer block

Attention: add heads or widen FFN; optionally spawn new expert in MoE block

Initialization:

Distillation init: new units fit current teacher/student outputs on recent buffer

Orthogonal init: ensure diversity (orthogonal to existing subspace)

Routing:

Gating network (tiny MLP) decides token/state → expert; regularized for load balance

Pruning

Scores (combined): magnitude (|w|), movement (|Δw|), Fisher/EWC importance, activation duty cycle, SSL gradient attribution

Policies:

Structured-first pruning (channels/heads/experts) to keep kernels tensor-core friendly

Unstructured only as cleanup; enforce target global sparsity S with masks

Dead Zone Detector:

Tracks duty cycle (fraction of steps a unit is ≥ small ε activation). Units below τ over K windows → prune or rewire.

Alive Regularization:

Encourage uniform effective usage: penalty on variance of per-unit duty cycle within a layer.

Consolidation & Anti-Interference

EWC / MAS / OGD to protect critical weights

Stochastic weight averaging checkpoints for smoother updates post-growth/prune

Orchestrator: No-Fallback, Structure-Aware

Context (features)
[competence, Δcompetence, variance, uncertainty, novelty, intrinsic/extrinsic ratio, demo_cost, gpu_hours, dead_zone_rate, load_balance, grad_norm, fisher_importance_stats, plateau_length, curriculum_level]

Action set
{Learn(Imitation), Learn(RL+Curiosity), Learn(SSL), Grow(k, target_layer|block), Prune(p%, structured=...), Rewire(k%), Freeze(layer_set), Curriculum(±1)}

Policy

Start with contextual bandit (Thompson); extend to meta-RL later

Reward: Δcompetence@N − λ1·gpu_hours − λ2·demo_minutes − λ3·instability − λ4·param_count_growth

Constraint: No fallback. All experience must be used to improve competence.