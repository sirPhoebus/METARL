** 1. Bio-inspired spiking neural framework with three major layers of abstraction:

Low-level neural dynamics

The LIFNeuron and AdaptiveLIFNeuron classes model membrane potential evolution, threshold adaptation, and homeostatic regulation.

These modules allow temporal computation with rich internal state evolution, similar to cortical microcircuits that stabilize firing rates.

Spike encoding and surrogate gradient learning

SpikeEncoder handles temporal input conversion (Poisson, rate, latency coding).

SurrogateGradient defines differentiable approximations for spike generation — enabling gradient-based learning in non-differentiable spiking systems.

Together, these components establish a foundation where neurons can learn, self-regulate, and communicate via event-based signals, setting the stage for higher-order reasoning.

** 2. “Three-Zone” Concept

Your proposed architecture — Planification, Reasoning (latent space), and Symbolic Communication — naturally maps onto both neural and cognitive frameworks:

Zone	Role	Possible Implementation
Zone: Planification Module >> Role:	Temporal decision and sequence modeling (e.g., goal setting, task decomposition) >> posible implementation:	Recurrent or reservoir-like SNNs that use adaptive LIF neurons to represent temporal dependencies. Could be trained with reinforcement or predictive coding.

Zone: Reasoning Module (Latent Space) >> Role:	Abstract representation and pattern inference >> Possible Implementation:	Use latent state representations learned through recurrent or sparse coding dynamics. Homeostatic balance helps preserve representational richness.

Zone: Symbolic Communication Module	Role: Interpreting / emitting symbolic messages (language, logic, structured rules) >> Possible Implementation: Interface layer translating spikes into symbolic vectors or logic predicates — possibly using a hybrid of rate-coded and event-based representations.

** 3. The Orchestrator’s Role

The orchestrator can act as a “meta-controller”:

Governs data flow and timescale synchronization between modules.

Assigns context and tasks — akin to a prefrontal control network.

Monitors performance and modulates neuromodulatory parameters (adaptation rates, target spike rates, scaling factors).

In implementation terms:

A controller module could operate as a slower, differentiable meta-network (even an LSTM or transformer) that configures the three zones dynamically.

It could adjust learning rules (e.g., local STDP rates or thresholds) based on task or context.

** 4. Plan for the Next Steps

(a) Define Interface Protocols

information exchange occurs between zones is Hybrid: Bidirectional Coding Bridge

Contextually:

Within each zone (intra-zone)
→ Keep communication spike-based.
Each module (e.g., adaptive LIF populations) exchanges spikes internally — maintaining the rich temporal dynamics and plasticity you’ve already built.

Between zones (inter-zone)
→ Use population-coded continuous vectors.
Each module exposes a readout interface that decodes spikes into a latent continuous representation (via firing rate, exponential moving average, or first-spike latency).
That vector can be passed through the orchestrator or reasoning module, where continuous-space computation (planning, symbolic reasoning) is performed.
Then the resulting output vector can be re-encoded back into spikes by a spike encoder (like your SpikeEncoder).

Orchestrator communicate via symbolic “commands”

(b) Temporal Hierarchy

Allow different timescales:

Fast dynamics: LIF neurons for local computation.

Slow dynamics: Orchestrator adapts parameters (like your update_homeostasis logic, but across modules).

(c) Memory and State

You may want a recurrent latent memory system (like a reservoir or working-memory trace) inside the reasoning zone, potentially using AdaptiveLIFState to persist across episodes.

(d) Symbolic Bridge

For the communication module:

Explore using spike-to-symbol decoders trained to map spike patterns to structured representations (tokens, logic triplets, etc.).

Conversely, a symbol-to-spike encoder could allow linguistic or structured inputs to drive neural activity patterns.

** 5. Conceptual Validation

This model fits naturally into neuromorphic cognitive architectures like:

Predictive Coding Networks (PCNs)
where the reasoning zone encodes beliefs and the planification zone generates predictions.

Global Workspace Theory (GWT)
where the orchestrator functions as a broadcast system for inter-module communication.

Active Inference / Free Energy Minimization
where homeostatic adaptation aligns neural firing with expected utility or goal signals.


The ultimate purpose of this system is to do a simulation of cognition and eventually at a later stage plugged to a visual LLM

Continual adaptation architecture is the key in this project. It needs to adapt to any new form of stimulation inputs

Should the orchestrator itself be a symbolic/meta controller like in software but that could potentially change for something else

Communication module need to interact with human-readable symbols

** 6. Usage: Supervised Training**

- Dataset formats (choose one):
  - JSONL: one object per line with `stimulus` and `tokens` fields.
    Example line: `{"stimulus": [0.1, 0.3, 0.0, 1.0], "tokens": ["TURN", "LEFT"]}`
  - CSV: header with `stimulus,tokens` where `stimulus` is a JSON list or space/comma-separated floats, and `tokens` is a space-separated list of tokens.

- Train with your dataset:
  - `training/train_orchestrator_dataset.py:1`
  - Command: `python training/train_orchestrator_dataset.py --train path/to/train.jsonl --val path/to/val.jsonl --epochs 10 --batch-size 32 --plan-hidden 64 --reason-hidden 32`
  - Checkpoints saved under `checkpoints/comm_dataset.pt` by default.

- Sampling options:
  - Top-k and nucleus (top-p) sampling are supported during generation.
  - Example (in code): `comm.generate(vec, max_len=12, greedy=False, top_k=10, top_p=0.9, temperature=0.8)`

- Demo with optional checkpoint loading:
  - `demo_main.py:1`
  - Command: `python demo_main.py`
  - If `checkpoints/comm_supervised.pt` or `checkpoints/comm_dataset.pt` exists, the demo can load and use the trained communication module.

** 7. Developer Notes**

- Core components and entry points:
  - `orchestrator.py:1` — Orchestrates plan → reason → communication; includes `sequence_loss()` and checkpoint helpers.
  - `zones/communication.py:1` — Learnable symbol encoder/decoder; AR generator with top-k/top-p; checkpoint save/load.
  - `zones/base_zone.py:1` — Zone base with state/batch handling.
  - `training/train_orchestrator_supervised.py:1` — Synthetic supervised example (stimulus→tokens proxy task).
  - `training/train_orchestrator_dataset.py:1` — Dataset-driven supervised training with validation metrics.

- Config:
  - `config/global_config.py:1` — NeuronConfig, SurrogateConfig, EncodingConfig for the spiking backbone.

- Metrics:
  - Token accuracy (teacher-forced argmax), exact sequence match (greedy/sampled generation vs target), and validation loss.

** 8. Gridworld Editor**

- Create custom grids with a simple Pygame UI:
  - Command: `python game/grid_editor_pygame.py [--size N] [--name NAME] [--cell PX] [--load NAME|PATH]`
  - Controls:
    - `1..7` select tool: Agent, Door, Wall, Monster, Block, Key, Erase
    - `S` save (enter a name); saved to `game/custom_grids/<name>.json`
    - `L` load by name; lists available files
    - `R` rename current grid
    - `[` / `]` resize grid; `C` clear walls; `K` clear keys
    - `H`/`J` adjust hazard move interval; `V` set vision radius
    - Left click places; Right click erases (temporarily switches to Erase)

- Run the Pygame demo on a saved grid:
  - `python demo_gridworld_pygame.py --load <name>`
  - Looks in `game/custom_grids/<name>.json` by default. You can also pass a full path or use `--grids-dir` to point to another folder.

- Save location
  - Editor saves to `game/custom_grids/<name>.json` by default.
  - To load by name, both the editor and the demo look in `game/custom_grids`. You can also pass a full file path to load from elsewhere.
