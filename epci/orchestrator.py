from typing import Dict, Any, Optional, List

import torch
import torch.nn as nn

from neurons import SpikeEncoder
from zones.planification import PlanificationZone
from zones.reasoning import ReasoningZone
from zones.communication import CommunicationModule
from analysis.synergy import EmergenceTracker


class Orchestrator(nn.Module):
    """Meta-controller coordinating the three zones and interfaces.

    Timescales:
    - Fast: neuron steps inside zones (handled by SpikeEncoder.timesteps)
    - Slow: orchestrator steps per call to `step`
    """

    def __init__(
        self,
        input_dim: int,
        plan_hidden: int,
        reason_hidden: int,
        action_dim: Optional[int] = None,
        vocab: Optional[List[str]] = None,
        device: Optional[torch.device] = None,
        shared_comm: CommunicationModule | None = None,
        track_emergence: bool = False,
        emergence_bins: int = 2,
        emergence_lag: int = 1,
    ):
        super().__init__()
        self.device = device or torch.device('cpu')
        self.encoder = SpikeEncoder()
        self._emergence_tracker = EmergenceTracker(lag=emergence_lag, bins=emergence_bins) if track_emergence else None
        self._persona_symbols: Optional[List[str]] = None

        # Zones
        self.plan = PlanificationZone(input_dim=input_dim, hidden_dim=plan_hidden)
        self.reason = ReasoningZone(input_dim=plan_hidden, hidden_dim=reason_hidden)
        # Richer communication with learnable embeddings/decoder
        # Allow sharing a single CommunicationModule across agents
        self.comm = shared_comm or CommunicationModule(
            vocab=vocab,
            encoder=self.encoder,
            input_dim=input_dim,
            latent_dim=reason_hidden,
            embed_dim=reason_hidden,
            k=3,
            use_attention=True,
            temperature=1.0,
        )

        # Optional policy head for action selection in games
        self.action_dim = action_dim
        if action_dim is not None and action_dim > 0:
            self.policy = nn.Sequential(
                nn.Linear(reason_hidden, max(16, reason_hidden)),
                nn.ReLU(),
                nn.Linear(max(16, reason_hidden), action_dim),
            )
            self.value = nn.Sequential(
                nn.Linear(reason_hidden, max(16, reason_hidden)),
                nn.ReLU(),
                nn.Linear(max(16, reason_hidden), 1),
            )
        else:
            self.policy = None
            self.value = None

        self._init_states(batch_size=1)

    @torch.no_grad()
    def _init_states(self, batch_size: int):
        self.plan.reset_state(batch_size, self.device)
        self.reason.reset_state(batch_size, self.device)
        if self._emergence_tracker is not None:
            self._emergence_tracker.reset()

    def set_batch_size(self, batch_size: int):
        self._init_states(batch_size)

    def step(self, stimulus: torch.Tensor, symbols_in: Optional[List[List[str]]] = None) -> Dict[str, Any]:
        """One orchestrator cycle.

        Args:
            stimulus: [B, input_dim] external continuous input (e.g., sensory vector)
            symbols_in: optional symbolic commands input
        Returns:
            dict with intermediate vectors, spikes, and output symbols
        """
        batch, dim = stimulus.shape
        stimulus = self._augment_stimulus(stimulus, symbols_in)

        # Planification
        p_spikes, p_vec = self.plan(stimulus)

        # Reasoning (latent)
        r_spikes, r_vec = self.reason(p_vec)

        # Communication (decode to symbols)
        symbols_out = self.comm.vector_to_symbols(r_vec)
        seq_out = self.comm.generate(r_vec, max_len=6)
        if self._emergence_tracker is not None:
            with torch.no_grad():
                comm_vec = self.comm.proj_from_latent(r_vec)
            self._record_emergence(p_vec, r_vec, comm_vec)

        return {
            'plan_vector': p_vec,
            'plan_spikes': p_spikes,
            'reason_vector': r_vec,
            'reason_spikes': r_spikes,
            'symbols_out': symbols_out,
            'seq_out': seq_out,
        }

    # Training utilities
    def sequence_loss(self, stimulus: torch.Tensor, target_symbols: List[List[str]]) -> torch.Tensor:
        """Compute supervised sequence loss from stimulus to target tokens.

        Backpropagates through plan -> reason -> comm sequence decoder.
        """
        batch, dim = stimulus.shape
        # Reset states per supervised step to avoid cross-iteration graph accumulation
        self.plan.reset_state(batch, stimulus.device)
        self.reason.reset_state(batch, stimulus.device)
        stimulus = self._augment_stimulus(stimulus)
        p_spikes, p_vec = self.plan(stimulus)
        r_spikes, r_vec = self.reason(p_vec)
        if self._emergence_tracker is not None:
            with torch.no_grad():
                comm_vec = self.comm.proj_from_latent(r_vec)
            self._record_emergence(p_vec, r_vec, comm_vec)
        # Compute AR decoder loss
        loss = self.comm.sequence_loss(r_vec, target_symbols)
        return loss

    # Policy utilities
    def policy_logits(self, stimulus: torch.Tensor) -> torch.Tensor:
        if self.policy is None:
            raise RuntimeError("Policy head not initialized; set action_dim in Orchestrator.")
        # Ensure fresh states per call to avoid graph accumulation across updates
        self.plan.reset_state(stimulus.size(0), stimulus.device)
        self.reason.reset_state(stimulus.size(0), stimulus.device)
        # Forward to reason vector
        _, p_vec = self.plan(stimulus)
        _, r_vec = self.reason(p_vec)
        return self.policy(r_vec)

    def policy_loss(self, stimulus: torch.Tensor, target_actions: torch.Tensor) -> torch.Tensor:
        logits = self.policy_logits(stimulus)
        return nn.functional.cross_entropy(logits, target_actions.long())

    def act(self, stimulus: torch.Tensor, greedy: bool = True, temperature: float = 1.0) -> torch.Tensor:
        logits = self.policy_logits(stimulus)
        if greedy:
            return logits.argmax(dim=-1)
        probs = torch.softmax(logits / max(1e-6, temperature), dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(1)

    def value_estimate(self, stimulus: torch.Tensor) -> torch.Tensor:
        if self.value is None:
            raise RuntimeError("Value head not initialized; set action_dim in Orchestrator.")
        self.plan.reset_state(stimulus.size(0), stimulus.device)
        self.reason.reset_state(stimulus.size(0), stimulus.device)
        stimulus = self._augment_stimulus(stimulus)
        stimulus = self._augment_stimulus(stimulus)
        _, p_vec = self.plan(stimulus)
        _, r_vec = self.reason(p_vec)
        if self._emergence_tracker is not None:
            with torch.no_grad():
                comm_vec = self.comm.proj_from_latent(r_vec)
            self._record_emergence(p_vec, r_vec, comm_vec)
        return self.value(r_vec).squeeze(-1)

    # Policy checkpoint helpers (save/load only policy/value heads)
    def save_policy(self, path: str):
        to_save = {}
        if self.policy is not None:
            to_save['policy'] = self.policy.state_dict()
        if self.value is not None:
            to_save['value'] = self.value.state_dict()
        torch.save(to_save, path)

    def load_policy(self, path: str, map_location: Optional[str | torch.device] = None):
        data = torch.load(path, map_location=map_location)
        if self.policy is not None and 'policy' in data:
            self.policy.load_state_dict(data['policy'])
        if self.value is not None and 'value' in data:
            self.value.load_state_dict(data['value'])

    def save_comm(self, path: str):
        self.comm.save_checkpoint(path)

    def load_comm(self, path: str, map_location: Optional[str | torch.device] = None):
        # Replace comm with loaded instance (same API)
        loaded = CommunicationModule.load_checkpoint(path, map_location=map_location)
        # Preserve encoder/bridge reference if needed
        loaded.encoder = self.comm.encoder
        loaded.bridge = self.comm.bridge
        self.comm = loaded

    def reset_emergence_tracking(self):
        if self._emergence_tracker is not None:
            self._emergence_tracker.reset()

    def emergence_metrics(self, reset: bool = True) -> Dict[str, float]:
        if self._emergence_tracker is None:
            return {}
        metrics = self._emergence_tracker.metrics()
        if reset:
            self._emergence_tracker.reset()
        return metrics

    def record_emergence(self, plan_vector: torch.Tensor, reason_vector: torch.Tensor):
        if self._emergence_tracker is None:
            return
        with torch.no_grad():
            comm_vec = self.comm.proj_from_latent(reason_vector)
        self._record_emergence(plan_vector, reason_vector, comm_vec)

    def _record_emergence(self, plan_vector: torch.Tensor, reason_vector: torch.Tensor, comm_vector: torch.Tensor):
        if self._emergence_tracker is None:
            return
        self._emergence_tracker.update(plan_vector.detach().cpu(), reason_vector.detach().cpu(), comm_vector.detach().cpu())

    def set_persona(self, symbols: List[str]):
        self._persona_symbols = list(symbols)

    def clear_persona(self):
        self._persona_symbols = None

    def _augment_stimulus(self, stimulus: torch.Tensor, symbols_in: Optional[List[List[str]]] = None) -> torch.Tensor:
        batch, dim = stimulus.shape
        resolved = self._resolve_symbols(symbols_in, batch)
        if resolved is None:
            return stimulus
        sym_vec = self.comm.symbols_to_vector(resolved, dim=dim).to(stimulus.device, dtype=stimulus.dtype)
        return torch.clamp(stimulus + sym_vec, 0.0, 1.0)

    def _resolve_symbols(self, symbols_in: Optional[List[List[str]]], batch: int) -> Optional[List[List[str]]]:
        persona = self._persona_symbols
        if symbols_in is None and persona is None:
            return None
        resolved: List[List[str]] = []
        for idx in range(batch):
            tokens: List[str] = []
            if persona is not None:
                tokens.extend(persona)
            if symbols_in is not None and idx < len(symbols_in):
                tokens.extend(symbols_in[idx])
            if tokens:
                resolved.append(tokens)
            else:
                resolved.append([])
        return resolved
