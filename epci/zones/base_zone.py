from typing import Optional, Tuple, Dict

import torch
import torch.nn as nn

from neurons import SpikeEncoder, AdaptiveLIFNeuron, AdaptiveLIFState, LIFNeuron, LIFNeuronState
from core.interfaces import SpikeVectorBridge


class ZoneBase(nn.Module):
    """Base class for a functional zone built on the spiking neurons backbone.

    Pipeline:
    vector_in -> (SpikeEncoder) -> spikes_in -> (Neuron forward_sequence) -> spikes_hidden -> vector_out
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        encoder: Optional[SpikeEncoder] = None,
        neuron_type: str = 'adaptive_lif',  # 'lif' or 'adaptive_lif'
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.encoder = encoder or SpikeEncoder()
        self.bridge = SpikeVectorBridge(self.encoder)

        if neuron_type == 'lif':
            self.neuron: nn.Module = LIFNeuron(input_size=input_dim, hidden_size=hidden_dim)
            self._state: Optional[LIFNeuronState] = None
        else:
            self.neuron = AdaptiveLIFNeuron(input_size=input_dim, hidden_size=hidden_dim)
            self._state = None  # AdaptiveLIFState at runtime

    @torch.no_grad()
    def reset_state(self, batch_size: int, device: torch.device):
        if isinstance(self.neuron, AdaptiveLIFNeuron):
            self._state = self.neuron.init_adaptive_state(batch_size, device)
        else:
            self._state = self.neuron.init_state(batch_size, device)

    def forward_vector(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward from vector input to (spikes, vector_out).

        Returns:
            spikes_hidden: [B, T, H]
            vector_out: [B, H]
        """
        # Ensure state matches batch size
        bsz = x.size(0)
        if self._state is None:
            self.reset_state(bsz, x.device)
        else:
            mem = getattr(self._state, 'membrane_potential', None)
            if mem is None or mem.size(0) != bsz:
                self.reset_state(bsz, x.device)
        # Encode to spikes on input dimension
        spikes_in = self.encoder(x)  # [B, T, D]
        spikes_hidden, membranes, self._state = self.neuron.forward_sequence(spikes_in, initial_state=self._state)
        # Convert hidden spikes to vector representation
        vector_out = self.bridge.spikes_to_vector(spikes_hidden)
        return spikes_hidden, vector_out

    def diagnostics(self, spikes_hidden: torch.Tensor, membranes: Optional[torch.Tensor] = None) -> Dict[str, float]:
        if hasattr(self.neuron, 'get_adaptation_stats'):
            # type: ignore[attr-defined]
            return self.neuron.get_adaptation_stats()  # type: ignore[return-value]
        elif hasattr(self.neuron, 'get_diagnostics') and membranes is not None:
            return self.neuron.get_diagnostics(spikes_hidden, membranes)  # type: ignore[arg-type]
        else:
            return {}
