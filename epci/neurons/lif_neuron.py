import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict
from config.global_config import NeuronConfig
from .surrogate import SurrogateGradient


class LIFNeuronState:
    
    def __init__(
        self, 
        membrane_potential: torch.Tensor,
        spike_history: Optional[torch.Tensor] = None,
        refractory_count: Optional[torch.Tensor] = None
    ):
        self.membrane_potential = membrane_potential
        self.spike_history = spike_history
        self.refractory_count = refractory_count
    
    def detach(self) -> 'LIFNeuronState':
        return LIFNeuronState(
            membrane_potential=self.membrane_potential.detach(),
            spike_history=self.spike_history.detach() if self.spike_history is not None else None,
            refractory_count=self.refractory_count.detach() if self.refractory_count is not None else None
        )
    
    def clone(self) -> 'LIFNeuronState':
        return LIFNeuronState(
            membrane_potential=self.membrane_potential.clone(),
            spike_history=self.spike_history.clone() if self.spike_history is not None else None,
            refractory_count=self.refractory_count.clone() if self.refractory_count is not None else None
        )


class LIFNeuron(nn.Module):
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        config: Optional[NeuronConfig] = None,
        surrogate_gradient: Optional[SurrogateGradient] = None
    ):
        super().__init__()
        
        if config is None:
            config = NeuronConfig()
        
        self.config = config
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        self.alpha = config.alpha
        self.threshold = config.threshold
        self.reset_mode = config.reset_mode
        self.refractory_period = config.refractory_period
        self.dt = config.dt
        
        self.adaptive_threshold = config.adaptive_threshold
        self.threshold_adaptation_rate = config.threshold_adaptation_rate
        
        if self.adaptive_threshold:
            self.register_buffer('adaptive_thresh', torch.ones(hidden_size) * self.threshold)
        
        self.fc = nn.Linear(input_size, hidden_size, bias=True)
        
        if surrogate_gradient is None:
            from config.global_config import SurrogateConfig
            surrogate_gradient = SurrogateGradient(SurrogateConfig())
        self.surrogate = surrogate_gradient
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc.weight, gain=2.0)
        if self.fc.bias is not None:
            nn.init.constant_(self.fc.bias, 0.0)
    
    def forward(
        self, 
        input_current: torch.Tensor, 
        state: Optional[LIFNeuronState] = None
    ) -> Tuple[torch.Tensor, LIFNeuronState]:
        
        batch_size = input_current.size(0)
        
        if state is None:
            state = self.init_state(batch_size, input_current.device)
        
        membrane = state.membrane_potential
        refrac_count = state.refractory_count if state.refractory_count is not None else None
        
        weighted_input = self.fc(input_current)
        
        membrane_leak = self.alpha * membrane
        membrane_input = (1 - self.alpha) * weighted_input * self.dt
        membrane_new = membrane_leak + membrane_input
        
        if self.refractory_period > 0 and refrac_count is not None:
            in_refractory = refrac_count > 0
            membrane_new = torch.where(in_refractory, membrane, membrane_new)
        
        current_threshold = self.adaptive_thresh if self.adaptive_threshold else self.threshold
        spike = self.surrogate(membrane_new, current_threshold)
        
        if self.reset_mode == 'hard':
            membrane_reset = torch.where(spike.bool(), torch.zeros_like(membrane_new), membrane_new)
        else:
            membrane_reset = membrane_new - spike * current_threshold
        
        if self.refractory_period > 0:
            if refrac_count is None:
                refrac_count = torch.zeros_like(spike)
            refrac_count = torch.where(spike.bool(), 
                                      torch.full_like(refrac_count, float(self.refractory_period)),
                                      torch.clamp(refrac_count - 1, min=0.0))
        
        if self.adaptive_threshold:
            spike_rate = spike.mean(dim=0)
            self.adaptive_thresh = self.adaptive_thresh + self.threshold_adaptation_rate * (
                spike_rate - self.config.target_spike_rate
            )
            self.adaptive_thresh = torch.clamp(self.adaptive_thresh, 0.5, 2.0)
        
        new_state = LIFNeuronState(
            membrane_potential=membrane_reset,
            spike_history=spike,
            refractory_count=refrac_count
        )
        
        return spike, new_state
    
    def init_state(self, batch_size: int, device: torch.device) -> LIFNeuronState:
        membrane = torch.zeros(batch_size, self.hidden_size, device=device)
        spike_history = None
        refractory_count = torch.zeros(batch_size, self.hidden_size, device=device) if self.refractory_period > 0 else None
        
        return LIFNeuronState(membrane, spike_history, refractory_count)
    
    def forward_sequence(
        self, 
        input_sequence: torch.Tensor,
        initial_state: Optional[LIFNeuronState] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, LIFNeuronState]:
        
        batch_size, timesteps, input_dim = input_sequence.shape
        
        if initial_state is None:
            state = self.init_state(batch_size, input_sequence.device)
        else:
            state = initial_state
        
        spikes = []
        membranes = []
        
        for t in range(timesteps):
            spike, state = self.forward(input_sequence[:, t, :], state)
            spikes.append(spike)
            membranes.append(state.membrane_potential)
        
        spike_tensor = torch.stack(spikes, dim=1)
        membrane_tensor = torch.stack(membranes, dim=1)
        
        return spike_tensor, membrane_tensor, state
    
    def get_spike_rate(self, spikes: torch.Tensor) -> torch.Tensor:
        return spikes.mean(dim=(0, 1))
    
    def compute_spike_regularization(
        self, 
        spikes: torch.Tensor, 
        target_rate: Optional[float] = None
    ) -> torch.Tensor:
        if target_rate is None:
            target_rate = self.config.target_spike_rate
        
        actual_rate = spikes.mean()
        reg_loss = (actual_rate - target_rate) ** 2
        
        return reg_loss
    
    def get_diagnostics(self, spikes: torch.Tensor, membranes: torch.Tensor) -> Dict[str, float]:
        spike_rate = self.get_spike_rate(spikes)
        
        diagnostics = {
            'mean_spike_rate': spike_rate.mean().item(),
            'min_spike_rate': spike_rate.min().item(),
            'max_spike_rate': spike_rate.max().item(),
            'std_spike_rate': spike_rate.std().item(),
            'mean_membrane': membranes.mean().item(),
            'std_membrane': membranes.std().item(),
            'silent_neurons': (spike_rate < self.config.min_spike_rate).sum().item(),
            'saturated_neurons': (spike_rate > self.config.max_spike_rate).sum().item()
        }
        
        if self.adaptive_threshold:
            diagnostics['mean_adaptive_threshold'] = self.adaptive_thresh.mean().item()
            diagnostics['std_adaptive_threshold'] = self.adaptive_thresh.std().item()
        
        return diagnostics
    
    def reset_parameters(self):
        self._init_weights()
        if self.adaptive_threshold:
            self.adaptive_thresh.fill_(self.threshold)
