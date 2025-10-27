import torch
import torch.nn as nn
from typing import Optional, Tuple
from dataclasses import dataclass

from .lif_neuron import LIFNeuron, LIFNeuronState
from config.global_config import NeuronConfig


class AdaptiveLIFState:
    """State for adaptive LIF neurons with homeostatic regulation"""
    def __init__(
        self,
        membrane_potential: torch.Tensor,
        spike_history: Optional[torch.Tensor] = None,
        refractory_count: Optional[torch.Tensor] = None,
        homeostatic_threshold: Optional[torch.Tensor] = None,
        spike_rate_ema: Optional[torch.Tensor] = None,
        weight_scale: Optional[torch.Tensor] = None
    ):
        self.membrane_potential = membrane_potential
        self.spike_history = spike_history
        self.refractory_count = refractory_count
        self.homeostatic_threshold = homeostatic_threshold
        self.spike_rate_ema = spike_rate_ema
        self.weight_scale = weight_scale


class AdaptiveLIFNeuron(LIFNeuron):
    """
    Self-regulating LIF neuron with adaptive mechanisms:
    1. Homeostatic threshold adaptation (maintains target spike rate)
    2. Synaptic scaling (prevents saturation/silence)
    3. Activity-dependent plasticity
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        config: Optional[NeuronConfig] = None,
        surrogate_gradient = None,
        target_spike_rate: float = 0.2,
        adaptation_rate: float = 0.01,
        homeostatic_tau: float = 1000.0
    ):
        super().__init__(input_size, hidden_size, config, surrogate_gradient)
        
        self.target_spike_rate = target_spike_rate
        self.adaptation_rate = adaptation_rate
        self.homeostatic_tau = homeostatic_tau
        
        self.register_buffer('homeostatic_threshold', torch.ones(hidden_size) * self.threshold)
        self.register_buffer('spike_rate_ema', torch.zeros(hidden_size))
        self.register_buffer('weight_scale', torch.ones(1))
        
        self.threshold_min = 0.05
        self.threshold_max = 2.0
        self.weight_scale_min = 0.5
        self.weight_scale_max = 5.0
        
        self.update_counter = 0
        self.update_interval = 10
    
    def forward(
        self, 
        input_current: torch.Tensor, 
        state: Optional[AdaptiveLIFState] = None
    ) -> Tuple[torch.Tensor, AdaptiveLIFState]:
        
        batch_size = input_current.size(0)
        
        if state is None:
            state = self.init_adaptive_state(batch_size, input_current.device)
        
        membrane = state.membrane_potential
        refrac_count = state.refractory_count if state.refractory_count is not None else None
        
        current_weight_scale = self.weight_scale.clone().detach()
        weighted_input = self.fc(input_current) * current_weight_scale
        
        membrane_leak = self.alpha * membrane
        membrane_input = (1 - self.alpha) * weighted_input * self.dt
        membrane_new = membrane_leak + membrane_input
        
        if self.refractory_period > 0 and refrac_count is not None:
            in_refractory = refrac_count > 0
            membrane_new = torch.where(in_refractory, membrane, membrane_new)
        
        current_threshold = state.homeostatic_threshold.clone().detach().unsqueeze(0).expand(batch_size, -1)
        spike = self.surrogate(membrane_new, current_threshold.mean().item())
        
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
        
        if self.training:
            with torch.no_grad():
                batch_spike_rate = spike.mean(dim=0)
                new_ema = 0.99 * state.spike_rate_ema + 0.01 * batch_spike_rate
                self.spike_rate_ema.copy_(new_ema)
                state.spike_rate_ema = new_ema
        
        new_state = AdaptiveLIFState(
            membrane_potential=membrane_reset,
            spike_history=spike,
            refractory_count=refrac_count,
            homeostatic_threshold=state.homeostatic_threshold,
            spike_rate_ema=state.spike_rate_ema,
            weight_scale=state.weight_scale
        )
        
        return spike, new_state
    
    def init_adaptive_state(self, batch_size: int, device: torch.device) -> AdaptiveLIFState:
        membrane = torch.zeros(batch_size, self.hidden_size, device=device)
        spike_history = None
        refractory_count = torch.zeros(batch_size, self.hidden_size, device=device) if self.refractory_period > 0 else None
        
        homeostatic_threshold = self.homeostatic_threshold.clone()
        spike_rate_ema = self.spike_rate_ema.clone()
        weight_scale = self.weight_scale.clone()
        
        return AdaptiveLIFState(
            membrane, 
            spike_history, 
            refractory_count,
            homeostatic_threshold,
            spike_rate_ema,
            weight_scale
        )
    
    def update_homeostasis(self):
        """
        Homeostatic regulation: adjust thresholds to maintain target spike rate
        Called periodically during training
        """
        if not self.training:
            return
        
        with torch.no_grad():
            spike_rate_error = self.spike_rate_ema - self.target_spike_rate
            
            threshold_update = self.adaptation_rate * spike_rate_error
            new_threshold = self.homeostatic_threshold + threshold_update
            
            new_threshold = torch.clamp(
                new_threshold,
                self.threshold_min,
                self.threshold_max
            )
            
            self.homeostatic_threshold.copy_(new_threshold)
            
            silent_neurons = (self.spike_rate_ema < 0.01).float()
            saturated_neurons = (self.spike_rate_ema > 0.5).float()
            
            global_spike_rate = self.spike_rate_ema.mean().item()
            
            if global_spike_rate < 0.01:
                new_scale = torch.clamp(
                    self.weight_scale * 1.5,
                    self.weight_scale_min,
                    self.weight_scale_max
                )
                self.weight_scale.copy_(new_scale)
                new_threshold = torch.clamp(
                    self.homeostatic_threshold * 0.8,
                    self.threshold_min,
                    self.threshold_max
                )
                self.homeostatic_threshold.copy_(new_threshold)
            elif global_spike_rate < 0.05:
                new_scale = torch.clamp(
                    self.weight_scale * 1.2,
                    self.weight_scale_min,
                    self.weight_scale_max
                )
                self.weight_scale.copy_(new_scale)
            elif global_spike_rate > 0.25:
                new_scale = torch.clamp(
                    self.weight_scale * 0.85,
                    self.weight_scale_min,
                    self.weight_scale_max
                )
                self.weight_scale.copy_(new_scale)
                new_threshold = torch.clamp(
                    self.homeostatic_threshold * 1.15,
                    self.threshold_min,
                    self.threshold_max
                )
                self.homeostatic_threshold.copy_(new_threshold)
    
    def forward_sequence(
        self, 
        input_sequence: torch.Tensor,
        initial_state: Optional[AdaptiveLIFState] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, AdaptiveLIFState]:
        
        batch_size, timesteps, input_dim = input_sequence.shape
        
        if initial_state is None:
            state = self.init_adaptive_state(batch_size, input_sequence.device)
        else:
            state = initial_state
        
        spikes = []
        membranes = []
        
        for t in range(timesteps):
            spike, state = self.forward(input_sequence[:, t, :], state)
            spikes.append(spike)
            membranes.append(state.membrane_potential)
        
        spikes = torch.stack(spikes, dim=1)
        membranes = torch.stack(membranes, dim=1)
        
        if self.training:
            self.update_counter += 1
            if self.update_counter % self.update_interval == 0:
                self.update_homeostasis()
        
        return spikes, membranes, state
    
    def get_adaptation_stats(self) -> dict:
        """Get statistics about adaptive mechanisms"""
        return {
            'mean_threshold': self.homeostatic_threshold.mean().item(),
            'std_threshold': self.homeostatic_threshold.std().item(),
            'min_threshold': self.homeostatic_threshold.min().item(),
            'max_threshold': self.homeostatic_threshold.max().item(),
            'mean_spike_rate': self.spike_rate_ema.mean().item(),
            'weight_scale': self.weight_scale.item(),
            'silent_neurons': (self.spike_rate_ema < 0.01).sum().item(),
            'saturated_neurons': (self.spike_rate_ema > 0.5).sum().item()
        }
