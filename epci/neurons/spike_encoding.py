import torch
import torch.nn as nn
from typing import Literal, Optional
from config.global_config import EncodingConfig


class SpikeEncoder(nn.Module):
    
    def __init__(self, config: Optional[EncodingConfig] = None):
        super().__init__()
        
        if config is None:
            config = EncodingConfig()
        
        self.config = config
        self.method = config.method
        self.timesteps = config.timesteps
        self.dt = config.dt
        self.poisson_stochastic = config.poisson_stochastic
        self.latency_tau = config.latency_tau
    
    def forward(
        self, 
        data: torch.Tensor,
        method: Optional[Literal['poisson', 'rate', 'latency']] = None
    ) -> torch.Tensor:
        
        if method is None:
            method = self.method
        
        if method == 'poisson':
            return self.poisson_encode(data)
        elif method == 'rate':
            return self.rate_encode(data)
        elif method == 'latency':
            return self.latency_encode(data)
        else:
            raise ValueError(f"Unknown encoding method: {method}")
    
    def poisson_encode(self, data: torch.Tensor) -> torch.Tensor:
        batch_size = data.size(0)
        data_dim = data.view(batch_size, -1).size(1)
        
        data_flat = data.view(batch_size, data_dim)
        data_normalized = torch.clamp(data_flat, 0.0, 1.0)
        
        spike_probs = data_normalized.unsqueeze(1).expand(batch_size, self.timesteps, data_dim)
        
        if self.poisson_stochastic and self.training:
            spikes = torch.bernoulli(spike_probs)
        else:
            spikes = (torch.rand_like(spike_probs) < spike_probs).float()
        
        return spikes
    
    def rate_encode(self, data: torch.Tensor) -> torch.Tensor:
        batch_size = data.size(0)
        data_dim = data.view(batch_size, -1).size(1)
        
        data_flat = data.view(batch_size, data_dim)
        data_normalized = torch.clamp(data_flat, 0.0, 1.0)
        
        spike_rates = data_normalized.unsqueeze(1).expand(batch_size, self.timesteps, data_dim)
        
        spikes = (spike_rates > 0.5).float()
        
        return spikes
    
    def latency_encode(self, data: torch.Tensor) -> torch.Tensor:
        batch_size = data.size(0)
        data_dim = data.view(batch_size, -1).size(1)
        
        data_flat = data.view(batch_size, data_dim)
        data_normalized = torch.clamp(data_flat, 0.0, 1.0)
        
        latencies = self.latency_tau * (1.0 - data_normalized)
        
        time_grid = torch.arange(self.timesteps, device=data.device, dtype=data.dtype).view(1, self.timesteps, 1)
        latencies_expanded = latencies.unsqueeze(1)
        
        spikes = (time_grid >= latencies_expanded).float()
        
        first_spike_mask = torch.zeros_like(spikes)
        for t in range(self.timesteps):
            if t == 0:
                first_spike_mask[:, t, :] = spikes[:, t, :]
            else:
                first_spike_mask[:, t, :] = spikes[:, t, :] * (1 - spikes[:, t-1, :])
        
        return first_spike_mask
    
    def encode_batch(
        self, 
        data: torch.Tensor,
        method: Optional[Literal['poisson', 'rate', 'latency']] = None
    ) -> torch.Tensor:
        return self.forward(data, method)
    
    def decode_spike_count(self, spikes: torch.Tensor) -> torch.Tensor:
        spike_counts = spikes.sum(dim=1)
        return spike_counts / self.timesteps
    
    def decode_first_spike_time(self, spikes: torch.Tensor) -> torch.Tensor:
        spike_times = torch.argmax(spikes, dim=1).float()
        
        no_spike_mask = (spikes.sum(dim=1) == 0)
        spike_times = torch.where(no_spike_mask, 
                                  torch.full_like(spike_times, float(self.timesteps)),
                                  spike_times)
        
        return spike_times
    
    def get_encoding_stats(self, spikes: torch.Tensor) -> dict:
        total_spikes = spikes.sum().item()
        possible_spikes = spikes.numel()
        
        spike_rate = total_spikes / possible_spikes
        
        spikes_per_timestep = spikes.sum(dim=(0, 2))
        temporal_variance = spikes_per_timestep.var().item()
        
        spikes_per_neuron = spikes.sum(dim=1)
        spatial_variance = spikes_per_neuron.var().item()
        
        return {
            'total_spikes': total_spikes,
            'spike_rate': spike_rate,
            'temporal_variance': temporal_variance,
            'spatial_variance': spatial_variance,
            'mean_spikes_per_timestep': spikes_per_timestep.mean().item(),
            'mean_spikes_per_neuron': spikes_per_neuron.mean().item()
        }


def poisson_spike_train(intensity: torch.Tensor, timesteps: int, dt: float = 1.0) -> torch.Tensor:
    spike_prob = intensity * dt
    spike_prob = torch.clamp(spike_prob, 0.0, 1.0)
    
    spikes = torch.bernoulli(spike_prob.unsqueeze(1).expand(-1, timesteps, -1))
    return spikes


def rate_spike_train(intensity: torch.Tensor, timesteps: int) -> torch.Tensor:
    intensity_normalized = torch.clamp(intensity, 0.0, 1.0)
    
    spikes = intensity_normalized.unsqueeze(1).expand(-1, timesteps, -1)
    return spikes


def latency_spike_train(intensity: torch.Tensor, timesteps: int, tau: float = 10.0) -> torch.Tensor:
    intensity_normalized = torch.clamp(intensity, 0.0, 1.0)
    
    latencies = tau * (1.0 - intensity_normalized)
    
    time_grid = torch.arange(timesteps, device=intensity.device).view(1, timesteps, 1)
    latencies_expanded = latencies.unsqueeze(1)
    
    spikes = (time_grid == latencies_expanded.long()).float()
    return spikes
