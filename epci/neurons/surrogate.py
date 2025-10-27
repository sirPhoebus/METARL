import torch
import torch.nn as nn
from typing import Optional, Literal
from config.global_config import SurrogateConfig


class SurrogateSpike(torch.autograd.Function):
    
    @staticmethod
    def forward(ctx, input: torch.Tensor, alpha: float, surrogate_type: str) -> torch.Tensor:
        ctx.save_for_backward(input)
        ctx.alpha = alpha
        ctx.surrogate_type = surrogate_type
        return (input >= 0.0).float()
    
    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple:
        input, = ctx.saved_tensors
        alpha = ctx.alpha
        surrogate_type = ctx.surrogate_type
        
        if surrogate_type == 'sigmoid':
            grad_input = grad_output * alpha * torch.sigmoid(alpha * input) * (1 - torch.sigmoid(alpha * input))
        elif surrogate_type == 'piecewise_linear':
            grad_input = grad_output * torch.clamp(1 - torch.abs(input), min=0.0)
        elif surrogate_type == 'exponential':
            grad_input = grad_output * alpha * torch.exp(-alpha * torch.abs(input))
        else:
            raise ValueError(f"Unknown surrogate type: {surrogate_type}")
        
        return grad_input, None, None


class SurrogateGradient(nn.Module):
    
    def __init__(self, config: Optional[SurrogateConfig] = None):
        super().__init__()
        
        if config is None:
            config = SurrogateConfig()
        
        self.config = config
        self.surrogate_type = config.type
        
        if config.learnable_alpha:
            initial_alpha = torch.tensor(config.alpha, dtype=torch.float32)
            self.alpha = nn.Parameter(initial_alpha)
        else:
            self.register_buffer('alpha', torch.tensor(config.alpha, dtype=torch.float32))
        
        self.alpha_min = config.alpha_min
        self.alpha_max = config.alpha_max
        self.gradient_clip = config.gradient_clip
        self.normalize_membrane = config.normalize_membrane
        
        self.running_mean = None
        self.running_std = None
        self.momentum = 0.9
    
    def forward(self, membrane_potential: torch.Tensor, threshold: float = 1.0) -> torch.Tensor:
        v_normalized = membrane_potential - threshold
        
        if self.normalize_membrane and self.training:
            v_normalized = self._normalize_potential(v_normalized)
        
        alpha_clamped = torch.clamp(self.alpha, self.alpha_min, self.alpha_max)
        
        if self.surrogate_type == 'learnable':
            spike = SurrogateSpike.apply(v_normalized, alpha_clamped, 'sigmoid')
        else:
            spike = SurrogateSpike.apply(v_normalized, alpha_clamped, self.surrogate_type)
        
        return spike
    
    def _normalize_potential(self, v: torch.Tensor) -> torch.Tensor:
        if self.running_mean is None:
            self.running_mean = v.mean().detach()
            self.running_std = v.std().detach() + 1e-8
        else:
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * v.mean().detach()
            self.running_std = self.momentum * self.running_std + (1 - self.momentum) * v.std().detach()
        
        v_norm = (v - self.running_mean) / (self.running_std + 1e-8)
        return v_norm
    
    def get_gradient_stats(self) -> dict:
        stats = {
            'alpha': self.alpha.item() if isinstance(self.alpha, nn.Parameter) else self.alpha.item(),
            'surrogate_type': self.surrogate_type,
            'normalize_membrane': self.normalize_membrane
        }
        
        if self.running_mean is not None:
            stats['running_mean'] = self.running_mean.item()
            stats['running_std'] = self.running_std.item()
        
        return stats
    
    def compute_gradient_bias(
        self, 
        membrane_potential: torch.Tensor, 
        threshold: float = 1.0,
        epsilon: float = 1e-4
    ) -> float:
        v = membrane_potential.detach().requires_grad_(True)
        
        spike = self.forward(v, threshold)
        loss = spike.sum()
        loss.backward()
        surrogate_grad = v.grad.clone()
        
        v_plus = v.detach() + epsilon
        v_minus = v.detach() - epsilon
        
        spike_plus = (v_plus >= threshold).float().sum()
        spike_minus = (v_minus >= threshold).float().sum()
        
        finite_diff_grad = (spike_plus - spike_minus) / (2 * epsilon)
        
        bias = torch.abs(surrogate_grad.mean() - finite_diff_grad).item()
        correlation = torch.corrcoef(torch.stack([
            surrogate_grad.flatten(),
            torch.ones_like(surrogate_grad.flatten()) * finite_diff_grad
        ]))[0, 1].item()
        
        return {
            'bias': bias,
            'correlation': correlation,
            'surrogate_grad_mean': surrogate_grad.mean().item(),
            'surrogate_grad_std': surrogate_grad.std().item()
        }


def spike_function_sigmoid(v: torch.Tensor, alpha: float = 100.0) -> torch.Tensor:
    return SurrogateSpike.apply(v, alpha, 'sigmoid')


def spike_function_piecewise(v: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    return SurrogateSpike.apply(v, alpha, 'piecewise_linear')


def spike_function_exponential(v: torch.Tensor, alpha: float = 100.0) -> torch.Tensor:
    return SurrogateSpike.apply(v, alpha, 'exponential')
