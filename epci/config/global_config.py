from dataclasses import dataclass


@dataclass
class NeuronConfig:
    # Membrane dynamics
    alpha: float = 0.95  # leak factor per step
    dt: float = 1.0

    # Spiking and reset
    threshold: float = 1.0
    reset_mode: str = 'soft'  # 'soft' or 'hard'
    refractory_period: int = 0  # steps

    # Adaptation
    adaptive_threshold: bool = False
    threshold_adaptation_rate: float = 0.01

    # Target activity for regularization and diagnostics
    target_spike_rate: float = 0.2
    min_spike_rate: float = 0.01
    max_spike_rate: float = 0.5


@dataclass
class SurrogateConfig:
    # Surrogate gradient function
    type: str = 'sigmoid'  # 'sigmoid' | 'piecewise_linear' | 'exponential' | 'learnable'
    alpha: float = 10.0
    learnable_alpha: bool = False

    # Safety/normalization
    alpha_min: float = 1.0
    alpha_max: float = 100.0
    gradient_clip: float | None = None
    normalize_membrane: bool = False


@dataclass
class EncodingConfig:
    # Spike encoding parameters
    method: str = 'poisson'  # 'poisson' | 'rate' | 'latency'
    timesteps: int = 20
    dt: float = 1.0

    # Poisson specifics
    poisson_stochastic: bool = True

    # Latency encoding
    latency_tau: float = 10.0

