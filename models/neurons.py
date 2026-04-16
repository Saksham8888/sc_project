"""
Spiking Neuron Implementations
===============================

This module implements spiking neuron models used throughout the CMSAN network.

Key Components:
    - SurrogateSpike: Autograd-compatible spike function with surrogate gradients
    - LIFNeuron: Single Leaky Integrate-and-Fire neuron with configurable dynamics
    - LIFLayer: Fully-connected layer of LIF neurons with learnable synaptic weights

Biological Motivation:
    The Leaky Integrate-and-Fire (LIF) model captures the essential dynamics of
    biological neurons: membrane potential integration, exponential leak, and
    threshold-based firing. We use surrogate gradients to enable backpropagation
    through the non-differentiable spike function.

References:
    - Neftci, E.O., Mostafa, H., & Zenke, F. (2019). Surrogate Gradient Learning
      in Spiking Neural Networks. IEEE Signal Processing Magazine.
    - Zenke, F. & Ganguli, S. (2018). SuperSpike: Supervised Learning in
      Multilayer Spiking Neural Networks. Neural Computation.
"""

from __future__ import annotations

import math
from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn


# =============================================================================
# Surrogate Gradient Functions
# =============================================================================

class FastSigmoidSurrogate(torch.autograd.Function):
    """Surrogate gradient using the fast sigmoid function.

    Forward pass: Heaviside step function (hard threshold).
    Backward pass: Derivative of fast sigmoid  1 / (1 + slope * |x|)^2.

    This provides a smooth, well-behaved gradient that enables standard
    backpropagation through spike events.
    """

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx,
                membrane_potential: torch.Tensor,
                threshold: float,
                slope: float) -> torch.Tensor:
        """Compute spikes via hard thresholding.

        Args:
            ctx: Autograd context for saving tensors.
            membrane_potential: Current membrane potential [batch, neurons].
            threshold: Firing threshold voltage.
            slope: Steepness of the surrogate gradient.

        Returns:
            Binary spike tensor (0 or 1) with same shape as input.
        """
        ctx.save_for_backward(membrane_potential)
        ctx.threshold = threshold
        ctx.slope = slope
        return (membrane_potential >= threshold).float()

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx,
                 grad_output: torch.Tensor) -> Tuple[torch.Tensor, None, None]:
        """Compute surrogate gradient via fast sigmoid derivative.

        Args:
            ctx: Autograd context with saved tensors.
            grad_output: Upstream gradient.

        Returns:
            Tuple of gradients (only for membrane_potential; None for others).
        """
        membrane_potential, = ctx.saved_tensors
        centered = membrane_potential - ctx.threshold
        grad_surrogate = 1.0 / (1.0 + ctx.slope * torch.abs(centered)) ** 2
        return grad_output * grad_surrogate, None, None


class ArctanSurrogate(torch.autograd.Function):
    """Surrogate gradient using the arctan function.

    Provides an alternative surrogate with slightly different gradient profile,
    useful for ablation studies.
    """

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx,
                membrane_potential: torch.Tensor,
                threshold: float,
                slope: float) -> torch.Tensor:
        ctx.save_for_backward(membrane_potential)
        ctx.threshold = threshold
        ctx.slope = slope
        return (membrane_potential >= threshold).float()

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx,
                 grad_output: torch.Tensor) -> Tuple[torch.Tensor, None, None]:
        membrane_potential, = ctx.saved_tensors
        centered = membrane_potential - ctx.threshold
        grad_surrogate = ctx.slope / (
            math.pi * (1.0 + (ctx.slope * centered) ** 2)
        )
        return grad_output * grad_surrogate, None, None


class StraightThroughSurrogate(torch.autograd.Function):
    """Straight-through estimator: gradient is 1 where |v - threshold| < 0.5."""

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx,
                membrane_potential: torch.Tensor,
                threshold: float,
                slope: float) -> torch.Tensor:
        ctx.save_for_backward(membrane_potential)
        ctx.threshold = threshold
        return (membrane_potential >= threshold).float()

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx,
                 grad_output: torch.Tensor) -> Tuple[torch.Tensor, None, None]:
        membrane_potential, = ctx.saved_tensors
        centered = membrane_potential - ctx.threshold
        grad_surrogate = (torch.abs(centered) < 0.5).float()
        return grad_output * grad_surrogate, None, None


# Registry for surrogate gradient functions
SURROGATE_REGISTRY: Dict[str, type] = {
    "fast_sigmoid": FastSigmoidSurrogate,
    "arctan": ArctanSurrogate,
    "straight_through": StraightThroughSurrogate,
}


def get_spike_function(name: str = "fast_sigmoid"):
    """Retrieve a surrogate gradient spike function by name.

    Args:
        name: Name of the surrogate function. One of:
              'fast_sigmoid', 'arctan', 'straight_through'.

    Returns:
        The autograd Function class for the requested surrogate.

    Raises:
        ValueError: If name is not in the registry.
    """
    if name not in SURROGATE_REGISTRY:
        raise ValueError(
            f"Unknown surrogate function '{name}'. "
            f"Available: {list(SURROGATE_REGISTRY.keys())}"
        )
    return SURROGATE_REGISTRY[name]


# =============================================================================
# LIF Neuron
# =============================================================================

class LIFNeuron(nn.Module):
    """Leaky Integrate-and-Fire (LIF) spiking neuron.

    Implements the discrete-time LIF dynamics:
        v[t] = beta * v[t-1] + I[t]     (leak + integration)
        s[t] = H(v[t] - V_th)           (spike generation)
        v[t] = v[t] - s[t] * V_th       (reset, if 'subtract' mode)
        v[t] = v[t] * (1 - s[t])        (reset, if 'zero' mode)

    Attributes:
        threshold: Firing threshold voltage.
        decay: Membrane potential decay factor (beta in [0, 1]).
        reset_mode: How to reset after a spike ('zero' or 'subtract').
        surrogate_fn: Surrogate gradient function for the spike operation.
        slope: Slope parameter for the surrogate gradient.
    """

    def __init__(
        self,
        threshold: float = 1.0,
        decay: float = 0.9,
        reset_mode: Literal["zero", "subtract"] = "subtract",
        surrogate_fn: str = "fast_sigmoid",
        slope: float = 25.0,
        learnable_decay: bool = False,
    ) -> None:
        """Initialize LIF neuron.

        Args:
            threshold: Firing threshold for spike generation.
            decay: Membrane potential decay factor (beta). Values close to 1
                   give long memory; close to 0 give fast-forgetting neurons.
            reset_mode: Reset mechanism after firing.
                'subtract': v -= threshold (soft reset, preserves residual).
                'zero': v = 0 (hard reset).
            surrogate_fn: Name of surrogate gradient function.
            slope: Steepness of the surrogate gradient curve.
            learnable_decay: If True, decay becomes a learnable parameter.
        """
        super().__init__()
        self.threshold = threshold
        self.reset_mode = reset_mode
        self.slope = slope
        self._spike_fn = get_spike_function(surrogate_fn)

        if learnable_decay:
            # Parameterize in logit space to keep decay in (0, 1)
            self.decay_logit = nn.Parameter(
                torch.tensor(math.log(decay / (1.0 - decay)))
            )
        else:
            self.register_buffer("decay_logit", None)
            self._decay = decay

    @property
    def decay(self) -> torch.Tensor:
        """Get the decay factor, applying sigmoid if learnable."""
        if self.decay_logit is not None:
            return torch.sigmoid(self.decay_logit)
        return self._decay

    def forward(
        self,
        input_current: torch.Tensor,
        membrane: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Process one timestep of the LIF neuron.

        Args:
            input_current: Input synaptic current [batch, neurons].
            membrane: Previous membrane potential. If None, initialized to zero.

        Returns:
            Tuple of (spikes, updated_membrane):
                spikes: Binary spike tensor [batch, neurons].
                membrane: Updated membrane potential after reset [batch, neurons].
        """
        if membrane is None:
            membrane = torch.zeros_like(input_current)

        # Leaky integration
        membrane = self.decay * membrane + input_current

        # Spike generation with surrogate gradient
        spikes = self._spike_fn.apply(membrane, self.threshold, self.slope)

        # Reset mechanism
        if self.reset_mode == "subtract":
            membrane = membrane - spikes * self.threshold
        elif self.reset_mode == "zero":
            membrane = membrane * (1.0 - spikes)
        else:
            raise ValueError(f"Unknown reset mode: {self.reset_mode}")

        return spikes, membrane


# =============================================================================
# LIF Layer (Fully Connected)
# =============================================================================

class LIFLayer(nn.Module):
    """A fully-connected layer of LIF neurons with learnable synaptic weights.

    This layer applies a linear transformation (synaptic weights) to the input,
    followed by LIF neuron dynamics over multiple timesteps.

    Architecture:
        input -> Linear -> LIF neurons -> spikes (per timestep)

    Attributes:
        fc: Linear transformation layer (synaptic weights).
        neuron: LIF neuron model.
        num_steps: Number of simulation timesteps.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_steps: int = 20,
        threshold: float = 1.0,
        decay: float = 0.9,
        reset_mode: Literal["zero", "subtract"] = "subtract",
        surrogate_fn: str = "fast_sigmoid",
        slope: float = 25.0,
        bias: bool = True,
        dropout: float = 0.0,
        learnable_decay: bool = False,
    ) -> None:
        """Initialize LIF layer.

        Args:
            in_features: Number of input features.
            out_features: Number of output neurons.
            num_steps: Number of simulation timesteps.
            threshold: Neuron firing threshold.
            decay: Membrane decay factor.
            reset_mode: Reset mechanism ('zero' or 'subtract').
            surrogate_fn: Surrogate gradient function name.
            slope: Surrogate gradient slope.
            bias: Whether to include bias in linear layer.
            dropout: Dropout probability applied to spikes.
            learnable_decay: Whether decay is learnable.
        """
        super().__init__()
        self.num_steps = num_steps
        self.fc = nn.Linear(in_features, out_features, bias=bias)
        self.neuron = LIFNeuron(
            threshold=threshold,
            decay=decay,
            reset_mode=reset_mode,
            surrogate_fn=surrogate_fn,
            slope=slope,
            learnable_decay=learnable_decay,
        )
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

        # Initialize weights using Kaiming uniform
        nn.init.kaiming_uniform_(self.fc.weight, nonlinearity="linear")
        if self.fc.bias is not None:
            nn.init.zeros_(self.fc.bias)

    def forward(
        self,
        x: torch.Tensor,
        return_membrane: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """Process input through the LIF layer over multiple timesteps.

        Args:
            x: Input tensor.
                If 3D [batch, timesteps, features]: uses per-step input.
                If 2D [batch, features]: repeats across all timesteps.
            return_membrane: If True, also return membrane traces.

        Returns:
            Spike tensor [batch, timesteps, out_features].
            Optionally also membrane tensor [batch, timesteps, out_features].
        """
        batch_size = x.shape[0]

        # Handle both static (2D) and temporal (3D) inputs
        if x.dim() == 2:
            # Static input: apply linear once and repeat
            current = self.fc(x).unsqueeze(1).expand(-1, self.num_steps, -1)
        elif x.dim() == 3:
            # Temporal input: apply linear at each timestep
            # x shape: [batch, timesteps, features]
            T = x.shape[1]
            current = self.fc(x.reshape(-1, x.shape[-1])).reshape(
                batch_size, T, -1
            )
        else:
            raise ValueError(f"Expected 2D or 3D input, got {x.dim()}D")

        num_steps = current.shape[1]
        out_features = current.shape[2]

        spikes_list = []
        membrane_list = []
        membrane = torch.zeros(batch_size, out_features, device=x.device)

        for t in range(num_steps):
            spike, membrane = self.neuron(current[:, t, :], membrane)
            spike = self.dropout(spike)
            spikes_list.append(spike)
            if return_membrane:
                membrane_list.append(membrane.clone())

        # Stack: [batch, timesteps, out_features]
        spikes = torch.stack(spikes_list, dim=1)

        if return_membrane:
            membranes = torch.stack(membrane_list, dim=1)
            return spikes, membranes

        return spikes
