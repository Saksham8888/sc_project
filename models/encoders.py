"""
Modality-Specific Spike Encoders
=================================

This module implements spike encoding strategies for each input modality:

    - VisionEncoder: Rate coding — firing rate proportional to pixel intensity
    - AudioEncoder: Temporal coding — precise spike timing encodes features
    - TextEncoder: Burst coding — spike bursts encode discrete token features

Biological Motivation:
    Different sensory systems in the brain use different coding strategies.
    Visual cortex neurons exhibit rate-coded responses, auditory neurons
    encode information in precise spike timing (phase locking), and higher
    cortical areas use burst firing for salient information.

Each encoder transforms raw features into spike trains [batch, timesteps, spike_dim]
that feed into the alignment layer.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from models.neurons import LIFLayer, LIFNeuron


# =============================================================================
# Vision Encoder (Rate Coding)
# =============================================================================

class VisionEncoder(nn.Module):
    """Encode visual features into spike trains using rate coding.

    Rate coding maps feature magnitudes to firing rates: stronger features
    produce higher spike rates, mimicking the way retinal ganglion cells
    encode luminance via firing frequency.

    Architecture:
        input_features -> Linear -> ReLU -> Linear -> LIF Layer -> spikes

    The LIF layer naturally produces rate-coded outputs because constant
    input current leads to periodic firing whose rate increases with current.

    Attributes:
        projection: Two-layer MLP to project features into synaptic current space.
        lif: LIF layer that converts projected features into spike trains.
    """

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 256,
        spike_dim: int = 128,
        num_steps: int = 20,
        threshold: float = 1.0,
        decay: float = 0.9,
        surrogate_fn: str = "fast_sigmoid",
        slope: float = 25.0,
        dropout: float = 0.1,
    ) -> None:
        """Initialize VisionEncoder.

        Args:
            input_dim: Dimension of input visual features (e.g., from CNN backbone).
            hidden_dim: Intermediate projection dimension.
            spike_dim: Output spike train dimension per timestep.
            num_steps: Number of timesteps for spike simulation.
            threshold: LIF neuron threshold.
            decay: LIF membrane decay factor.
            surrogate_fn: Surrogate gradient function name.
            slope: Surrogate gradient steepness.
            dropout: Dropout probability.
        """
        super().__init__()
        self.num_steps = num_steps

        # Feature projection network
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, spike_dim),
        )

        # LIF layer for rate-coded spike generation
        self.lif = LIFLayer(
            in_features=spike_dim,
            out_features=spike_dim,
            num_steps=num_steps,
            threshold=threshold,
            decay=decay,
            surrogate_fn=surrogate_fn,
            slope=slope,
            dropout=dropout,
        )

        # Gain modulation: learnable scale for input current
        self.gain = nn.Parameter(torch.ones(spike_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode visual features as spike trains via rate coding.

        Args:
            x: Visual feature tensor.
                If 2D [batch, features]: static features replicated over time.
                If 3D [batch, timesteps, features]: temporal features.

        Returns:
            Spike trains [batch, num_steps, spike_dim].
        """
        if x.dim() == 3:
            # Temporal: project each frame independently
            batch, T, _ = x.shape
            projected = self.projection(x.reshape(-1, x.shape[-1]))
            projected = projected.reshape(batch, T, -1)
        else:
            # Static: project once
            projected = self.projection(x)

        # Apply gain modulation
        projected = projected * self.gain

        # Generate rate-coded spikes
        spikes = self.lif(projected)

        return spikes


# =============================================================================
# Audio Encoder (Temporal Coding)
# =============================================================================

class AudioEncoder(nn.Module):
    """Encode audio features into spike trains using temporal coding.

    Temporal coding encodes information in the precise timing of spikes
    rather than firing rate. Stronger features produce earlier spikes,
    mimicking the time-to-first-spike coding observed in auditory neurons.

    Architecture:
        mel_features -> Linear -> time-dependent current modulation
                     -> LIF Layer -> temporally-coded spikes

    The key difference from rate coding is that input current varies
    over time, creating precise temporal patterns that carry information
    in spike timing rather than spike count.

    Attributes:
        projection: Feature projection network.
        temporal_kernel: 1D convolution for temporal context mixing.
        lif: LIF layer for spike generation.
    """

    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 256,
        spike_dim: int = 128,
        num_steps: int = 20,
        threshold: float = 1.0,
        decay: float = 0.85,
        surrogate_fn: str = "fast_sigmoid",
        slope: float = 25.0,
        dropout: float = 0.1,
    ) -> None:
        """Initialize AudioEncoder.

        Args:
            input_dim: Dimension of audio features (e.g., mel spectrogram bins).
            hidden_dim: Intermediate projection dimension.
            spike_dim: Output spike train dimension per timestep.
            num_steps: Number of timesteps for spike simulation.
            threshold: LIF neuron threshold.
            decay: LIF membrane decay (lower than vision for temporal precision).
            surrogate_fn: Surrogate gradient function name.
            slope: Surrogate gradient steepness.
            dropout: Dropout probability.
        """
        super().__init__()
        self.num_steps = num_steps
        self.spike_dim = spike_dim

        # Feature projection
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, spike_dim),
        )

        # Temporal convolution for local context mixing in time
        self.temporal_kernel = nn.Conv1d(
            in_channels=spike_dim,
            out_channels=spike_dim,
            kernel_size=3,
            padding=1,
            groups=spike_dim,  # Depthwise: preserves per-neuron temporal dynamics
        )

        # Temporal basis: learnable time-dependent current modulation
        self.temporal_basis = nn.Parameter(
            torch.randn(1, num_steps, spike_dim) * 0.1
        )

        # LIF layer
        self.lif = LIFLayer(
            in_features=spike_dim,
            out_features=spike_dim,
            num_steps=num_steps,
            threshold=threshold,
            decay=decay,
            surrogate_fn=surrogate_fn,
            slope=slope,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode audio features as temporally-coded spike trains.

        Args:
            x: Audio feature tensor.
                If 2D [batch, features]: static features with temporal modulation.
                If 3D [batch, timesteps, features]: temporal features (e.g., mel frames).

        Returns:
            Spike trains [batch, num_steps, spike_dim].
        """
        if x.dim() == 3:
            batch, T, _ = x.shape
            projected = self.projection(x.reshape(-1, x.shape[-1]))
            projected = projected.reshape(batch, T, -1)

            # Interpolate to match num_steps if needed
            if T != self.num_steps:
                projected = projected.permute(0, 2, 1)  # [B, D, T]
                projected = nn.functional.interpolate(
                    projected, size=self.num_steps, mode="linear",
                    align_corners=False,
                )
                projected = projected.permute(0, 2, 1)  # [B, num_steps, D]
        else:
            # Static: expand with temporal basis
            projected = self.projection(x)  # [batch, spike_dim]
            projected = projected.unsqueeze(1) + self.temporal_basis
            # [batch, num_steps, spike_dim]

        # Apply temporal convolution for local context
        # Conv1d expects [batch, channels, time]
        projected_t = projected.permute(0, 2, 1)
        projected_t = self.temporal_kernel(projected_t)
        projected = projected_t.permute(0, 2, 1)

        # Generate temporally-coded spikes
        spikes = self.lif(projected)

        return spikes


# =============================================================================
# Text Encoder (Burst Coding)
# =============================================================================

class TextEncoder(nn.Module):
    """Encode text embeddings into spike trains using burst coding.

    Burst coding uses short bursts of high-frequency spikes to encode
    salient information, mimicking thalamic relay neurons that switch
    between tonic (single spike) and burst (multiple rapid spikes) modes.

    Architecture:
        word_embeddings -> Linear -> burst gate (sigmoid) -> modulated spikes
                       -> LIF Layer -> burst-pattern spike trains

    The burst gate learns which features should produce burst patterns,
    while the LIF dynamics shape the temporal structure of each burst.

    Attributes:
        projection: Feature projection network.
        burst_gate: Gating network that determines burst probability.
        lif: LIF layer for spike generation.
    """

    def __init__(
        self,
        input_dim: int = 300,
        hidden_dim: int = 256,
        spike_dim: int = 128,
        num_steps: int = 20,
        threshold: float = 1.0,
        decay: float = 0.7,
        surrogate_fn: str = "fast_sigmoid",
        slope: float = 25.0,
        dropout: float = 0.1,
        burst_length: int = 3,
    ) -> None:
        """Initialize TextEncoder.

        Args:
            input_dim: Dimension of text embeddings.
            hidden_dim: Intermediate projection dimension.
            spike_dim: Output spike train dimension per timestep.
            num_steps: Number of timesteps for spike simulation.
            threshold: LIF neuron threshold.
            decay: LIF membrane decay (lower for sharper bursts).
            surrogate_fn: Surrogate gradient function name.
            slope: Surrogate gradient steepness.
            dropout: Dropout probability.
            burst_length: Duration of each spike burst in timesteps.
        """
        super().__init__()
        self.num_steps = num_steps
        self.burst_length = burst_length

        # Feature projection
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, spike_dim),
        )

        # Burst gating: determines which neurons fire in bursts
        self.burst_gate = nn.Sequential(
            nn.Linear(input_dim, spike_dim),
            nn.Sigmoid(),
        )

        # Burst timing: learnable burst onset pattern
        self.burst_pattern = nn.Parameter(
            self._init_burst_pattern(num_steps, spike_dim, burst_length)
        )

        # LIF layer with lower decay for sharper bursts
        self.lif = LIFLayer(
            in_features=spike_dim,
            out_features=spike_dim,
            num_steps=num_steps,
            threshold=threshold,
            decay=decay,
            surrogate_fn=surrogate_fn,
            slope=slope,
            dropout=dropout,
        )

    @staticmethod
    def _init_burst_pattern(
        num_steps: int, spike_dim: int, burst_length: int
    ) -> torch.Tensor:
        """Create initial burst pattern template.

        Generates a pattern where high current is concentrated in short
        bursts distributed across the temporal dimension.

        Args:
            num_steps: Number of timesteps.
            spike_dim: Number of neurons.
            burst_length: Duration of each burst.

        Returns:
            Pattern tensor [1, num_steps, spike_dim].
        """
        pattern = torch.zeros(1, num_steps, spike_dim)
        # Create staggered bursts across neurons
        for i in range(spike_dim):
            # Each neuron gets a burst at a different time
            onset = (i * num_steps // spike_dim) % num_steps
            for dt in range(burst_length):
                t = (onset + dt) % num_steps
                pattern[0, t, i] = 1.0
        return pattern

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode text features as burst-coded spike trains.

        Args:
            x: Text embedding tensor [batch, features] or
               [batch, seq_len, features] (will be mean-pooled over seq_len).

        Returns:
            Spike trains [batch, num_steps, spike_dim].
        """
        # Pool over sequence length if needed
        if x.dim() == 3:
            x = x.mean(dim=1)  # [batch, features]

        # Project features
        projected = self.projection(x)  # [batch, spike_dim]

        # Compute burst gate
        gate = self.burst_gate(x)  # [batch, spike_dim]

        # Create burst-modulated input current
        # projected: feature intensity, gate: which neurons burst,
        # burst_pattern: when they burst
        current = (
            projected.unsqueeze(1)       # [batch, 1, spike_dim]
            * gate.unsqueeze(1)          # [batch, 1, spike_dim]
            * self.burst_pattern         # [1, num_steps, spike_dim]
        )  # -> [batch, num_steps, spike_dim]

        # Generate burst-coded spikes
        spikes = self.lif(current)

        return spikes
