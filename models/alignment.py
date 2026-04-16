"""
Temporal Alignment and Coincidence Detection Module
=====================================================

This is the CORE module of the CMSAN architecture.

It implements biologically-inspired coincidence detection to determine whether
spike trains from different modalities are temporally synchronized.

Key Components:
    - CoincidenceDetector: Detects simultaneous spikes across modalities
    - TemporalAlignmentLayer: Full alignment layer with windowed detection,
      lateral inhibition, and readout

Biological Motivation:
    In the medial superior olive (MSO) of the auditory brainstem, coincidence
    detector neurons fire maximally when inputs from both ears arrive
    simultaneously — the basis of binaural sound localization. We generalize
    this principle to cross-modal alignment: coincidence neurons fire when
    spikes from vision and audio modalities align temporally, indicating
    that the modalities are synchronized.

    The temporal coincidence window acts like a synaptic integration window,
    allowing for slight timing differences (jitter tolerance). Lateral
    inhibition sharpens the temporal selectivity, mimicking inhibitory
    interneurons in the MSO circuit.

References:
    - Carr, C.E. & Konishi, M. (1990). A circuit for detection of interaural
      time differences in the brain stem of the barn owl. J. Neurosci.
    - Gerstner, W. et al. (2014). Neuronal Dynamics. Cambridge University Press.
"""

from __future__ import annotations

from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.neurons import LIFNeuron


# =============================================================================
# Coincidence Detector
# =============================================================================

class CoincidenceDetector(nn.Module):
    """Biologically-inspired coincidence detection neuron.

    Detects temporal alignment between two spike trains by computing a
    windowed cross-correlation in spike space. The detector fires when
    spikes from both modalities fall within a narrow temporal window.

    Mathematical Formulation:
        For spike trains s_a[t] and s_b[t] with coincidence window W:

        c[t] = sum_{tau=-W}^{W} w[tau] * s_a[t] * s_b[t + tau]

        where w[tau] is a learnable kernel that weights different delays.

    The output approximates the probability that the two modalities are
    temporally aligned at each point in time.

    Attributes:
        window_size: Half-width of the coincidence detection window.
        projection_a: Linear projection for modality A spikes.
        projection_b: Linear projection for modality B spikes.
        coincidence_kernel: 1D convolution for windowed cross-correlation.
        detector_neuron: LIF neuron for thresholding coincidence signals.
    """

    def __init__(
        self,
        spike_dim: int = 128,
        num_coincidence_neurons: int = 64,
        window_size: int = 3,
        threshold: float = 0.5,
        decay: float = 0.8,
        surrogate_fn: str = "fast_sigmoid",
        slope: float = 25.0,
    ) -> None:
        """Initialize CoincidenceDetector.

        Args:
            spike_dim: Dimension of input spike trains from each modality.
            num_coincidence_neurons: Number of coincidence detector neurons.
            window_size: Half-width of the temporal coincidence window.
                A window_size of 3 means spikes within +/- 3 timesteps
                are considered coincident.
            threshold: Firing threshold for coincidence neurons.
            decay: Membrane decay for coincidence neurons.
            surrogate_fn: Surrogate gradient function.
            slope: Surrogate gradient slope.
        """
        super().__init__()
        self.window_size = window_size
        self.num_coincidence_neurons = num_coincidence_neurons
        full_window = 2 * window_size + 1

        # Project each modality's spikes to coincidence space
        self.projection_a = nn.Linear(spike_dim, num_coincidence_neurons)
        self.projection_b = nn.Linear(spike_dim, num_coincidence_neurons)

        # Learnable coincidence kernel (temporal weighting within window)
        # Initialized as a Gaussian-like shape centered at zero delay
        self.coincidence_kernel = nn.Conv1d(
            in_channels=num_coincidence_neurons,
            out_channels=num_coincidence_neurons,
            kernel_size=full_window,
            padding=window_size,
            groups=num_coincidence_neurons,  # Per-neuron independent kernels
            bias=False,
        )

        # Initialize kernel with Gaussian shape (strongest at zero delay)
        with torch.no_grad():
            t = torch.arange(full_window).float() - window_size
            gaussian = torch.exp(-0.5 * (t / max(window_size / 2, 1)) ** 2)
            gaussian = gaussian / gaussian.sum()
            for i in range(num_coincidence_neurons):
                self.coincidence_kernel.weight.data[i, 0, :] = gaussian

        # Coincidence detector neuron
        self.detector_neuron = LIFNeuron(
            threshold=threshold,
            decay=decay,
            reset_mode="subtract",
            surrogate_fn=surrogate_fn,
            slope=slope,
        )

        # Learnable interaction weights between modalities
        self.interaction_weight = nn.Parameter(torch.ones(num_coincidence_neurons))

    def forward(
        self,
        spikes_a: torch.Tensor,
        spikes_b: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Detect temporal coincidences between two spike trains.

        Args:
            spikes_a: Spike train from modality A [batch, timesteps, spike_dim].
            spikes_b: Spike train from modality B [batch, timesteps, spike_dim].

        Returns:
            Tuple of:
                coincidence_spikes: Spikes from coincidence neurons
                    [batch, timesteps, num_coincidence_neurons].
                coincidence_signal: Pre-spike coincidence strength
                    [batch, timesteps, num_coincidence_neurons].
        """
        batch_size, num_steps, _ = spikes_a.shape

        # Project to coincidence space
        proj_a = self.projection_a(spikes_a)  # [B, T, C]
        proj_b = self.projection_b(spikes_b)  # [B, T, C]

        # Element-wise product captures instantaneous coincidence
        raw_coincidence = proj_a * proj_b  # [B, T, C]

        # Apply temporal windowed kernel to allow for jitter
        # Conv1d expects [batch, channels, time]
        raw_t = raw_coincidence.permute(0, 2, 1)  # [B, C, T]
        windowed = self.coincidence_kernel(raw_t)  # [B, C, T]
        windowed = windowed.permute(0, 2, 1)  # [B, T, C]

        # Apply interaction weights
        coincidence_signal = windowed * self.interaction_weight.unsqueeze(0).unsqueeze(0)

        # Pass through LIF coincidence neurons
        coincidence_spikes_list = []
        membrane = torch.zeros(
            batch_size, self.num_coincidence_neurons, device=spikes_a.device
        )

        for t in range(num_steps):
            spike, membrane = self.detector_neuron(
                coincidence_signal[:, t, :], membrane
            )
            coincidence_spikes_list.append(spike)

        coincidence_spikes = torch.stack(coincidence_spikes_list, dim=1)

        return coincidence_spikes, coincidence_signal


# =============================================================================
# Lateral Inhibition Module
# =============================================================================

class LateralInhibition(nn.Module):
    """Lateral inhibition between coincidence neurons.

    Sharpens temporal selectivity by suppressing weakly-firing neurons
    when strongly-firing neurons are active, mimicking inhibitory
    interneuron circuits in the brain.

    Implements:
        output[i] = spike[i] - gamma * sum_{j != i} w_ij * spike[j]

    where gamma controls inhibition strength and w_ij are learnable.
    """

    def __init__(
        self,
        num_neurons: int,
        inhibition_strength: float = 0.1,
    ) -> None:
        """Initialize LateralInhibition.

        Args:
            num_neurons: Number of neurons subject to lateral inhibition.
            inhibition_strength: Base strength of inhibitory connections.
        """
        super().__init__()
        self.gamma = nn.Parameter(torch.tensor(inhibition_strength))

        # Inhibitory weight matrix (initialized to uniform)
        # Diagonal is masked to zero (no self-inhibition)
        w = torch.ones(num_neurons, num_neurons) / (num_neurons - 1)
        w.fill_diagonal_(0.0)
        self.inhibitory_weights = nn.Parameter(w)

    def forward(self, spikes: torch.Tensor) -> torch.Tensor:
        """Apply lateral inhibition to spike trains.

        Args:
            spikes: Input spike tensor [batch, timesteps, neurons].

        Returns:
            Inhibited spike tensor [batch, timesteps, neurons] (soft, may be non-binary).
        """
        # Mask diagonal (no self-inhibition)
        w = self.inhibitory_weights * (
            1.0 - torch.eye(
                self.inhibitory_weights.shape[0],
                device=spikes.device,
            )
        )

        # Compute inhibitory signal
        # spikes: [B, T, N], w: [N, N] -> inhibition: [B, T, N]
        inhibition = torch.matmul(spikes, w.T)

        # Subtract inhibition
        output = spikes - self.gamma * inhibition

        # ReLU to ensure non-negative (spikes can't be negative)
        return F.relu(output)


# =============================================================================
# Temporal Alignment Layer (Full Module)
# =============================================================================

class TemporalAlignmentLayer(nn.Module):
    """Complete temporal alignment layer for cross-modal spike synchrony detection.

    This is the central module of CMSAN. It takes spike trains from two (or more)
    modalities and produces an alignment score indicating whether the modalities
    are temporally synchronized.

    Pipeline:
        1. Coincidence detection: Detect temporal overlap between modality spikes
        2. Lateral inhibition (optional): Sharpen temporal selectivity
        3. Temporal readout: Aggregate coincidence spikes into alignment features
        4. Output: Alignment feature vector for downstream classification

    Readout Strategies:
        - "mean": Average spike rate across time (most common)
        - "max": Maximum activation across time
        - "last": Only the final timestep's membrane potential

    Attributes:
        coincidence_detector: Core coincidence detection module.
        lateral_inhibition: Optional lateral inhibition.
        readout_mode: Temporal aggregation strategy.
        output_projection: Final feature projection.
    """

    def __init__(
        self,
        spike_dim: int = 128,
        num_coincidence_neurons: int = 64,
        coincidence_window: int = 3,
        sync_threshold: float = 0.5,
        use_lateral_inhibition: bool = True,
        readout: Literal["mean", "max", "last"] = "mean",
        surrogate_fn: str = "fast_sigmoid",
        slope: float = 25.0,
    ) -> None:
        """Initialize TemporalAlignmentLayer.

        Args:
            spike_dim: Dimension of input spike trains from encoders.
            num_coincidence_neurons: Number of coincidence detector neurons.
            coincidence_window: Half-width of coincidence window in timesteps.
            sync_threshold: Threshold for coincidence neuron firing.
            use_lateral_inhibition: Whether to apply lateral inhibition.
            readout: Temporal readout strategy ('mean', 'max', 'last').
            surrogate_fn: Surrogate gradient function.
            slope: Surrogate gradient slope.
        """
        super().__init__()
        self.readout_mode = readout

        # Core coincidence detection
        self.coincidence_detector = CoincidenceDetector(
            spike_dim=spike_dim,
            num_coincidence_neurons=num_coincidence_neurons,
            window_size=coincidence_window,
            threshold=sync_threshold,
            decay=0.8,
            surrogate_fn=surrogate_fn,
            slope=slope,
        )

        # Optional lateral inhibition
        self.lateral_inhibition: Optional[LateralInhibition] = None
        if use_lateral_inhibition:
            self.lateral_inhibition = LateralInhibition(
                num_neurons=num_coincidence_neurons,
                inhibition_strength=0.1,
            )

        # Layer normalization on coincidence output
        self.layer_norm = nn.LayerNorm(num_coincidence_neurons)

        # Output projection
        self.output_projection = nn.Linear(
            num_coincidence_neurons, num_coincidence_neurons
        )

    def forward(
        self,
        spikes_a: torch.Tensor,
        spikes_b: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute alignment features from two modality spike trains.

        Args:
            spikes_a: Spike train from modality A [batch, timesteps, spike_dim].
            spikes_b: Spike train from modality B [batch, timesteps, spike_dim].

        Returns:
            Dictionary with:
                'alignment_features': Alignment feature vector [batch, num_coincidence_neurons].
                'coincidence_spikes': Raw coincidence spike trains [batch, T, C].
                'coincidence_signal': Pre-threshold coincidence signal [batch, T, C].
        """
        # Step 1: Coincidence detection
        coincidence_spikes, coincidence_signal = self.coincidence_detector(
            spikes_a, spikes_b
        )

        # Step 2: Apply lateral inhibition
        if self.lateral_inhibition is not None:
            coincidence_spikes = self.lateral_inhibition(coincidence_spikes)

        # Step 3: Temporal readout
        if self.readout_mode == "mean":
            alignment_features = coincidence_spikes.mean(dim=1)  # [B, C]
        elif self.readout_mode == "max":
            alignment_features = coincidence_spikes.max(dim=1).values  # [B, C]
        elif self.readout_mode == "last":
            alignment_features = coincidence_spikes[:, -1, :]  # [B, C]
        else:
            raise ValueError(f"Unknown readout mode: {self.readout_mode}")

        # Step 4: Normalize and project
        alignment_features = self.layer_norm(alignment_features)
        alignment_features = self.output_projection(alignment_features)

        return {
            "alignment_features": alignment_features,
            "coincidence_spikes": coincidence_spikes,
            "coincidence_signal": coincidence_signal,
        }
