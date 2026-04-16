"""
Loss Functions for Alignment Training
=======================================

This module implements loss functions tailored for spike-based
cross-modal alignment training.

Loss Components:
    - AlignmentLoss: Primary alignment classification loss with spike
      activity regularization.
    - SpikeRegularizationLoss: Encourages healthy spike activity levels
      (prevents dead neurons or epileptic firing).
    - TemporalConsistencyLoss: Penalizes temporally inconsistent
      coincidence patterns.
    - CombinedLoss: Weighted combination of multiple loss terms.

Design Philosophy:
    Standard cross-entropy alone is insufficient for SNNs. We add
    regularization to maintain biologically plausible spike rates
    and ensure the coincidence detection mechanism is actually
    learning temporal structure rather than shortcuts.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Spike Activity Regularization
# =============================================================================

class SpikeRegularizationLoss(nn.Module):
    """Regularize spike activity to maintain healthy firing rates.

    Penalizes deviations from a target firing rate. This prevents:
        - Dead neurons (rate → 0): No gradient signal, wasted capacity.
        - Over-firing (rate → 1): Loss of temporal coding, high energy.

    Loss = MSE(mean_spike_rate, target_rate) for each spike train.

    Attributes:
        target_rate: Desired mean firing rate (typically 0.1 - 0.3).
    """

    def __init__(self, target_rate: float = 0.2) -> None:
        """Initialize SpikeRegularizationLoss.

        Args:
            target_rate: Target mean firing rate for neurons.
        """
        super().__init__()
        self.target_rate = target_rate

    def forward(self, spike_trains: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute spike regularization loss.

        Args:
            spike_trains: Dictionary mapping names to spike tensors
                         [batch, timesteps, neurons].

        Returns:
            Scalar regularization loss.
        """
        total_loss = torch.tensor(0.0, device=next(iter(spike_trains.values())).device)

        for name, spikes in spike_trains.items():
            mean_rate = spikes.mean()
            total_loss = total_loss + F.mse_loss(
                mean_rate,
                torch.tensor(self.target_rate, device=spikes.device),
            )

        return total_loss / max(len(spike_trains), 1)


# =============================================================================
# Temporal Consistency Loss
# =============================================================================

class TemporalConsistencyLoss(nn.Module):
    """Encourage temporally smooth coincidence signals.

    Penalizes rapid, random fluctuations in coincidence neuron activity.
    True alignment should produce sustained coincidence (not noise-driven
    random spikes), while true misalignment should have consistently
    low coincidence.

    Loss = variance of coincidence signal along time dimension.

    This acts as a soft inductive bias toward coherent temporal patterns.
    """

    def forward(self, coincidence_signal: torch.Tensor) -> torch.Tensor:
        """Compute temporal consistency loss.

        Args:
            coincidence_signal: Coincidence activity [batch, timesteps, neurons].

        Returns:
            Scalar temporal consistency loss.
        """
        # Compute temporal difference (first-order derivative)
        temporal_diff = coincidence_signal[:, 1:, :] - coincidence_signal[:, :-1, :]

        # Penalize large temporal fluctuations
        return temporal_diff.pow(2).mean()


# =============================================================================
# Alignment Loss (Primary Task Loss)
# =============================================================================

class AlignmentLoss(nn.Module):
    """Primary loss for cross-modal alignment detection.

    Combines classification loss with spike regularization and
    temporal consistency penalties.

    Total Loss = CE(logits, labels) + λ_spike * spike_reg + λ_temporal * temporal_consistency

    Attributes:
        ce_loss: Cross-entropy loss for binary classification.
        spike_reg: Spike activity regularization.
        temporal_loss: Temporal consistency regularization.
        spike_weight: Weight for spike regularization term.
        temporal_weight: Weight for temporal consistency term.
    """

    def __init__(
        self,
        spike_weight: float = 0.01,
        temporal_weight: float = 0.1,
        target_spike_rate: float = 0.2,
        label_smoothing: float = 0.05,
    ) -> None:
        """Initialize AlignmentLoss.

        Args:
            spike_weight: Weight for spike regularization (λ_spike).
            temporal_weight: Weight for temporal consistency (λ_temporal).
            target_spike_rate: Target firing rate for regularization.
            label_smoothing: Label smoothing factor for cross-entropy.
        """
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.spike_reg = SpikeRegularizationLoss(target_rate=target_spike_rate)
        self.temporal_loss = TemporalConsistencyLoss()
        self.spike_weight = spike_weight
        self.temporal_weight = temporal_weight

    def forward(
        self,
        model_output: Dict[str, torch.Tensor],
        labels: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute alignment loss.

        Args:
            model_output: Dictionary from CMSAN forward pass containing:
                'logits': Classification logits [batch, num_classes].
                'vision_spikes': Vision spike trains [batch, T, D].
                'audio_spikes': Audio spike trains [batch, T, D].
                'coincidence_signal': Coincidence signal [batch, T, C].
            labels: Ground truth labels [batch].

        Returns:
            Dictionary with loss components:
                'total': Total weighted loss (scalar).
                'classification': Cross-entropy loss (scalar).
                'spike_reg': Spike regularization loss (scalar).
                'temporal': Temporal consistency loss (scalar).
        """
        # Classification loss
        cls_loss = self.ce_loss(model_output["logits"], labels)

        # Spike regularization
        spike_trains = {}
        for key in ["vision_spikes", "audio_spikes", "text_spikes"]:
            if key in model_output:
                spike_trains[key] = model_output[key]
        if "coincidence_spikes" in model_output:
            spike_trains["coincidence_spikes"] = model_output["coincidence_spikes"]

        spike_loss = self.spike_reg(spike_trains) if spike_trains else torch.tensor(0.0)

        # Temporal consistency
        temporal_loss = torch.tensor(0.0, device=labels.device)
        if "coincidence_signal" in model_output:
            temporal_loss = self.temporal_loss(model_output["coincidence_signal"])

        # Total loss
        total = (
            cls_loss
            + self.spike_weight * spike_loss
            + self.temporal_weight * temporal_loss
        )

        return {
            "total": total,
            "classification": cls_loss.detach(),
            "spike_reg": spike_loss.detach() if isinstance(spike_loss, torch.Tensor) else spike_loss,
            "temporal": temporal_loss.detach(),
        }


# =============================================================================
# Combined Loss (Flexible Composition)
# =============================================================================

class CombinedLoss(nn.Module):
    """Flexible combination of multiple loss terms.

    Allows adding custom loss components beyond the standard
    AlignmentLoss, useful for STDP-inspired auxiliary losses.
    """

    def __init__(self) -> None:
        """Initialize CombinedLoss."""
        super().__init__()
        self.losses: Dict[str, nn.Module] = {}
        self.weights: Dict[str, float] = {}

    def add_loss(self, name: str, loss_fn: nn.Module, weight: float = 1.0) -> None:
        """Add a loss component.

        Args:
            name: Name identifier for the loss.
            loss_fn: Loss function module.
            weight: Weight multiplier for this loss.
        """
        self.losses[name] = loss_fn
        self.weights[name] = weight

    def forward(
        self,
        model_output: Dict[str, torch.Tensor],
        labels: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute combined loss.

        Args:
            model_output: Model output dictionary.
            labels: Ground truth labels.

        Returns:
            Dictionary with individual and total losses.
        """
        total = torch.tensor(0.0, device=labels.device)
        loss_dict: Dict[str, torch.Tensor] = {}

        for name, loss_fn in self.losses.items():
            if hasattr(loss_fn, "forward") and isinstance(loss_fn, AlignmentLoss):
                result = loss_fn(model_output, labels)
                loss_dict.update(
                    {f"{name}_{k}": v for k, v in result.items() if k != "total"}
                )
                total = total + self.weights[name] * result["total"]
            else:
                loss_val = loss_fn(model_output, labels)
                loss_dict[name] = loss_val.detach()
                total = total + self.weights[name] * loss_val

        loss_dict["total"] = total
        return loss_dict


def build_loss(config: Dict[str, Any]) -> nn.Module:
    """Build loss function from configuration.

    Args:
        config: Configuration dictionary with 'training.loss' section.

    Returns:
        Loss function module.
    """
    loss_cfg = config.get("training", {}).get("loss", {})
    loss_type = loss_cfg.get("type", "alignment")

    if loss_type == "alignment":
        return AlignmentLoss(
            spike_weight=loss_cfg.get("spike_regularization", 0.01),
            temporal_weight=loss_cfg.get("temporal_weight", 0.1),
        )
    elif loss_type == "cross_entropy":
        return AlignmentLoss(spike_weight=0.0, temporal_weight=0.0)
    elif loss_type == "combined":
        combined = CombinedLoss()
        combined.add_loss("alignment", AlignmentLoss(
            spike_weight=loss_cfg.get("spike_regularization", 0.01),
            temporal_weight=loss_cfg.get("temporal_weight", 0.1),
        ))
        return combined
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
