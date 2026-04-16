"""
Full CMSAN Network Architecture
=================================

This module assembles the complete Cross-Modal Spike Alignment Network by
composing encoders, the alignment layer, and a classification head.

Two variants are provided:
    - CMSAN: Full model with temporal alignment (the proposed method)
    - CMSANBaseline: Ablation baseline without alignment (concatenation only)

Architecture (CMSAN):
    ┌─────────────┐     ┌──────────────┐     ┌──────────────────────┐
    │ Vision Input │──►  │VisionEncoder │──►  │                      │
    │  (features)  │     │ (rate coded) │     │  Temporal Alignment  │
    └─────────────┘     └──────────────┘     │       Layer          │──► Classifier ──► aligned/not
    ┌─────────────┐     ┌──────────────┐     │  (coincidence det.)  │
    │ Audio Input  │──►  │AudioEncoder  │──►  │                      │
    │  (features)  │     │(temporal cod)│     └──────────────────────┘
    └─────────────┘     └──────────────┘

    Optional text branch feeds into a multi-modal fusion before alignment.

Architecture (Baseline):
    Encoders ──► concatenate spike rates ──► MLP Classifier
    (No alignment layer — for ablation comparison)
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from models.encoders import AudioEncoder, TextEncoder, VisionEncoder
from models.alignment import TemporalAlignmentLayer


# =============================================================================
# Classification Head
# =============================================================================

class AlignmentClassifier(nn.Module):
    """Classification head for alignment prediction.

    Takes alignment features and produces binary classification
    (aligned vs. not aligned).

    Architecture:
        features -> LayerNorm -> Linear -> GELU -> Dropout -> Linear -> logits
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_classes: int = 2,
        dropout: float = 0.3,
    ) -> None:
        """Initialize AlignmentClassifier.

        Args:
            input_dim: Dimension of input features.
            hidden_dim: Hidden layer dimension.
            num_classes: Number of output classes.
            dropout: Dropout probability.
        """
        super().__init__()
        self.classifier = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input features [batch, input_dim].

        Returns:
            Logits [batch, num_classes].
        """
        return self.classifier(x)


# =============================================================================
# Full CMSAN Model
# =============================================================================

class CMSAN(nn.Module):
    """Cross-Modal Spike Alignment Network.

    The full CMSAN model that encodes multimodal inputs into spike trains
    and uses coincidence detection to determine temporal alignment.

    This is the proposed method: spike-timing-based alignment detection
    without attention mechanisms.

    Attributes:
        vision_encoder: Rate-coded spike encoder for visual features.
        audio_encoder: Temporally-coded spike encoder for audio features.
        text_encoder: Optional burst-coded spike encoder for text.
        alignment_layer: Temporal coincidence detection module.
        classifier: Binary alignment classifier.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize CMSAN from configuration dictionary.

        Args:
            config: Configuration dictionary. Expected structure:
                config['model']['encoders']['vision'] -> vision encoder params
                config['model']['encoders']['audio'] -> audio encoder params
                config['model']['encoders']['text'] -> text encoder params
                config['model']['alignment'] -> alignment layer params
                config['model']['classifier'] -> classifier params
                config['model']['neuron'] -> shared neuron params
        """
        super().__init__()

        model_cfg = config["model"]
        neuron_cfg = model_cfg["neuron"]
        enc_cfg = model_cfg["encoders"]
        align_cfg = model_cfg["alignment"]
        cls_cfg = model_cfg["classifier"]

        # Shared neuron parameters
        surrogate_fn = neuron_cfg["surrogate"]["function"]
        slope = neuron_cfg["surrogate"]["slope"]

        # --- Vision Encoder ---
        v_cfg = enc_cfg["vision"]
        self.vision_encoder = VisionEncoder(
            input_dim=v_cfg["input_dim"],
            hidden_dim=v_cfg["hidden_dim"],
            spike_dim=v_cfg["spike_dim"],
            num_steps=v_cfg["num_steps"],
            threshold=neuron_cfg["threshold"],
            decay=neuron_cfg["decay"],
            surrogate_fn=surrogate_fn,
            slope=slope,
        )

        # --- Audio Encoder ---
        a_cfg = enc_cfg["audio"]
        self.audio_encoder = AudioEncoder(
            input_dim=a_cfg["input_dim"],
            hidden_dim=a_cfg["hidden_dim"],
            spike_dim=a_cfg["spike_dim"],
            num_steps=a_cfg["num_steps"],
            threshold=neuron_cfg["threshold"],
            decay=neuron_cfg["decay"],
            surrogate_fn=surrogate_fn,
            slope=slope,
        )

        # --- Text Encoder (optional) ---
        t_cfg = enc_cfg["text"]
        self.use_text = t_cfg.get("enabled", False)
        self.text_encoder: Optional[TextEncoder] = None
        if self.use_text:
            self.text_encoder = TextEncoder(
                input_dim=t_cfg["input_dim"],
                hidden_dim=t_cfg["hidden_dim"],
                spike_dim=t_cfg["spike_dim"],
                num_steps=t_cfg["num_steps"],
                threshold=neuron_cfg["threshold"],
                decay=neuron_cfg["decay"],
                surrogate_fn=surrogate_fn,
                slope=slope,
            )
            # When text is used, we fuse text+vision before alignment
            self.text_vision_fusion = nn.Linear(
                v_cfg["spike_dim"] + t_cfg["spike_dim"],
                align_cfg["spike_dim"],
            )

        # --- Temporal Alignment Layer ---
        self.alignment_layer = TemporalAlignmentLayer(
            spike_dim=align_cfg["spike_dim"],
            num_coincidence_neurons=align_cfg["num_coincidence_neurons"],
            coincidence_window=align_cfg["coincidence_window"],
            sync_threshold=align_cfg["sync_threshold"],
            use_lateral_inhibition=align_cfg["use_lateral_inhibition"],
            readout=align_cfg["readout"],
            surrogate_fn=surrogate_fn,
            slope=slope,
        )

        # --- Classification Head ---
        self.classifier = AlignmentClassifier(
            input_dim=align_cfg["num_coincidence_neurons"],
            hidden_dim=cls_cfg["hidden_dim"],
            num_classes=cls_cfg["num_classes"],
            dropout=cls_cfg["dropout"],
        )

    def forward(
        self,
        vision_input: torch.Tensor,
        audio_input: torch.Tensor,
        text_input: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass through the full CMSAN model.

        Args:
            vision_input: Visual features [batch, vision_dim] or
                         [batch, timesteps, vision_dim].
            audio_input: Audio features [batch, audio_dim] or
                        [batch, timesteps, audio_dim].
            text_input: Optional text embeddings [batch, text_dim] or
                       [batch, seq_len, text_dim].

        Returns:
            Dictionary containing:
                'logits': Classification logits [batch, num_classes].
                'alignment_features': Features from alignment layer [batch, C].
                'coincidence_spikes': Coincidence spike trains [batch, T, C].
                'coincidence_signal': Pre-threshold coincidence [batch, T, C].
                'vision_spikes': Vision encoder spike trains [batch, T, D].
                'audio_spikes': Audio encoder spike trains [batch, T, D].
                'text_spikes': Text encoder spike trains (if text enabled).
        """
        # Encode modalities into spike trains
        vision_spikes = self.vision_encoder(vision_input)
        audio_spikes = self.audio_encoder(audio_input)

        output = {
            "vision_spikes": vision_spikes,
            "audio_spikes": audio_spikes,
        }

        # Optional text modality fusion
        if self.use_text and text_input is not None and self.text_encoder is not None:
            text_spikes = self.text_encoder(text_input)
            output["text_spikes"] = text_spikes

            # Fuse text + vision spike trains
            fused = torch.cat([vision_spikes, text_spikes], dim=-1)
            batch, T, _ = fused.shape
            fused = self.text_vision_fusion(fused.reshape(-1, fused.shape[-1]))
            vision_spikes = fused.reshape(batch, T, -1)

        # Temporal alignment detection
        alignment_output = self.alignment_layer(vision_spikes, audio_spikes)

        output.update({
            "alignment_features": alignment_output["alignment_features"],
            "coincidence_spikes": alignment_output["coincidence_spikes"],
            "coincidence_signal": alignment_output["coincidence_signal"],
        })

        # Classification
        logits = self.classifier(alignment_output["alignment_features"])
        output["logits"] = logits

        return output

    def get_spike_statistics(
        self, output: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        """Compute spike activity statistics from a forward pass.

        Useful for monitoring network health (dead neurons, over-firing, etc.).

        Args:
            output: Output dictionary from forward().

        Returns:
            Dictionary of spike statistics.
        """
        stats = {}

        for key in ["vision_spikes", "audio_spikes", "coincidence_spikes"]:
            if key in output:
                spikes = output[key]
                stats[f"{key}_rate"] = spikes.mean().item()
                stats[f"{key}_active_frac"] = (
                    (spikes.sum(dim=1) > 0).float().mean().item()
                )

        if "text_spikes" in output:
            spikes = output["text_spikes"]
            stats["text_spikes_rate"] = spikes.mean().item()

        return stats


# =============================================================================
# Baseline Model (No Alignment Layer)
# =============================================================================

class CMSANBaseline(nn.Module):
    """Baseline model WITHOUT temporal alignment layer.

    This ablation baseline replaces the coincidence detection mechanism
    with simple concatenation of mean spike rates from each modality,
    followed by an MLP classifier.

    Used to demonstrate the value of the temporal alignment approach.

    Architecture:
        Encoders -> mean(spikes, dim=time) -> concatenate -> MLP -> logits
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize baseline model from config.

        Args:
            config: Same configuration format as CMSAN.
        """
        super().__init__()

        model_cfg = config["model"]
        neuron_cfg = model_cfg["neuron"]
        enc_cfg = model_cfg["encoders"]
        cls_cfg = model_cfg["classifier"]

        surrogate_fn = neuron_cfg["surrogate"]["function"]
        slope = neuron_cfg["surrogate"]["slope"]

        # --- Encoders (same as CMSAN) ---
        v_cfg = enc_cfg["vision"]
        self.vision_encoder = VisionEncoder(
            input_dim=v_cfg["input_dim"],
            hidden_dim=v_cfg["hidden_dim"],
            spike_dim=v_cfg["spike_dim"],
            num_steps=v_cfg["num_steps"],
            threshold=neuron_cfg["threshold"],
            decay=neuron_cfg["decay"],
            surrogate_fn=surrogate_fn,
            slope=slope,
        )

        a_cfg = enc_cfg["audio"]
        self.audio_encoder = AudioEncoder(
            input_dim=a_cfg["input_dim"],
            hidden_dim=a_cfg["hidden_dim"],
            spike_dim=a_cfg["spike_dim"],
            num_steps=a_cfg["num_steps"],
            threshold=neuron_cfg["threshold"],
            decay=neuron_cfg["decay"],
            surrogate_fn=surrogate_fn,
            slope=slope,
        )

        # --- Simple MLP instead of alignment ---
        concat_dim = v_cfg["spike_dim"] + a_cfg["spike_dim"]
        self.classifier = nn.Sequential(
            nn.LayerNorm(concat_dim),
            nn.Linear(concat_dim, cls_cfg["hidden_dim"]),
            nn.GELU(),
            nn.Dropout(p=cls_cfg["dropout"]),
            nn.Linear(cls_cfg["hidden_dim"], cls_cfg["num_classes"]),
        )

    def forward(
        self,
        vision_input: torch.Tensor,
        audio_input: torch.Tensor,
        text_input: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass through the baseline model.

        Args:
            vision_input: Visual features [batch, vision_dim].
            audio_input: Audio features [batch, audio_dim].
            text_input: Ignored (baseline does not use text).

        Returns:
            Dictionary containing:
                'logits': Classification logits [batch, num_classes].
                'vision_spikes': Vision spike trains [batch, T, D].
                'audio_spikes': Audio spike trains [batch, T, D].
        """
        vision_spikes = self.vision_encoder(vision_input)
        audio_spikes = self.audio_encoder(audio_input)

        # Simple temporal averaging (no alignment)
        vision_rate = vision_spikes.mean(dim=1)  # [B, D]
        audio_rate = audio_spikes.mean(dim=1)    # [B, D]

        # Concatenate and classify
        combined = torch.cat([vision_rate, audio_rate], dim=-1)
        logits = self.classifier(combined)

        return {
            "logits": logits,
            "vision_spikes": vision_spikes,
            "audio_spikes": audio_spikes,
        }
