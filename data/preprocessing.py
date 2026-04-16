"""
Preprocessing Pipeline
=======================

Feature extraction and preprocessing utilities for vision and audio modalities.

These preprocessors normalize, resize, and transform raw features into a
consistent format suitable for the spike encoders.

For real datasets, these can also serve as feature extractors when applied
to raw video frames or audio waveforms.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Vision Preprocessor
# =============================================================================

class VisionPreprocessor:
    """Preprocessing pipeline for visual features.

    Supports:
        - Resizing spatial dimensions (if applicable)
        - Channel normalization (ImageNet statistics)
        - Temporal resampling to a fixed number of timesteps
        - Feature dimension padding/truncation

    Attributes:
        target_size: Target spatial dimensions (H, W) for resizing.
        normalize: Whether to apply channel normalization.
        mean: Normalization mean values.
        std: Normalization standard deviation values.
        target_steps: Number of temporal steps to resample to.
    """

    def __init__(
        self,
        target_size: Optional[Tuple[int, int]] = None,
        normalize: bool = True,
        mean: Optional[List[float]] = None,
        std: Optional[List[float]] = None,
        target_steps: Optional[int] = None,
        target_dim: Optional[int] = None,
    ) -> None:
        """Initialize VisionPreprocessor.

        Args:
            target_size: Resize to (H, W). None to skip.
            normalize: Whether to normalize features.
            mean: Per-channel mean for normalization.
            std: Per-channel std for normalization.
            target_steps: Resample temporal dimension to this length.
            target_dim: Pad or truncate feature dimension.
        """
        self.target_size = target_size
        self.normalize = normalize
        self.mean = torch.tensor(mean or [0.485, 0.456, 0.406])
        self.std = torch.tensor(std or [0.229, 0.224, 0.225])
        self.target_steps = target_steps
        self.target_dim = target_dim

    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        """Apply preprocessing to vision features.

        Args:
            features: Input tensor. Supported shapes:
                - [T, D]: Temporal sequence of feature vectors
                - [C, H, W]: Single image (spatial)
                - [T, C, H, W]: Video (temporal + spatial)

        Returns:
            Preprocessed tensor, typically [T, D] or [D].
        """
        if features.dim() == 4:
            # Video: [T, C, H, W]
            features = self._process_video(features)
        elif features.dim() == 3:
            # Single image: [C, H, W]
            features = self._process_image(features)
        elif features.dim() == 2:
            # Pre-extracted features: [T, D]
            features = self._process_features(features)

        return features

    def _process_image(self, img: torch.Tensor) -> torch.Tensor:
        """Process a single image tensor [C, H, W] -> [D]."""
        if self.target_size is not None:
            img = F.interpolate(
                img.unsqueeze(0), size=self.target_size,
                mode="bilinear", align_corners=False,
            ).squeeze(0)

        if self.normalize:
            mean = self.mean.to(img.device).view(-1, 1, 1)
            std = self.std.to(img.device).view(-1, 1, 1)
            img = (img - mean) / (std + 1e-8)

        # Flatten spatial dimensions
        return img.flatten()

    def _process_video(self, video: torch.Tensor) -> torch.Tensor:
        """Process video tensor [T, C, H, W] -> [T, D]."""
        frames = []
        for t in range(video.shape[0]):
            frames.append(self._process_image(video[t]))
        features = torch.stack(frames, dim=0)
        return self._process_features(features)

    def _process_features(self, features: torch.Tensor) -> torch.Tensor:
        """Process pre-extracted features [T, D] -> [T', D']."""
        # Temporal resampling
        if self.target_steps is not None and features.shape[0] != self.target_steps:
            features = features.unsqueeze(0).permute(0, 2, 1)  # [1, D, T]
            features = F.interpolate(
                features, size=self.target_steps,
                mode="linear", align_corners=False,
            )
            features = features.permute(0, 2, 1).squeeze(0)  # [T', D]

        # Feature dimension adjustment
        if self.target_dim is not None:
            D = features.shape[-1]
            if D < self.target_dim:
                # Pad with zeros
                pad = torch.zeros(
                    *features.shape[:-1], self.target_dim - D,
                    device=features.device,
                )
                features = torch.cat([features, pad], dim=-1)
            elif D > self.target_dim:
                # Truncate
                features = features[..., :self.target_dim]

        return features


# =============================================================================
# Audio Preprocessor
# =============================================================================

class AudioPreprocessor:
    """Preprocessing pipeline for audio features.

    Supports:
        - Mel spectrogram computation (from raw waveform)
        - Log-scale transformation
        - Temporal resampling to fixed timesteps
        - Feature normalization

    Note: For mel spectrogram extraction from raw waveforms, torchaudio
    is required. Pre-extracted mel features can be used without it.

    Attributes:
        sample_rate: Audio sample rate for mel computation.
        n_mels: Number of mel frequency bins.
        n_fft: FFT window size.
        hop_length: FFT hop length.
        target_steps: Number of temporal steps to resample to.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 128,
        n_fft: int = 1024,
        hop_length: int = 512,
        target_steps: Optional[int] = None,
        log_scale: bool = True,
        normalize: bool = True,
    ) -> None:
        """Initialize AudioPreprocessor.

        Args:
            sample_rate: Audio sample rate in Hz.
            n_mels: Number of mel frequency bins.
            n_fft: FFT window size.
            hop_length: Hop length for FFT.
            target_steps: Resample temporal dimension to this length.
            log_scale: Whether to apply log transformation.
            normalize: Whether to normalize to zero mean, unit variance.
        """
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.target_steps = target_steps
        self.log_scale = log_scale
        self.normalize = normalize

        # Try to initialize mel transform (requires torchaudio)
        self._mel_transform = None
        try:
            import torchaudio.transforms as T
            self._mel_transform = T.MelSpectrogram(
                sample_rate=sample_rate,
                n_mels=n_mels,
                n_fft=n_fft,
                hop_length=hop_length,
            )
        except ImportError:
            pass  # Will only work with pre-extracted features

    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        """Apply preprocessing to audio features.

        Args:
            features: Input tensor. Supported shapes:
                - [samples]: Raw waveform (requires torchaudio)
                - [T, D]: Pre-extracted temporal features (e.g., mel frames)
                - [D]: Single feature vector

        Returns:
            Preprocessed tensor, typically [T, D].
        """
        if features.dim() == 1:
            # Raw waveform -> mel spectrogram
            features = self._waveform_to_mel(features)
        elif features.dim() == 2:
            # Pre-extracted features
            features = self._process_features(features)

        return features

    def _waveform_to_mel(self, waveform: torch.Tensor) -> torch.Tensor:
        """Convert raw waveform to mel spectrogram features.

        Args:
            waveform: Audio waveform [samples].

        Returns:
            Mel features [T, n_mels].
        """
        if self._mel_transform is None:
            raise RuntimeError(
                "torchaudio is required for waveform processing. "
                "Install it or provide pre-extracted mel features."
            )

        # Compute mel spectrogram: [n_mels, T]
        mel = self._mel_transform(waveform)

        if self.log_scale:
            mel = torch.log(mel + 1e-8)

        # Transpose to [T, n_mels]
        mel = mel.T

        return self._process_features(mel)

    def _process_features(self, features: torch.Tensor) -> torch.Tensor:
        """Process pre-extracted audio features [T, D] -> [T', D]."""
        if self.log_scale and features.min() >= 0:
            features = torch.log(features + 1e-8)

        if self.normalize:
            mean = features.mean(dim=0, keepdim=True)
            std = features.std(dim=0, keepdim=True) + 1e-8
            features = (features - mean) / std

        # Temporal resampling
        if self.target_steps is not None and features.shape[0] != self.target_steps:
            features = features.unsqueeze(0).permute(0, 2, 1)  # [1, D, T]
            features = F.interpolate(
                features, size=self.target_steps,
                mode="linear", align_corners=False,
            )
            features = features.permute(0, 2, 1).squeeze(0)  # [T', D]

        return features


def build_preprocessors(
    config: Dict[str, Any],
) -> Tuple[Optional[VisionPreprocessor], Optional[AudioPreprocessor]]:
    """Build preprocessors from configuration.

    Args:
        config: Configuration dictionary with 'data.preprocessing' section.

    Returns:
        Tuple of (vision_preprocessor, audio_preprocessor).
    """
    prep_cfg = config.get("data", {}).get("preprocessing", {})

    vision_prep = None
    if "vision" in prep_cfg:
        v_cfg = prep_cfg["vision"]
        vision_prep = VisionPreprocessor(
            target_size=tuple(v_cfg.get("resize", [224, 224])),
            normalize=v_cfg.get("normalize", True),
            mean=v_cfg.get("mean"),
            std=v_cfg.get("std"),
        )

    audio_prep = None
    if "audio" in prep_cfg:
        a_cfg = prep_cfg["audio"]
        audio_prep = AudioPreprocessor(
            sample_rate=a_cfg.get("sample_rate", 16000),
            n_mels=a_cfg.get("n_mels", 128),
            n_fft=a_cfg.get("n_fft", 1024),
            hop_length=a_cfg.get("hop_length", 512),
        )

    return vision_prep, audio_prep
