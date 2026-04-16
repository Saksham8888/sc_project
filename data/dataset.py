"""
Dataset Implementations
========================

This module provides dataset classes for cross-modal alignment experiments.

Datasets:
    - DummyAlignmentDataset: Synthetic data for development and testing.
      Generates pairs of (vision, audio) features with known alignment labels.
    - AudioVisualSyncDataset: Loader for real audio-visual sync datasets
      (e.g., LRS2, VoxCeleb) stored on disk.

The dummy dataset generates aligned pairs where vision and audio features
share temporal structure, and misaligned pairs where audio is randomly
shifted or replaced.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from data.preprocessing import AudioPreprocessor, VisionPreprocessor


# =============================================================================
# Dummy Dataset (Synthetic)
# =============================================================================

class DummyAlignmentDataset(Dataset):
    """Synthetic dataset for testing cross-modal alignment.

    Generates pairs of (vision_features, audio_features) with binary labels:
        - Label 1 (aligned): Both modalities share correlated temporal patterns.
        - Label 0 (misaligned): Audio features are randomly shifted or noised.

    The synthetic generation process:
        1. Sample a shared latent temporal signal z(t).
        2. Vision features: project z(t) through a random matrix + noise.
        3. Audio features (aligned): project z(t) through another matrix + noise.
        4. Audio features (misaligned): randomly shift z(t) or replace with noise.

    This ensures the alignment layer must detect temporal correlation, not
    just feature similarity.

    Attributes:
        data: Pre-generated list of (vision, audio, label) tuples.
    """

    def __init__(
        self,
        num_samples: int = 1000,
        num_steps: int = 20,
        vision_dim: int = 512,
        audio_dim: int = 128,
        alignment_ratio: float = 0.5,
        seed: int = 42,
        latent_dim: int = 32,
        noise_level: float = 0.3,
    ) -> None:
        """Initialize DummyAlignmentDataset.

        Args:
            num_samples: Total number of samples to generate.
            num_steps: Number of temporal steps per sample.
            vision_dim: Dimension of vision features per timestep.
            audio_dim: Dimension of audio features per timestep.
            alignment_ratio: Fraction of samples that are aligned (label=1).
            seed: Random seed for reproducibility.
            latent_dim: Dimension of the shared latent signal.
            noise_level: Standard deviation of additive noise.
        """
        super().__init__()
        self.num_samples = num_samples
        self.num_steps = num_steps
        self.vision_dim = vision_dim
        self.audio_dim = audio_dim

        rng = np.random.RandomState(seed)

        # Random projection matrices (fixed per dataset instance)
        vision_proj = rng.randn(latent_dim, vision_dim).astype(np.float32) * 0.1
        audio_proj = rng.randn(latent_dim, audio_dim).astype(np.float32) * 0.1

        self.data: List[Tuple[torch.Tensor, torch.Tensor, int]] = []

        num_aligned = int(num_samples * alignment_ratio)

        for i in range(num_samples):
            # Generate shared latent temporal signal
            # Use a mix of sinusoids for structured temporal patterns
            freqs = rng.uniform(0.5, 3.0, size=(latent_dim,))
            phases = rng.uniform(0, 2 * np.pi, size=(latent_dim,))
            t = np.linspace(0, 2 * np.pi, num_steps)

            latent = np.zeros((num_steps, latent_dim), dtype=np.float32)
            for d in range(latent_dim):
                latent[:, d] = np.sin(freqs[d] * t + phases[d])

            # Vision features from latent
            vision = (latent @ vision_proj).astype(np.float32)
            vision += rng.randn(*vision.shape).astype(np.float32) * noise_level

            if i < num_aligned:
                # ALIGNED: audio from the same latent
                audio = (latent @ audio_proj).astype(np.float32)
                audio += rng.randn(*audio.shape).astype(np.float32) * noise_level
                label = 1
            else:
                # MISALIGNED: shift or randomize audio
                if rng.rand() > 0.5:
                    # Temporal shift
                    shift = rng.randint(3, max(4, num_steps // 2))
                    shifted_latent = np.roll(latent, shift, axis=0)
                    audio = (shifted_latent @ audio_proj).astype(np.float32)
                    audio += rng.randn(*audio.shape).astype(np.float32) * noise_level
                else:
                    # Random replacement
                    random_latent = np.zeros((num_steps, latent_dim), dtype=np.float32)
                    new_freqs = rng.uniform(0.5, 3.0, size=(latent_dim,))
                    new_phases = rng.uniform(0, 2 * np.pi, size=(latent_dim,))
                    for d in range(latent_dim):
                        random_latent[:, d] = np.sin(
                            new_freqs[d] * t + new_phases[d]
                        )
                    audio = (random_latent @ audio_proj).astype(np.float32)
                    audio += rng.randn(*audio.shape).astype(np.float32) * noise_level
                label = 0

            self.data.append((
                torch.from_numpy(vision),
                torch.from_numpy(audio),
                label,
            ))

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a single sample.

        Args:
            idx: Sample index.

        Returns:
            Dictionary with keys:
                'vision': Vision features [num_steps, vision_dim].
                'audio': Audio features [num_steps, audio_dim].
                'label': Alignment label (0 or 1).
        """
        vision, audio, label = self.data[idx]
        return {
            "vision": vision,
            "audio": audio,
            "label": label,
        }


# =============================================================================
# Real Audio-Visual Sync Dataset
# =============================================================================

class AudioVisualSyncDataset(Dataset):
    """Dataset for real audio-visual synchronization data.

    Expects a directory structure like:
        data_dir/
            train/ (or val/, test/)
                aligned/
                    sample_000/
                        video_features.npy   (or .pt)
                        audio_features.npy
                    sample_001/
                        ...
                misaligned/
                    sample_000/
                        ...

    Features should be pre-extracted (e.g., using a pretrained CNN for video
    and mel spectrogram for audio). See preprocessing.py for extraction tools.

    Attributes:
        samples: List of (vision_path, audio_path, label) tuples.
        vision_preprocessor: Optional vision feature preprocessor.
        audio_preprocessor: Optional audio feature preprocessor.
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        vision_preprocessor: Optional[VisionPreprocessor] = None,
        audio_preprocessor: Optional[AudioPreprocessor] = None,
        max_samples: Optional[int] = None,
    ) -> None:
        """Initialize AudioVisualSyncDataset.

        Args:
            data_dir: Root data directory.
            split: Dataset split ('train', 'val', 'test').
            vision_preprocessor: Optional preprocessor for vision features.
            audio_preprocessor: Optional preprocessor for audio features.
            max_samples: Maximum number of samples to load (for debugging).
        """
        super().__init__()
        self.vision_preprocessor = vision_preprocessor
        self.audio_preprocessor = audio_preprocessor

        split_dir = Path(data_dir) / split
        self.samples: List[Tuple[Path, Path, int]] = []

        for label_name, label_val in [("aligned", 1), ("misaligned", 0)]:
            class_dir = split_dir / label_name
            if not class_dir.exists():
                continue

            for sample_dir in sorted(class_dir.iterdir()):
                if not sample_dir.is_dir():
                    continue

                # Look for feature files
                vision_file = self._find_feature_file(sample_dir, "video")
                audio_file = self._find_feature_file(sample_dir, "audio")

                if vision_file is not None and audio_file is not None:
                    self.samples.append((vision_file, audio_file, label_val))

        # Optionally limit samples
        if max_samples is not None:
            self.samples = self.samples[:max_samples]

    @staticmethod
    def _find_feature_file(
        directory: Path, prefix: str
    ) -> Optional[Path]:
        """Find a feature file in a directory by prefix.

        Args:
            directory: Directory to search.
            prefix: Filename prefix (e.g., 'video', 'audio').

        Returns:
            Path to the feature file, or None if not found.
        """
        for ext in [".npy", ".pt", ".npz"]:
            candidate = directory / f"{prefix}_features{ext}"
            if candidate.exists():
                return candidate
        # Also check without '_features' suffix
        for ext in [".npy", ".pt", ".npz"]:
            candidate = directory / f"{prefix}{ext}"
            if candidate.exists():
                return candidate
        return None

    def _load_features(self, path: Path) -> torch.Tensor:
        """Load feature tensor from a file.

        Args:
            path: Path to feature file (.npy, .pt, or .npz).

        Returns:
            Feature tensor.
        """
        if path.suffix == ".npy":
            return torch.from_numpy(np.load(str(path))).float()
        elif path.suffix == ".pt":
            return torch.load(str(path), map_location="cpu").float()
        elif path.suffix == ".npz":
            data = np.load(str(path))
            key = list(data.keys())[0]
            return torch.from_numpy(data[key]).float()
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a single sample.

        Args:
            idx: Sample index.

        Returns:
            Dictionary with keys:
                'vision': Vision features tensor.
                'audio': Audio features tensor.
                'label': Alignment label (0 or 1).
        """
        vision_path, audio_path, label = self.samples[idx]

        vision = self._load_features(vision_path)
        audio = self._load_features(audio_path)

        # Apply preprocessing if available
        if self.vision_preprocessor is not None:
            vision = self.vision_preprocessor(vision)
        if self.audio_preprocessor is not None:
            audio = self.audio_preprocessor(audio)

        return {
            "vision": vision,
            "audio": audio,
            "label": label,
        }
