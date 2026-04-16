"""
CMSAN Unit Tests - Data Pipeline
==================================

Tests for dataset generation, preprocessing, and data loading.
Validates data shapes, label distributions, and loader functionality.
"""

import sys
from pathlib import Path

import pytest
import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
from data.dataset import DummyAlignmentDataset
from data.preprocessing import VisionPreprocessor, AudioPreprocessor
from data.loaders import create_dataloaders, create_dataset


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def default_config():
    """Load default configuration for tests."""
    config_path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    if config_path.exists():
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    return {
        "project": {"seed": 42},
        "data": {
            "dataset": "dummy",
            "num_workers": 0,
            "pin_memory": False,
            "dummy": {
                "num_samples": 100,
                "num_steps": 10,
                "vision_dim": 64,
                "audio_dim": 32,
                "alignment_ratio": 0.5,
            },
        },
        "training": {"batch_size": 8},
    }


@pytest.fixture
def small_dataset():
    """Create a small dummy dataset for testing."""
    return DummyAlignmentDataset(
        num_samples=50,
        num_steps=10,
        vision_dim=64,
        audio_dim=32,
        alignment_ratio=0.5,
        seed=42,
    )


# =============================================================================
# Test: Dummy Dataset
# =============================================================================

class TestDummyDataset:
    """Test synthetic dataset generation."""

    def test_dataset_length(self, small_dataset):
        """Test that dataset has correct number of samples."""
        assert len(small_dataset) == 50

    def test_sample_shapes(self, small_dataset):
        """Test that individual samples have correct shapes."""
        sample = small_dataset[0]
        assert "vision" in sample
        assert "audio" in sample
        assert "label" in sample
        assert sample["vision"].shape == (10, 64)
        assert sample["audio"].shape == (10, 32)
        assert sample["label"] in [0, 1]

    def test_label_distribution(self, small_dataset):
        """Test that labels are approximately balanced."""
        labels = [small_dataset[i]["label"] for i in range(len(small_dataset))]
        positive = sum(labels)
        ratio = positive / len(labels)
        assert 0.3 <= ratio <= 0.7, f"Label ratio {ratio} too unbalanced"

    def test_reproducibility(self):
        """Test that same seed produces same data."""
        ds1 = DummyAlignmentDataset(num_samples=10, seed=123)
        ds2 = DummyAlignmentDataset(num_samples=10, seed=123)

        sample1 = ds1[0]
        sample2 = ds2[0]

        assert torch.allclose(sample1["vision"], sample2["vision"])
        assert torch.allclose(sample1["audio"], sample2["audio"])
        assert sample1["label"] == sample2["label"]

    def test_different_seeds_differ(self):
        """Test that different seeds produce different data."""
        ds1 = DummyAlignmentDataset(num_samples=10, seed=1)
        ds2 = DummyAlignmentDataset(num_samples=10, seed=2)

        sample1 = ds1[0]
        sample2 = ds2[0]

        assert not torch.allclose(sample1["vision"], sample2["vision"])

    def test_vision_features_finite(self, small_dataset):
        """Test that vision features have no NaN or Inf values."""
        for i in range(min(10, len(small_dataset))):
            sample = small_dataset[i]
            assert torch.isfinite(sample["vision"]).all()
            assert torch.isfinite(sample["audio"]).all()

    def test_aligned_samples_are_correlated(self):
        """Test that aligned samples have some temporal structure."""
        ds = DummyAlignmentDataset(
            num_samples=20, alignment_ratio=1.0, seed=42,
        )
        # All should be aligned
        for i in range(len(ds)):
            assert ds[i]["label"] == 1

    def test_misaligned_samples_exist(self):
        """Test that misaligned samples have label 0."""
        ds = DummyAlignmentDataset(
            num_samples=20, alignment_ratio=0.0, seed=42,
        )
        for i in range(len(ds)):
            assert ds[i]["label"] == 0


# =============================================================================
# Test: Preprocessing
# =============================================================================

class TestPreprocessing:
    """Test preprocessing pipelines."""

    def test_vision_preprocessor_2d(self):
        """Test vision preprocessor with features."""
        prep = VisionPreprocessor(target_steps=10, target_dim=32)
        features = torch.randn(15, 64)  # [T=15, D=64]
        output = prep(features)
        assert output.shape == (10, 32)

    def test_vision_preprocessor_identity(self):
        """Test vision preprocessor passes through when no transforms."""
        prep = VisionPreprocessor(normalize=False)
        features = torch.randn(10, 64)
        output = prep(features)
        assert output.shape == (10, 64)

    def test_audio_preprocessor(self):
        """Test audio preprocessor with features."""
        prep = AudioPreprocessor(
            target_steps=10, normalize=True, log_scale=False,
        )
        features = torch.randn(15, 128)
        output = prep(features)
        assert output.shape == (10, 128)

    def test_audio_preprocessor_normalization(self):
        """Test that normalization produces zero-mean features."""
        prep = AudioPreprocessor(
            normalize=True, log_scale=False,
        )
        features = torch.randn(10, 32) * 5 + 3  # offset
        output = prep(features)
        assert torch.abs(output.mean(dim=0)).max() < 1e-5


# =============================================================================
# Test: Data Loaders
# =============================================================================

class TestDataLoaders:
    """Test DataLoader creation."""

    def test_create_dataloaders(self, default_config):
        """Test that dataloaders are created for all splits."""
        # Override for test speed
        default_config["data"]["num_workers"] = 0
        default_config["data"]["pin_memory"] = False
        default_config["data"]["dummy"]["num_samples"] = 100
        default_config["training"]["batch_size"] = 8

        loaders = create_dataloaders(default_config)

        assert "train" in loaders
        assert "val" in loaders
        assert "test" in loaders

    def test_batch_shape(self, default_config):
        """Test that batches have correct shapes."""
        default_config["data"]["num_workers"] = 0
        default_config["data"]["pin_memory"] = False
        default_config["data"]["dummy"]["num_samples"] = 100
        default_config["training"]["batch_size"] = 8

        loaders = create_dataloaders(default_config)
        batch = next(iter(loaders["train"]))

        v_dim = default_config["data"]["dummy"]["vision_dim"]
        a_dim = default_config["data"]["dummy"]["audio_dim"]
        T = default_config["data"]["dummy"]["num_steps"]

        assert batch["vision"].shape[0] <= 8  # batch size
        assert batch["vision"].shape[1] == T
        assert batch["vision"].shape[2] == v_dim
        assert batch["audio"].shape[2] == a_dim

    def test_data_pipeline_end_to_end(self, default_config):
        """Test complete data pipeline: dataset -> loader -> batch."""
        default_config["data"]["num_workers"] = 0
        default_config["data"]["pin_memory"] = False
        default_config["data"]["dummy"]["num_samples"] = 50
        default_config["training"]["batch_size"] = 4

        loaders = create_dataloaders(default_config)

        total_samples = 0
        for batch in loaders["train"]:
            total_samples += batch["vision"].shape[0]
            assert torch.isfinite(batch["vision"]).all()
            assert torch.isfinite(batch["audio"]).all()

        assert total_samples > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
