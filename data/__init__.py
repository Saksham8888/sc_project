"""
CMSAN Data Package
===================

Dataset classes, preprocessing pipelines, and data loaders for
cross-modal alignment experiments.

Modules:
    dataset: Dataset implementations (dummy + real)
    preprocessing: Audio and vision feature preprocessing
    loaders: DataLoader factory functions
"""

from data.dataset import (
    DummyAlignmentDataset,
    AudioVisualSyncDataset,
)
from data.loaders import create_dataloaders

__all__ = [
    "DummyAlignmentDataset",
    "AudioVisualSyncDataset",
    "create_dataloaders",
]
