"""
Data Loader Factory
====================

Functions to create PyTorch DataLoaders for training, validation, and testing.

Supports both dummy (synthetic) and real datasets with configurable
batching, shuffling, and worker settings.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from torch.utils.data import DataLoader, Dataset, random_split

from data.dataset import AudioVisualSyncDataset, DummyAlignmentDataset
from data.preprocessing import AudioPreprocessor, VisionPreprocessor


def create_dataset(
    config: Dict[str, Any],
    split: str = "train",
    vision_preprocessor: Optional[VisionPreprocessor] = None,
    audio_preprocessor: Optional[AudioPreprocessor] = None,
) -> Dataset:
    """Create a dataset instance from configuration.

    Args:
        config: Configuration dictionary.
        split: Dataset split ('train', 'val', 'test').
        vision_preprocessor: Optional vision preprocessor.
        audio_preprocessor: Optional audio preprocessor.

    Returns:
        Dataset instance.

    Raises:
        ValueError: If unknown dataset type is specified.
    """
    data_cfg = config.get("data", {})
    dataset_type = data_cfg.get("dataset", "dummy")

    if dataset_type == "dummy":
        dummy_cfg = data_cfg.get("dummy", {})
        return DummyAlignmentDataset(
            num_samples=dummy_cfg.get("num_samples", 1000),
            num_steps=dummy_cfg.get("num_steps", 20),
            vision_dim=dummy_cfg.get("vision_dim", 512),
            audio_dim=dummy_cfg.get("audio_dim", 128),
            alignment_ratio=dummy_cfg.get("alignment_ratio", 0.5),
            seed=config.get("project", {}).get("seed", 42) + hash(split) % 1000,
        )
    elif dataset_type in ("lrs2", "voxceleb", "custom"):
        return AudioVisualSyncDataset(
            data_dir=data_cfg.get("data_dir", "data/raw"),
            split=split,
            vision_preprocessor=vision_preprocessor,
            audio_preprocessor=audio_preprocessor,
        )
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")


def create_dataloaders(
    config: Dict[str, Any],
    vision_preprocessor: Optional[VisionPreprocessor] = None,
    audio_preprocessor: Optional[AudioPreprocessor] = None,
) -> Dict[str, DataLoader]:
    """Create DataLoaders for train, validation, and test splits.

    For the dummy dataset, automatically splits into train/val/test
    with a 70/15/15 ratio.

    Args:
        config: Configuration dictionary.
        vision_preprocessor: Optional vision preprocessor.
        audio_preprocessor: Optional audio preprocessor.

    Returns:
        Dictionary with keys 'train', 'val', 'test' mapping to DataLoaders.
    """
    data_cfg = config.get("data", {})
    batch_size = config.get("training", {}).get("batch_size", 32)
    num_workers = data_cfg.get("num_workers", 4)
    pin_memory = data_cfg.get("pin_memory", True)

    dataset_type = data_cfg.get("dataset", "dummy")

    if dataset_type == "dummy":
        # Create single dataset and split
        full_dataset = create_dataset(
            config, split="train",
            vision_preprocessor=vision_preprocessor,
            audio_preprocessor=audio_preprocessor,
        )

        total = len(full_dataset)
        train_size = int(0.7 * total)
        val_size = int(0.15 * total)
        test_size = total - train_size - val_size

        train_ds, val_ds, test_ds = random_split(
            full_dataset,
            [train_size, val_size, test_size],
            generator=__import__("torch").Generator().manual_seed(
                config.get("project", {}).get("seed", 42)
            ),
        )

        datasets = {"train": train_ds, "val": val_ds, "test": test_ds}
    else:
        # Real dataset with explicit splits
        datasets = {}
        for split in ["train", "val", "test"]:
            try:
                ds = create_dataset(
                    config, split=split,
                    vision_preprocessor=vision_preprocessor,
                    audio_preprocessor=audio_preprocessor,
                )
                if len(ds) > 0:
                    datasets[split] = ds
            except (FileNotFoundError, RuntimeError):
                pass  # Split may not exist

    # Create DataLoaders
    loaders = {}
    for split, dataset in datasets.items():
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=(split == "train"),
        )

    return loaders
