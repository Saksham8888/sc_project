"""
CMSAN Training Package
=======================

Training loop, loss functions, and evaluation metrics for
the Cross-Modal Spike Alignment Network.

Modules:
    trainer: Main training loop with checkpointing and logging
    loss: Loss functions for alignment training
    metrics: Evaluation metrics for alignment quality
"""

from training.trainer import Trainer
from training.loss import AlignmentLoss, CombinedLoss
from training.metrics import MetricTracker

__all__ = [
    "Trainer",
    "AlignmentLoss",
    "CombinedLoss",
    "MetricTracker",
]
