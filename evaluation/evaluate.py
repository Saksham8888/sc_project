"""
Model Evaluation Pipeline
===========================

Comprehensive evaluation of trained CMSAN models including
metric computation, result saving, and detailed analysis.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from training.metrics import MetricTracker
from models.utils import get_device

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluate a trained CMSAN model on a test dataset.

    Performs inference, computes metrics, and optionally saves
    detailed per-sample results for analysis.

    Usage:
        evaluator = Evaluator(model, config, test_loader)
        results = evaluator.evaluate()
        evaluator.save_results("results/test_results.json")

    Attributes:
        model: Trained CMSAN model.
        config: Configuration dictionary.
        test_loader: Test data loader.
        device: Compute device.
        results: Computed evaluation results.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Dict[str, Any],
        test_loader: DataLoader,
        output_dir: str = "results",
    ) -> None:
        """Initialize Evaluator.

        Args:
            model: Trained model to evaluate.
            config: Configuration dictionary.
            test_loader: Test data loader.
            output_dir: Directory for saving results.
        """
        self.device = get_device(config)
        self.model = model.to(self.device)
        self.config = config
        self.test_loader = test_loader
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results: Optional[Dict[str, Any]] = None

    @torch.no_grad()
    def evaluate(self, save_outputs: bool = False) -> Dict[str, Any]:
        """Run full evaluation on the test set.

        Args:
            save_outputs: If True, save per-sample model outputs for
                         visualization and analysis.

        Returns:
            Dictionary with comprehensive evaluation results.
        """
        self.model.eval()
        tracker = MetricTracker()

        all_outputs = [] if save_outputs else None

        logger.info(f"Evaluating on {len(self.test_loader.dataset)} samples...")

        for batch_idx, batch in enumerate(self.test_loader):
            vision = batch["vision"].to(self.device)
            audio = batch["audio"].to(self.device)
            labels = batch["label"].to(self.device).long()

            tracker.start_timer()
            output = self.model(vision, audio)
            tracker.stop_timer()

            tracker.update(
                output["logits"], labels, model_output=output
            )

            if save_outputs:
                # Detach and move to CPU for storage
                sample_output = {
                    k: v.cpu() if isinstance(v, torch.Tensor) else v
                    for k, v in output.items()
                }
                sample_output["labels"] = labels.cpu()
                all_outputs.append(sample_output)

        self.results = tracker.compute()

        if save_outputs:
            self.results["detailed_outputs"] = all_outputs

        # Print summary
        logger.info("=" * 60)
        logger.info("Evaluation Results:")
        logger.info("=" * 60)
        logger.info(tracker.summary_string())
        logger.info("=" * 60)

        return self.results

    def save_results(self, filename: str = "test_results.json") -> None:
        """Save evaluation results to a JSON file.

        Args:
            filename: Output filename.
        """
        if self.results is None:
            raise RuntimeError("No results to save. Run evaluate() first.")

        # Filter out non-serializable items (tensors in detailed_outputs)
        save_results = {
            k: v for k, v in self.results.items()
            if k != "detailed_outputs"
        }

        path = self.output_dir / filename
        with open(path, "w") as f:
            json.dump(save_results, f, indent=2, default=str)

        logger.info(f"Results saved to {path}")

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load model weights from a checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file.
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        logger.info(f"Loaded checkpoint from {checkpoint_path}")

    @torch.no_grad()
    def get_sample_outputs(
        self,
        num_samples: int = 5,
    ) -> Dict[str, torch.Tensor]:
        """Get model outputs for a few samples (for visualization).

        Args:
            num_samples: Number of samples to process.

        Returns:
            Dictionary with model outputs and labels for visualization.
        """
        self.model.eval()
        batch = next(iter(self.test_loader))

        vision = batch["vision"][:num_samples].to(self.device)
        audio = batch["audio"][:num_samples].to(self.device)
        labels = batch["label"][:num_samples]

        output = self.model(vision, audio)

        # Move everything to CPU
        result = {
            k: v.cpu() if isinstance(v, torch.Tensor) else v
            for k, v in output.items()
        }
        result["labels"] = labels

        return result
