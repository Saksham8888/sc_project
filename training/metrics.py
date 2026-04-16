"""
Evaluation Metrics
===================

Metric tracking and computation for alignment evaluation.

Metrics Tracked:
    - Accuracy: Overall classification accuracy
    - Precision: Positive predictive value (aligned predictions)
    - Recall: Sensitivity (how many aligned pairs detected)
    - F1 Score: Harmonic mean of precision and recall
    - Spike Statistics: Mean firing rates, active neuron fraction
    - Latency: Inference time per sample
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

import torch
import numpy as np


class MetricTracker:
    """Accumulates and computes metrics over batches.

    Usage:
        tracker = MetricTracker()
        for batch in loader:
            outputs = model(batch)
            tracker.update(outputs['logits'], batch['label'], outputs)
        results = tracker.compute()

    Attributes:
        predictions: Accumulated predicted class indices.
        targets: Accumulated ground truth labels.
        spike_stats: Accumulated spike statistics per batch.
        inference_times: List of per-batch inference durations.
    """

    def __init__(self) -> None:
        """Initialize MetricTracker."""
        self.reset()

    def reset(self) -> None:
        """Reset all accumulated metrics."""
        self.predictions: List[torch.Tensor] = []
        self.targets: List[torch.Tensor] = []
        self.probabilities: List[torch.Tensor] = []
        self.spike_stats: List[Dict[str, float]] = []
        self.inference_times: List[float] = []
        self.loss_accumulator: Dict[str, List[float]] = defaultdict(list)
        self._timer_start: Optional[float] = None

    def start_timer(self) -> None:
        """Start the inference timer for the current batch."""
        self._timer_start = time.perf_counter()

    def stop_timer(self) -> None:
        """Stop the inference timer and record elapsed time."""
        if self._timer_start is not None:
            elapsed = time.perf_counter() - self._timer_start
            self.inference_times.append(elapsed)
            self._timer_start = None

    def update(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        model_output: Optional[Dict[str, torch.Tensor]] = None,
        loss_dict: Optional[Dict[str, torch.Tensor]] = None,
    ) -> None:
        """Update metrics with a batch of predictions.

        Args:
            logits: Model output logits [batch, num_classes].
            labels: Ground truth labels [batch].
            model_output: Full model output dict (for spike statistics).
            loss_dict: Dictionary of loss values to track.
        """
        with torch.no_grad():
            probs = torch.softmax(logits, dim=-1)
            preds = logits.argmax(dim=-1)

            self.predictions.append(preds.cpu())
            self.targets.append(labels.cpu())
            self.probabilities.append(probs.cpu())

            # Track spike statistics if available
            if model_output is not None:
                batch_stats = {}
                for key in ["vision_spikes", "audio_spikes", "coincidence_spikes"]:
                    if key in model_output:
                        spikes = model_output[key]
                        batch_stats[f"{key}_rate"] = spikes.mean().item()
                        batch_stats[f"{key}_active"] = (
                            (spikes.sum(dim=1) > 0).float().mean().item()
                        )
                self.spike_stats.append(batch_stats)

            # Track losses
            if loss_dict is not None:
                for key, val in loss_dict.items():
                    if isinstance(val, torch.Tensor):
                        self.loss_accumulator[key].append(val.item())
                    else:
                        self.loss_accumulator[key].append(float(val))

    def compute(self) -> Dict[str, Any]:
        """Compute all metrics from accumulated data.

        Returns:
            Dictionary containing:
                'accuracy': Overall accuracy.
                'precision': Per-class and macro precision.
                'recall': Per-class and macro recall.
                'f1': Per-class and macro F1 score.
                'spike_statistics': Averaged spike stats.
                'latency': Inference timing statistics.
                'losses': Averaged loss values.
                'confusion_matrix': 2x2 confusion matrix.
        """
        all_preds = torch.cat(self.predictions)
        all_targets = torch.cat(self.targets)

        results: Dict[str, Any] = {}

        # --- Classification Metrics ---
        results["accuracy"] = (all_preds == all_targets).float().mean().item()

        # Compute per-class metrics
        num_classes = max(all_preds.max().item(), all_targets.max().item()) + 1
        precision_per_class = []
        recall_per_class = []
        f1_per_class = []

        for c in range(num_classes):
            tp = ((all_preds == c) & (all_targets == c)).sum().float()
            fp = ((all_preds == c) & (all_targets != c)).sum().float()
            fn = ((all_preds != c) & (all_targets == c)).sum().float()

            prec = tp / (tp + fp + 1e-8)
            rec = tp / (tp + fn + 1e-8)
            f1 = 2 * prec * rec / (prec + rec + 1e-8)

            precision_per_class.append(prec.item())
            recall_per_class.append(rec.item())
            f1_per_class.append(f1.item())

        results["precision"] = {
            "per_class": precision_per_class,
            "macro": np.mean(precision_per_class),
        }
        results["recall"] = {
            "per_class": recall_per_class,
            "macro": np.mean(recall_per_class),
        }
        results["f1"] = {
            "per_class": f1_per_class,
            "macro": np.mean(f1_per_class),
        }

        # Confusion matrix
        cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
        for pred, target in zip(all_preds, all_targets):
            cm[target.long(), pred.long()] += 1
        results["confusion_matrix"] = cm.numpy().tolist()

        # --- Spike Statistics ---
        if self.spike_stats:
            avg_stats: Dict[str, float] = defaultdict(float)
            for batch_stats in self.spike_stats:
                for key, val in batch_stats.items():
                    avg_stats[key] += val
            for key in avg_stats:
                avg_stats[key] /= len(self.spike_stats)
            results["spike_statistics"] = dict(avg_stats)
        else:
            results["spike_statistics"] = {}

        # --- Latency ---
        if self.inference_times:
            times = np.array(self.inference_times)
            results["latency"] = {
                "mean_ms": float(times.mean() * 1000),
                "std_ms": float(times.std() * 1000),
                "min_ms": float(times.min() * 1000),
                "max_ms": float(times.max() * 1000),
                "total_s": float(times.sum()),
            }
        else:
            results["latency"] = {}

        # --- Losses ---
        if self.loss_accumulator:
            results["losses"] = {
                key: np.mean(vals) for key, vals in self.loss_accumulator.items()
            }
        else:
            results["losses"] = {}

        return results

    def summary_string(self) -> str:
        """Generate a formatted summary string.

        Returns:
            Multi-line string with key metrics.
        """
        metrics = self.compute()
        lines = [
            f"  Accuracy:  {metrics['accuracy']:.4f}",
            f"  Precision: {metrics['precision']['macro']:.4f}",
            f"  Recall:    {metrics['recall']['macro']:.4f}",
            f"  F1 Score:  {metrics['f1']['macro']:.4f}",
        ]

        if metrics["spike_statistics"]:
            lines.append("  Spike Stats:")
            for key, val in metrics["spike_statistics"].items():
                lines.append(f"    {key}: {val:.4f}")

        if metrics["latency"]:
            lines.append(
                f"  Latency:   {metrics['latency']['mean_ms']:.2f} ± "
                f"{metrics['latency']['std_ms']:.2f} ms/batch"
            )

        return "\n".join(lines)
