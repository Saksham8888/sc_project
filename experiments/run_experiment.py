"""
Experiment Runner
==================

Orchestrates end-to-end experiments: data loading, model construction,
training, evaluation, and result saving. All driven by YAML configuration.

Usage:
    python experiments/run_experiment.py --config configs/default.yaml
    python experiments/run_experiment.py --config configs/default.yaml --model baseline
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict

import yaml
import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loaders import create_dataloaders
from data.preprocessing import build_preprocessors
from models.network import CMSAN, CMSANBaseline
from models.utils import get_device, set_seed, print_model_summary
from training.trainer import Trainer
from evaluation.evaluate import Evaluator
from evaluation.visualization import (
    plot_spike_raster,
    plot_alignment_heatmap,
    plot_temporal_overlap,
    plot_training_curves,
    plot_confusion_matrix,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("CMSAN.Experiment")


def load_config(config_path: str) -> Dict[str, Any]:
    """Load and merge configuration files.

    Args:
        config_path: Path to the primary config YAML file.

    Returns:
        Merged configuration dictionary.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    logger.info(f"Loaded config from {config_path}")
    return config


def build_model(config: Dict[str, Any], model_type: str = "cmsan") -> torch.nn.Module:
    """Build model from configuration.

    Args:
        config: Configuration dictionary.
        model_type: Model variant ('cmsan' or 'baseline').

    Returns:
        Constructed model.

    Raises:
        ValueError: If model_type is unknown.
    """
    if model_type == "cmsan":
        model = CMSAN(config)
        logger.info("Built CMSAN model (with alignment layer)")
    elif model_type == "baseline":
        model = CMSANBaseline(config)
        logger.info("Built CMSANBaseline model (no alignment layer)")
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return model


def run_experiment(
    config: Dict[str, Any],
    model_type: str = "cmsan",
    experiment_name: str = "default",
) -> Dict[str, Any]:
    """Run a complete experiment.

    Args:
        config: Configuration dictionary.
        model_type: Model variant to train.
        experiment_name: Name for results directory.

    Returns:
        Dictionary with experiment results.
    """
    # Setup
    seed = config.get("project", {}).get("seed", 42)
    set_seed(seed)

    results_dir = Path("results") / experiment_name
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    with open(results_dir / "config.yaml", "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    # Build preprocessors and data loaders
    logger.info("Building data pipeline...")
    vision_prep, audio_prep = build_preprocessors(config)
    loaders = create_dataloaders(config, vision_prep, audio_prep)

    logger.info(f"  Train: {len(loaders.get('train', []))} batches")
    logger.info(f"  Val:   {len(loaders.get('val', []))} batches")
    logger.info(f"  Test:  {len(loaders.get('test', []))} batches")

    # Build model
    logger.info(f"Building model (type={model_type})...")
    model = build_model(config, model_type)

    # Train
    logger.info("Starting training...")
    trainer = Trainer(
        model=model,
        config=config,
        train_loader=loaders["train"],
        val_loader=loaders.get("val"),
    )

    train_results = trainer.train()

    # Evaluate
    logger.info("Running evaluation...")
    if "test" in loaders:
        evaluator = Evaluator(
            model=model,
            config=config,
            test_loader=loaders["test"],
            output_dir=str(results_dir),
        )
        eval_results = evaluator.evaluate(save_outputs=True)
        evaluator.save_results("test_results.json")

        # Generate visualizations
        logger.info("Generating visualizations...")
        viz_dir = results_dir / "visualizations"
        viz_dir.mkdir(exist_ok=True)

        try:
            sample_outputs = evaluator.get_sample_outputs(num_samples=3)

            # Spike rasters
            spike_data = {}
            for key in ["vision_spikes", "audio_spikes", "coincidence_spikes"]:
                if key in sample_outputs:
                    spike_data[key] = sample_outputs[key]

            if spike_data:
                plot_spike_raster(
                    spike_data, sample_idx=0,
                    save_path=str(viz_dir / "spike_raster.png"),
                    title=f"Spike Raster - {model_type.upper()}",
                )

            # Alignment heatmap
            if "coincidence_signal" in sample_outputs:
                plot_alignment_heatmap(
                    sample_outputs["coincidence_signal"],
                    sample_idx=0,
                    save_path=str(viz_dir / "alignment_heatmap.png"),
                )

            # Temporal overlap
            if "vision_spikes" in sample_outputs and "audio_spikes" in sample_outputs:
                plot_temporal_overlap(
                    sample_outputs["vision_spikes"],
                    sample_outputs["audio_spikes"],
                    sample_outputs.get("coincidence_spikes"),
                    sample_idx=0,
                    save_path=str(viz_dir / "temporal_overlap.png"),
                )

            # Confusion matrix
            if "confusion_matrix" in eval_results:
                plot_confusion_matrix(
                    eval_results["confusion_matrix"],
                    class_names=["Misaligned", "Aligned"],
                    save_path=str(viz_dir / "confusion_matrix.png"),
                )

            # Training curves
            if "history" in train_results:
                plot_training_curves(
                    train_results["history"],
                    save_path=str(viz_dir / "training_curves.png"),
                )

        except Exception as e:
            logger.warning(f"Visualization failed: {e}")

    else:
        eval_results = {}

    # Save combined results
    combined_results = {
        "experiment_name": experiment_name,
        "model_type": model_type,
        "best_val_accuracy": train_results.get("best_val_accuracy", 0),
        "final_epoch": train_results.get("final_epoch", 0),
        "test_results": {
            k: v for k, v in eval_results.items()
            if k != "detailed_outputs"
        } if eval_results else {},
    }

    with open(results_dir / "experiment_results.json", "w") as f:
        json.dump(combined_results, f, indent=2, default=str)

    logger.info(f"Experiment '{experiment_name}' complete. Results in {results_dir}")
    return combined_results


def main() -> None:
    """CLI entry point for running experiments."""
    parser = argparse.ArgumentParser(
        description="Run CMSAN experiment",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--model", type=str, default="cmsan",
        choices=["cmsan", "baseline"],
        help="Model variant to train",
    )
    parser.add_argument(
        "--name", type=str, default="default",
        help="Experiment name for results directory",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override number of training epochs",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="Override batch size",
    )
    parser.add_argument(
        "--lr", type=float, default=None,
        help="Override learning rate",
    )

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Apply CLI overrides
    if args.epochs is not None:
        config.setdefault("training", {})["epochs"] = args.epochs
    if args.batch_size is not None:
        config.setdefault("training", {})["batch_size"] = args.batch_size
    if args.lr is not None:
        config.setdefault("training", {})["learning_rate"] = args.lr

    # Run experiment
    run_experiment(config, model_type=args.model, experiment_name=args.name)


if __name__ == "__main__":
    main()
