"""
CMSAN - Cross-Modal Spike Alignment Network
=============================================

Main entry point for training, evaluation, and experimentation.

Usage:
    # Train the full CMSAN model
    python main.py --mode train --config configs/default.yaml

    # Train baseline (no alignment)
    python main.py --mode train --config configs/default.yaml --model baseline

    # Evaluate a trained model
    python main.py --mode eval --checkpoint checkpoints/best_model.pt

    # Run ablation studies
    python main.py --mode ablation --config configs/default.yaml

    # Quick test (verify everything works)
    python main.py --mode test --epochs 2 --batch-size 8
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict

import yaml
import torch

from data.loaders import create_dataloaders
from data.preprocessing import build_preprocessors
from models.network import CMSAN, CMSANBaseline
from models.utils import get_device, set_seed, print_model_summary
from training.trainer import Trainer
from evaluation.evaluate import Evaluator


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("CMSAN")


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file.

    Args:
        config_path: Path to YAML configuration file.

    Returns:
        Configuration dictionary.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    logger.info(f"Configuration loaded from {config_path}")
    return config


def build_model(config: Dict[str, Any], model_type: str = "cmsan") -> torch.nn.Module:
    """Build model from configuration.

    Args:
        config: Configuration dictionary.
        model_type: 'cmsan' for full model, 'baseline' for no-alignment baseline.

    Returns:
        Constructed model.
    """
    if model_type == "cmsan":
        model = CMSAN(config)
        logger.info("Built CMSAN model (with temporal alignment layer)")
    elif model_type == "baseline":
        model = CMSANBaseline(config)
        logger.info("Built CMSANBaseline model (no alignment layer)")
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    return model


def mode_train(args: argparse.Namespace, config: Dict[str, Any]) -> None:
    """Run training mode.

    Args:
        args: CLI arguments.
        config: Configuration dictionary.
    """
    set_seed(config.get("project", {}).get("seed", 42))

    # Build data pipeline
    logger.info("Building data pipeline...")
    vision_prep, audio_prep = build_preprocessors(config)
    loaders = create_dataloaders(config, vision_prep, audio_prep)

    for split, loader in loaders.items():
        logger.info(f"  {split}: {len(loader)} batches ({len(loader.dataset)} samples)")

    # Build model
    model = build_model(config, args.model)

    # Resume from checkpoint if specified
    trainer = Trainer(
        model=model,
        config=config,
        train_loader=loaders["train"],
        val_loader=loaders.get("val"),
    )

    if args.checkpoint and Path(args.checkpoint).exists():
        trainer.load_checkpoint(args.checkpoint)

    # Train
    results = trainer.train()

    logger.info(f"Training complete. Best val accuracy: {results['best_val_accuracy']:.4f}")

    # Final evaluation on test set
    if "test" in loaders:
        logger.info("Running final test evaluation...")
        evaluator = Evaluator(
            model=model, config=config,
            test_loader=loaders["test"],
        )
        eval_results = evaluator.evaluate()
        evaluator.save_results()
        logger.info(f"Test accuracy: {eval_results['accuracy']:.4f}")


def mode_eval(args: argparse.Namespace, config: Dict[str, Any]) -> None:
    """Run evaluation mode.

    Args:
        args: CLI arguments.
        config: Configuration dictionary.
    """
    if not args.checkpoint:
        args.checkpoint = "checkpoints/best_model.pt"

    if not Path(args.checkpoint).exists():
        logger.error(f"Checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    # Build data pipeline
    vision_prep, audio_prep = build_preprocessors(config)
    loaders = create_dataloaders(config, vision_prep, audio_prep)

    if "test" not in loaders:
        logger.error("No test data available")
        sys.exit(1)

    # Build and load model
    model = build_model(config, args.model)
    evaluator = Evaluator(model=model, config=config, test_loader=loaders["test"])
    evaluator.load_checkpoint(args.checkpoint)

    # Evaluate
    results = evaluator.evaluate(save_outputs=True)
    evaluator.save_results()

    logger.info(f"Test accuracy: {results['accuracy']:.4f}")
    logger.info(f"F1 score: {results['f1']['macro']:.4f}")


def mode_ablation(args: argparse.Namespace, config: Dict[str, Any]) -> None:
    """Run ablation studies.

    Args:
        args: CLI arguments.
        config: Configuration dictionary.
    """
    from experiments.ablation import run_all_ablations, ABLATION_REGISTRY

    ablation_name = getattr(args, "ablation_name", "all")

    if ablation_name == "all":
        run_all_ablations(config)
    elif ablation_name in ABLATION_REGISTRY:
        ABLATION_REGISTRY[ablation_name](config)
    else:
        logger.error(f"Unknown ablation: {ablation_name}")
        sys.exit(1)


def mode_test(args: argparse.Namespace, config: Dict[str, Any]) -> None:
    """Quick smoke test to verify everything works.

    Args:
        args: CLI arguments.
        config: Configuration dictionary.
    """
    logger.info("=" * 60)
    logger.info("Running quick smoke test...")
    logger.info("=" * 60)

    # Override for speed
    config["training"]["epochs"] = args.epochs or 2
    config["training"]["batch_size"] = args.batch_size or 8
    config["data"]["dummy"]["num_samples"] = 100
    config["data"]["num_workers"] = 0

    # Build pipeline
    loaders = create_dataloaders(config)
    model = build_model(config, "cmsan")

    # Quick forward pass test
    batch = next(iter(loaders["train"]))
    device = get_device(config)
    model = model.to(device)

    vision = batch["vision"].to(device)
    audio = batch["audio"].to(device)
    labels = batch["label"].to(device).long()

    output = model(vision, audio)
    loss = torch.nn.functional.cross_entropy(output["logits"], labels)
    loss.backward()

    logger.info(f"  Forward pass:  ✓  (output shape: {output['logits'].shape})")
    logger.info(f"  Backward pass: ✓  (loss: {loss.item():.4f})")
    logger.info(f"  Spike rates:")

    stats = model.get_spike_statistics(output)
    for key, val in stats.items():
        logger.info(f"    {key}: {val:.4f}")

    # Quick training
    logger.info(f"\nRunning {config['training']['epochs']} training epochs...")
    trainer = Trainer(model=model, config=config,
                      train_loader=loaders["train"],
                      val_loader=loaders.get("val"))
    results = trainer.train()

    logger.info(f"\nSmoke test PASSED ✓")
    logger.info(f"  Best val accuracy: {results['best_val_accuracy']:.4f}")


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="CMSAN - Cross-Modal Spike Alignment Network",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode train
  python main.py --mode train --model baseline --epochs 50
  python main.py --mode eval --checkpoint checkpoints/best_model.pt
  python main.py --mode ablation
  python main.py --mode test --epochs 2
        """,
    )

    parser.add_argument(
        "--mode", type=str, default="train",
        choices=["train", "eval", "ablation", "test"],
        help="Operation mode",
    )
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--model", type=str, default="cmsan",
        choices=["cmsan", "baseline"],
        help="Model variant",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to checkpoint file (for eval or resume)",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override number of training epochs",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        dest="batch_size",
        help="Override batch size",
    )
    parser.add_argument(
        "--lr", type=float, default=None,
        help="Override learning rate",
    )
    parser.add_argument(
        "--ablation-name", type=str, default="all",
        dest="ablation_name",
        help="Specific ablation to run (for --mode ablation)",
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

    # Dispatch to mode
    modes = {
        "train": mode_train,
        "eval": mode_eval,
        "ablation": mode_ablation,
        "test": mode_test,
    }

    modes[args.mode](args, config)


if __name__ == "__main__":
    main()
