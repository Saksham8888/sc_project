"""
Ablation Studies
=================

Systematic ablation experiments to evaluate the contribution of
each CMSAN component.

Ablations:
    1. Baseline vs CMSAN (with/without alignment layer)
    2. Encoding strategy comparison (rate vs temporal vs burst)
    3. Coincidence window size sweep
    4. Readout strategy comparison (mean vs max vs last)
    5. Spike regularization strength sweep

Usage:
    python experiments/ablation.py --config configs/default.yaml
    python experiments/ablation.py --config configs/default.yaml --ablation encoding
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.run_experiment import load_config, run_experiment

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("CMSAN.Ablation")


def ablation_alignment_layer(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Ablation: With vs Without temporal alignment layer.

    Compares the full CMSAN model against the baseline that uses
    simple spike rate concatenation instead of coincidence detection.

    Args:
        config: Base configuration.

    Returns:
        List of experiment result dictionaries.
    """
    logger.info("=" * 60)
    logger.info("ABLATION: Alignment Layer (CMSAN vs Baseline)")
    logger.info("=" * 60)

    results = []

    # Run baseline
    baseline_result = run_experiment(
        config, model_type="baseline", experiment_name="ablation_baseline"
    )
    baseline_result["ablation_variable"] = "alignment_layer"
    baseline_result["ablation_value"] = "none"
    results.append(baseline_result)

    # Run CMSAN
    cmsan_result = run_experiment(
        config, model_type="cmsan", experiment_name="ablation_cmsan"
    )
    cmsan_result["ablation_variable"] = "alignment_layer"
    cmsan_result["ablation_value"] = "coincidence_detection"
    results.append(cmsan_result)

    return results


def ablation_encoding_strategy(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Ablation: Different spike encoding strategies.

    Tests the effect of using different encoding methods for
    the audio modality while keeping vision at rate coding.

    Conditions:
        - Audio: temporal coding (default)
        - Audio: rate coding (same as vision)

    Args:
        config: Base configuration.

    Returns:
        List of experiment results.
    """
    logger.info("=" * 60)
    logger.info("ABLATION: Encoding Strategy")
    logger.info("=" * 60)

    results = []

    # Default: temporal coding for audio
    default_result = run_experiment(
        config, model_type="cmsan",
        experiment_name="ablation_encoding_temporal",
    )
    default_result["ablation_variable"] = "audio_encoding"
    default_result["ablation_value"] = "temporal"
    results.append(default_result)

    # Rate coding for audio
    rate_config = copy.deepcopy(config)
    rate_config["model"]["encoders"]["audio"]["method"] = "rate"
    rate_result = run_experiment(
        rate_config, model_type="cmsan",
        experiment_name="ablation_encoding_rate",
    )
    rate_result["ablation_variable"] = "audio_encoding"
    rate_result["ablation_value"] = "rate"
    results.append(rate_result)

    return results


def ablation_coincidence_window(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Ablation: Coincidence window size sweep.

    Tests different temporal windows for coincidence detection.
    Smaller windows require tighter synchrony; larger windows
    are more tolerant of timing jitter.

    Args:
        config: Base configuration.

    Returns:
        List of experiment results.
    """
    logger.info("=" * 60)
    logger.info("ABLATION: Coincidence Window Size")
    logger.info("=" * 60)

    window_sizes = [1, 3, 5, 7]
    results = []

    for window in window_sizes:
        sweep_config = copy.deepcopy(config)
        sweep_config["model"]["alignment"]["coincidence_window"] = window

        result = run_experiment(
            sweep_config, model_type="cmsan",
            experiment_name=f"ablation_window_{window}",
        )
        result["ablation_variable"] = "coincidence_window"
        result["ablation_value"] = window
        results.append(result)

    return results


def ablation_readout_strategy(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Ablation: Temporal readout strategy comparison.

    Tests mean, max, and last-timestep readout for aggregating
    coincidence neuron activity.

    Args:
        config: Base configuration.

    Returns:
        List of experiment results.
    """
    logger.info("=" * 60)
    logger.info("ABLATION: Readout Strategy")
    logger.info("=" * 60)

    readout_modes = ["mean", "max", "last"]
    results = []

    for readout in readout_modes:
        sweep_config = copy.deepcopy(config)
        sweep_config["model"]["alignment"]["readout"] = readout

        result = run_experiment(
            sweep_config, model_type="cmsan",
            experiment_name=f"ablation_readout_{readout}",
        )
        result["ablation_variable"] = "readout_strategy"
        result["ablation_value"] = readout
        results.append(result)

    return results


# =============================================================================
# Registry
# =============================================================================

ABLATION_REGISTRY = {
    "alignment": ablation_alignment_layer,
    "encoding": ablation_encoding_strategy,
    "window": ablation_coincidence_window,
    "readout": ablation_readout_strategy,
}


def run_all_ablations(config: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Run all ablation studies.

    Args:
        config: Base configuration.

    Returns:
        Dictionary mapping ablation names to result lists.
    """
    all_results = {}
    for name, ablation_fn in ABLATION_REGISTRY.items():
        logger.info(f"\nRunning ablation: {name}")
        all_results[name] = ablation_fn(config)

    # Save combined results
    results_dir = Path("results") / "ablation_summary"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for name, results in all_results.items():
        summary[name] = [
            {
                "value": r.get("ablation_value"),
                "best_val_accuracy": r.get("best_val_accuracy", 0),
                "test_accuracy": r.get("test_results", {}).get("accuracy", 0),
            }
            for r in results
        ]

    with open(results_dir / "ablation_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    logger.info(f"\nAblation summary saved to {results_dir / 'ablation_summary.json'}")
    return all_results


def main() -> None:
    """CLI entry point for ablation studies."""
    parser = argparse.ArgumentParser(
        description="Run CMSAN ablation studies",
    )
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml",
        help="Base configuration file",
    )
    parser.add_argument(
        "--ablation", type=str, default="all",
        choices=["all"] + list(ABLATION_REGISTRY.keys()),
        help="Which ablation to run",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override epochs (useful for quick ablations)",
    )

    args = parser.parse_args()
    config = load_config(args.config)

    if args.epochs is not None:
        config.setdefault("training", {})["epochs"] = args.epochs

    if args.ablation == "all":
        run_all_ablations(config)
    else:
        ABLATION_REGISTRY[args.ablation](config)


if __name__ == "__main__":
    main()
