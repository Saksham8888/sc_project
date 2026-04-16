"""
Model Utility Functions
========================

Helper functions for model construction, parameter counting,
weight initialization, and spike analysis.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Count the number of parameters in a model.

    Args:
        model: PyTorch module.
        trainable_only: If True, count only trainable parameters.

    Returns:
        Total number of parameters.
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def model_summary(model: nn.Module) -> Dict[str, Any]:
    """Generate a summary of the model architecture.

    Args:
        model: PyTorch module.

    Returns:
        Dictionary with model statistics.
    """
    total_params = count_parameters(model, trainable_only=False)
    trainable_params = count_parameters(model, trainable_only=True)

    layer_info = []
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # Leaf modules only
            num_params = sum(p.numel() for p in module.parameters())
            layer_info.append({
                "name": name,
                "type": module.__class__.__name__,
                "params": num_params,
            })

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "frozen_params": total_params - trainable_params,
        "layers": layer_info,
        "num_layers": len(layer_info),
    }


def print_model_summary(model: nn.Module) -> None:
    """Print a formatted model summary to stdout.

    Args:
        model: PyTorch module to summarize.
    """
    summary = model_summary(model)
    print(f"\n{'='*60}")
    print(f"Model Summary: {model.__class__.__name__}")
    print(f"{'='*60}")
    print(f"  Total parameters:     {summary['total_params']:,}")
    print(f"  Trainable parameters: {summary['trainable_params']:,}")
    print(f"  Frozen parameters:    {summary['frozen_params']:,}")
    print(f"  Number of layers:     {summary['num_layers']}")
    print(f"{'='*60}")

    print(f"\n{'Layer Name':<50} {'Type':<25} {'Params':>10}")
    print("-" * 85)
    for layer in summary["layers"]:
        print(f"  {layer['name']:<48} {layer['type']:<25} {layer['params']:>10,}")
    print()


def compute_spike_statistics(
    spike_trains: Dict[str, torch.Tensor],
) -> Dict[str, Dict[str, float]]:
    """Compute comprehensive spike statistics for monitoring.

    Args:
        spike_trains: Dictionary mapping modality names to spike tensors
                     [batch, timesteps, neurons].

    Returns:
        Nested dictionary with statistics per modality:
            - mean_rate: Average firing rate across all neurons and samples.
            - std_rate: Standard deviation of firing rates.
            - sparsity: Fraction of silent (zero) entries.
            - active_neurons: Fraction of neurons that fire at least once.
            - temporal_entropy: Entropy of spike distribution over time.
    """
    stats = {}

    for name, spikes in spike_trains.items():
        # Firing rate per neuron per sample: [batch, neurons]
        rates = spikes.mean(dim=1)

        # Temporal activity: [timesteps]
        temporal_activity = spikes.mean(dim=(0, 2))

        # Temporal entropy (how evenly distributed spikes are over time)
        p = temporal_activity / (temporal_activity.sum() + 1e-8)
        entropy = -(p * torch.log(p + 1e-8)).sum().item()

        stats[name] = {
            "mean_rate": rates.mean().item(),
            "std_rate": rates.std().item(),
            "sparsity": 1.0 - spikes.mean().item(),
            "active_neurons": (rates > 0).float().mean().item(),
            "temporal_entropy": entropy,
            "max_rate": rates.max().item(),
            "min_rate": rates.min().item(),
        }

    return stats


def reset_membrane_potentials(model: nn.Module) -> None:
    """Reset all membrane potentials in the model to zero.

    Useful between sequences to prevent state leakage.

    Args:
        model: PyTorch module containing LIF neurons.
    """
    for module in model.modules():
        if hasattr(module, "membrane"):
            module.membrane = None


def get_device(config: Dict[str, Any]) -> torch.device:
    """Determine the compute device from configuration.

    Args:
        config: Configuration dictionary with 'project.device' key.

    Returns:
        torch.device object.
    """
    device_str = config.get("project", {}).get("device", "auto")

    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        else:
            return torch.device("cpu")
    return torch.device(device_str)


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility.

    Args:
        seed: Random seed value.
    """
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
