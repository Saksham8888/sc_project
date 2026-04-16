"""
Visualization Tools
====================

Publication-quality visualizations for spike activity analysis.

Functions:
    - plot_spike_raster: Spike raster plots showing individual neuron activity
    - plot_alignment_heatmap: Heatmap of coincidence neuron activity
    - plot_temporal_overlap: Temporal overlap between modality spike trains
    - plot_training_curves: Training and validation loss/accuracy curves
    - plot_confusion_matrix: Confusion matrix heatmap
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

try:
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.colors import LinearSegmentedColormap
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def _check_matplotlib() -> None:
    """Verify matplotlib is available."""
    if not HAS_MATPLOTLIB:
        raise ImportError(
            "matplotlib is required for visualization. "
            "Install it with: pip install matplotlib"
        )


def _setup_style() -> None:
    """Apply a clean publication-ready matplotlib style."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 14,
        "legend.fontsize": 10,
        "figure.dpi": 150,
    })


# =============================================================================
# Spike Raster Plot
# =============================================================================

def plot_spike_raster(
    spike_trains: Dict[str, torch.Tensor],
    sample_idx: int = 0,
    max_neurons: int = 50,
    save_path: Optional[str] = None,
    title: str = "Spike Raster Plot",
    figsize: Tuple[int, int] = (14, 8),
) -> Optional[plt.Figure]:
    """Plot spike raster diagrams for multiple modalities.

    Creates vertically stacked raster plots showing the spike timing
    of individual neurons across timesteps.

    Args:
        spike_trains: Dict mapping modality names to spike tensors
                     [batch, timesteps, neurons].
        sample_idx: Which sample from the batch to plot.
        max_neurons: Maximum number of neurons to display per modality.
        save_path: Path to save the figure. If None, returns the figure.
        title: Figure title.
        figsize: Figure size (width, height).

    Returns:
        matplotlib Figure if save_path is None, else None.
    """
    _check_matplotlib()
    _setup_style()

    num_modalities = len(spike_trains)
    fig, axes = plt.subplots(
        num_modalities, 1, figsize=figsize,
        sharex=True, squeeze=False,
    )

    colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]

    for idx, (name, spikes) in enumerate(spike_trains.items()):
        ax = axes[idx, 0]

        # Extract single sample
        if isinstance(spikes, torch.Tensor):
            spikes_np = spikes[sample_idx].detach().cpu().numpy()
        else:
            spikes_np = np.array(spikes)

        # Limit neurons
        num_neurons = min(spikes_np.shape[1], max_neurons)
        spikes_np = spikes_np[:, :num_neurons]

        num_steps = spikes_np.shape[0]

        # Plot spike events
        for neuron_idx in range(num_neurons):
            spike_times = np.where(spikes_np[:, neuron_idx] > 0.5)[0]
            ax.scatter(
                spike_times, [neuron_idx] * len(spike_times),
                marker="|", s=15, color=colors[idx % len(colors)],
                linewidths=0.8, alpha=0.8,
            )

        ax.set_ylabel(f"{name}\n(neuron #)")
        ax.set_ylim(-0.5, num_neurons - 0.5)
        ax.set_xlim(-0.5, num_steps - 0.5)

        # Add firing rate annotation
        rate = spikes_np.mean()
        ax.text(
            0.98, 0.95, f"Rate: {rate:.3f}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9, bbox=dict(boxstyle="round,pad=0.3",
                                  facecolor="wheat", alpha=0.5),
        )

    axes[-1, 0].set_xlabel("Timestep")
    fig.suptitle(title, fontsize=16, fontweight="bold")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        return None
    return fig


# =============================================================================
# Alignment Heatmap
# =============================================================================

def plot_alignment_heatmap(
    coincidence_signal: torch.Tensor,
    sample_idx: int = 0,
    save_path: Optional[str] = None,
    title: str = "Coincidence Neuron Activity",
    figsize: Tuple[int, int] = (12, 6),
) -> Optional[plt.Figure]:
    """Plot heatmap of coincidence neuron activity over time.

    Visualizes the temporal pattern of coincidence detection,
    highlighting when and which coincidence neurons fire.

    Args:
        coincidence_signal: Coincidence activity [batch, timesteps, neurons].
        sample_idx: Which sample to plot.
        save_path: Path to save figure.
        title: Figure title.
        figsize: Figure size.

    Returns:
        matplotlib Figure if save_path is None.
    """
    _check_matplotlib()
    _setup_style()

    signal = coincidence_signal[sample_idx].detach().cpu().numpy()

    fig, (ax_heat, ax_sum) = plt.subplots(
        2, 1, figsize=figsize,
        gridspec_kw={"height_ratios": [3, 1]},
        sharex=True,
    )

    # Custom colormap: dark blue -> white -> dark red
    cmap = LinearSegmentedColormap.from_list(
        "coincidence",
        ["#1a237e", "#42a5f5", "#ffffff", "#ef5350", "#b71c1c"],
    )

    # Heatmap
    im = ax_heat.imshow(
        signal.T, aspect="auto", cmap=cmap,
        interpolation="nearest",
        extent=[0, signal.shape[0], 0, signal.shape[1]],
    )
    ax_heat.set_ylabel("Coincidence Neuron #")
    ax_heat.set_title(title, fontweight="bold")
    plt.colorbar(im, ax=ax_heat, label="Activity")

    # Temporal sum (marginal)
    temporal_sum = signal.sum(axis=1)
    ax_sum.fill_between(
        range(len(temporal_sum)), temporal_sum,
        alpha=0.3, color="#2196F3",
    )
    ax_sum.plot(temporal_sum, color="#1565C0", linewidth=1.5)
    ax_sum.set_xlabel("Timestep")
    ax_sum.set_ylabel("Total Activity")
    ax_sum.set_xlim(0, len(temporal_sum))

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        return None
    return fig


# =============================================================================
# Temporal Overlap Graph
# =============================================================================

def plot_temporal_overlap(
    spikes_a: torch.Tensor,
    spikes_b: torch.Tensor,
    coincidence_spikes: Optional[torch.Tensor] = None,
    sample_idx: int = 0,
    save_path: Optional[str] = None,
    title: str = "Temporal Spike Overlap",
    labels: Tuple[str, str] = ("Vision", "Audio"),
    figsize: Tuple[int, int] = (14, 6),
) -> Optional[plt.Figure]:
    """Plot temporal overlap between two modality spike trains.

    Shows the aggregate spike activity of each modality over time
    and highlights regions of temporal overlap (coincidence).

    Args:
        spikes_a: Spike train from modality A [batch, timesteps, neurons].
        spikes_b: Spike train from modality B [batch, timesteps, neurons].
        coincidence_spikes: Optional coincidence detector output.
        sample_idx: Which sample to plot.
        save_path: Path to save figure.
        title: Figure title.
        labels: Names for the two modalities.
        figsize: Figure size.

    Returns:
        matplotlib Figure if save_path is None.
    """
    _check_matplotlib()
    _setup_style()

    # Compute population activity (sum across neurons)
    activity_a = spikes_a[sample_idx].detach().cpu().numpy().sum(axis=1)
    activity_b = spikes_b[sample_idx].detach().cpu().numpy().sum(axis=1)

    num_panels = 2 if coincidence_spikes is None else 3
    fig, axes = plt.subplots(num_panels, 1, figsize=figsize, sharex=True)

    timesteps = np.arange(len(activity_a))

    # Panel 1: Individual modality activities
    ax1 = axes[0]
    ax1.fill_between(timesteps, activity_a, alpha=0.3, color="#2196F3",
                     label=labels[0])
    ax1.plot(timesteps, activity_a, color="#1565C0", linewidth=1.5)
    ax1.fill_between(timesteps, activity_b, alpha=0.3, color="#FF5722",
                     label=labels[1])
    ax1.plot(timesteps, activity_b, color="#D84315", linewidth=1.5)
    ax1.set_ylabel("Population Spike Count")
    ax1.legend(loc="upper right")
    ax1.set_title(title, fontweight="bold")

    # Panel 2: Overlap (element-wise minimum approximation)
    ax2 = axes[1]
    overlap = np.minimum(activity_a, activity_b)
    ax2.fill_between(timesteps, overlap, alpha=0.5, color="#4CAF50")
    ax2.plot(timesteps, overlap, color="#2E7D32", linewidth=1.5)
    ax2.set_ylabel("Temporal Overlap")

    # Panel 3: Coincidence detector output (if available)
    if coincidence_spikes is not None:
        ax3 = axes[2]
        coincidence_activity = (
            coincidence_spikes[sample_idx].detach().cpu().numpy().sum(axis=1)
        )
        ax3.fill_between(timesteps, coincidence_activity, alpha=0.4,
                         color="#9C27B0")
        ax3.plot(timesteps, coincidence_activity, color="#6A1B9A",
                 linewidth=1.5)
        ax3.set_ylabel("Coincidence Activity")

    axes[-1].set_xlabel("Timestep")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        return None
    return fig


# =============================================================================
# Training Curves
# =============================================================================

def plot_training_curves(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 5),
) -> Optional[plt.Figure]:
    """Plot training and validation curves.

    Args:
        history: Dictionary with keys like 'train_loss', 'val_loss',
                'val_accuracy', 'learning_rate'.
        save_path: Path to save figure.
        figsize: Figure size.

    Returns:
        matplotlib Figure if save_path is None.
    """
    _check_matplotlib()
    _setup_style()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    epochs = range(1, len(history.get("train_loss", [])) + 1)

    # Loss curves
    if "train_loss" in history:
        ax1.plot(epochs, history["train_loss"], label="Train",
                 color="#2196F3", linewidth=2)
    if "val_loss" in history:
        ax1.plot(epochs, history["val_loss"], label="Val",
                 color="#FF5722", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss", fontweight="bold")
    ax1.legend()

    # Accuracy curve
    if "val_accuracy" in history:
        ax2.plot(epochs[:len(history["val_accuracy"])],
                 history["val_accuracy"], label="Val Accuracy",
                 color="#4CAF50", linewidth=2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Validation Accuracy", fontweight="bold")
    ax2.legend()

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        return None
    return fig


# =============================================================================
# Confusion Matrix
# =============================================================================

def plot_confusion_matrix(
    confusion_matrix: List[List[int]],
    class_names: List[str] = None,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (6, 5),
) -> Optional[plt.Figure]:
    """Plot a confusion matrix heatmap.

    Args:
        confusion_matrix: 2D list or array of confusion matrix values.
        class_names: Names for each class.
        save_path: Path to save figure.
        figsize: Figure size.

    Returns:
        matplotlib Figure if save_path is None.
    """
    _check_matplotlib()
    _setup_style()

    cm = np.array(confusion_matrix)
    if class_names is None:
        class_names = [f"Class {i}" for i in range(cm.shape[0])]

    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)

    # Add text annotations
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=14,
            )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix", fontweight="bold")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        return None
    return fig
