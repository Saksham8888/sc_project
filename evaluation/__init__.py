"""
CMSAN Evaluation Package
=========================

Evaluation and visualization tools for analyzing CMSAN model performance.

Modules:
    evaluate: Model evaluation pipeline
    visualization: Spike raster plots, alignment heatmaps, temporal overlap graphs
"""

from evaluation.evaluate import Evaluator
from evaluation.visualization import (
    plot_spike_raster,
    plot_alignment_heatmap,
    plot_temporal_overlap,
)

__all__ = [
    "Evaluator",
    "plot_spike_raster",
    "plot_alignment_heatmap",
    "plot_temporal_overlap",
]
