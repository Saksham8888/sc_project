"""
CMSAN Models Package
====================

Core neural network components for the Cross-Modal Spike Alignment Network.

Modules:
    neurons: Spiking neuron implementations (LIF with surrogate gradients)
    encoders: Modality-specific spike encoders (vision, audio, text)
    alignment: Temporal coincidence detection and alignment layers
    network: Full CMSAN model assembly
    utils: Model utility functions
"""

from models.neurons import LIFNeuron, LIFLayer
from models.encoders import VisionEncoder, AudioEncoder, TextEncoder
from models.alignment import CoincidenceDetector, TemporalAlignmentLayer
from models.network import CMSAN, CMSANBaseline

__all__ = [
    "LIFNeuron",
    "LIFLayer",
    "VisionEncoder",
    "AudioEncoder",
    "TextEncoder",
    "CoincidenceDetector",
    "TemporalAlignmentLayer",
    "CMSAN",
    "CMSANBaseline",
]
