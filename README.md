# 🧠 CMSAN — Cross-Modal Spike Alignment Network

> **Detecting audio-visual temporal alignment using spiking neural networks and coincidence detection — no attention mechanisms required.**

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📋 Table of Contents

- [Problem Motivation](#-problem-motivation)
- [Biological Inspiration](#-biological-inspiration)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Setup](#-setup)
- [Quick Start](#-quick-start)
- [Training](#-training)
- [Evaluation](#-evaluation)
- [Experiments & Ablations](#-experiments--ablations)
- [Configuration](#-configuration)
- [Results](#-results)
- [Future Work](#-future-work)
- [Citation](#-citation)

---

## 🎯 Problem Motivation

**Cross-modal temporal alignment** is a fundamental problem in multimodal understanding: given a video stream and an audio stream, are they synchronized? This has applications in:

- **Lip-sync detection** — Is the audio matching the speaker's lip movements?
- **Audio-visual event detection** — Does the sound of a clap match the visual action?
- **Deepfake detection** — Misaligned audio is a strong indicator of manipulated video.
- **Accessibility** — Automatic subtitle synchronization.

**Current approaches** rely on transformer-based attention mechanisms, which are:
- Computationally expensive (O(n²) in sequence length)
- Energy-hungry (unsuitable for edge deployment)
- Biologically implausible

**Our approach** uses **Spiking Neural Networks (SNNs)** with **coincidence detection** — a mechanism directly inspired by how the brain detects temporal synchrony between sensory modalities.

---

## 🧬 Biological Inspiration

The CMSAN architecture is inspired by the **medial superior olive (MSO)** circuit in the auditory brainstem:

```
                    🧠 Biological Circuit (MSO)
    ╔══════════════════════════════════════════════════════╗
    ║                                                      ║
    ║    Left Ear ──► Excitatory ──┐                       ║
    ║                              ├──► Coincidence        ║
    ║    Right Ear ──► Excitatory ──┘    Detector Neuron   ║
    ║                                        │             ║
    ║                              Inhibitory Interneuron  ║
    ║                                        │             ║
    ║                                   Fires when         ║
    ║                                inputs ALIGN          ║
    ║                                 in time!             ║
    ╚══════════════════════════════════════════════════════╝
```

**Key biological principles used:**

| Principle | Biological System | CMSAN Implementation |
|---|---|---|
| Rate coding | Visual cortex | Vision encoder (firing rate ∝ feature intensity) |
| Temporal coding | Auditory nerve | Audio encoder (spike timing encodes features) |
| Burst coding | Thalamic relay | Text encoder (salient features → spike bursts) |
| Coincidence detection | MSO circuit | Temporal alignment layer |
| Lateral inhibition | Inhibitory interneurons | Sharpens temporal selectivity |

---

## 🏗 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         CMSAN Architecture                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────┐     ┌───────────────┐                              │
│  │  Vision   │     │ Vision Encoder │     ┌──────────────────┐   │
│  │ Features  │────►│ (Rate Coding)  │────►│                  │   │
│  │ [B,T,512] │     │ → Spikes       │     │   Temporal       │   │
│  └──────────┘     └───────────────┘     │   Alignment      │   │
│                                          │   Layer           │   │
│                                          │                  │──►│ Classifier ──► Aligned?
│  ┌──────────┐     ┌───────────────┐     │  • Coincidence   │   │   (0 or 1)
│  │  Audio    │     │ Audio Encoder  │     │    Detection     │   │
│  │ Features  │────►│ (Temporal Cod) │────►│  • Lateral       │   │
│  │ [B,T,128] │     │ → Spikes       │     │    Inhibition    │   │
│  └──────────┘     └───────────────┘     │  • Temporal      │   │
│                                          │    Readout       │   │
│  ┌──────────┐     ┌───────────────┐     │                  │   │
│  │  Text     │     │ Text Encoder   │     └──────────────────┘   │
│  │(optional) │────►│ (Burst Coding) │──┘                         │
│  └──────────┘     └───────────────┘                              │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

**Core Innovation — Coincidence Detection:**

```
Time ──────────────────────────────────────►

Vision Spikes:   │  │     │  │  │     │  │
                 ┊  ┊     ┊  ┊  ┊     ┊  ┊
Audio Spikes:    │  │     │  │  │     │  │    ← ALIGNED: spikes co-occur
                 ┊  ┊     ┊  ┊  ┊     ┊  ┊
Coincidence:     ▲  ▲     ▲  ▲  ▲     ▲  ▲   ← Detector FIRES!

---

Vision Spikes:   │  │     │  │  │     │  │
                 ┊  ┊     ┊  ┊  ┊     ┊  ┊
Audio Spikes:       │  │     │     │  │       ← MISALIGNED: timing differs
                 ┊  ┊     ┊  ┊  ┊     ┊  ┊
Coincidence:                                   ← Detector stays SILENT
```

---

## 📁 Project Structure

```
cmsan/
│
├── configs/                    # YAML configuration files
│   ├── default.yaml           # Full default configuration
│   ├── model.yaml             # Model architecture settings
│   └── training.yaml          # Training hyperparameters
│
├── data/                       # Data pipeline
│   ├── __init__.py
│   ├── dataset.py             # Dummy + real dataset classes
│   ├── preprocessing.py       # Audio & vision preprocessing
│   └── loaders.py             # DataLoader factory
│
├── models/                     # Neural network modules
│   ├── __init__.py
│   ├── neurons.py             # LIF neuron + surrogate gradients
│   ├── encoders.py            # Vision/audio/text spike encoders
│   ├── alignment.py           # ★ Coincidence detection (core!)
│   ├── network.py             # Full CMSAN + baseline models
│   └── utils.py               # Model utilities
│
├── training/                   # Training pipeline
│   ├── __init__.py
│   ├── trainer.py             # Training loop + checkpointing
│   ├── loss.py                # Alignment loss + spike regularization
│   └── metrics.py             # Accuracy, F1, spike stats, latency
│
├── evaluation/                 # Evaluation & visualization
│   ├── __init__.py
│   ├── evaluate.py            # Test evaluation pipeline
│   └── visualization.py       # Raster plots, heatmaps, overlap graphs
│
├── experiments/                # Experiment management
│   ├── __init__.py
│   ├── run_experiment.py      # End-to-end experiment runner
│   └── ablation.py            # Systematic ablation studies
│
├── notebooks/
│   └── exploratory.ipynb      # Interactive exploration notebook
│
├── tests/                      # Unit tests
│   ├── test_model.py          # Model component tests
│   └── test_data.py           # Data pipeline tests
│
├── scripts/
│   ├── train.sh               # Training launch script
│   └── eval.sh                # Evaluation launch script
│
├── requirements.txt
├── README.md                   # This file
└── main.py                     # CLI entry point
```

---

## 🛠 Setup

### Prerequisites

- Python 3.8+
- PyTorch 2.0+
- CUDA (optional, for GPU training)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/cmsan.git
cd cmsan

# Create virtual environment
python -m venv venv
source venv/bin/activate   # Linux/Mac
# venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt
```

### Verify Installation

```bash
# Run smoke test
python main.py --mode test --epochs 2

# Run unit tests
pytest tests/ -v
```

---

## 🚀 Quick Start

```bash
# Train the CMSAN model on dummy data (takes ~5 min)
python main.py --mode train --epochs 20

# Train with custom settings
python main.py --mode train --epochs 50 --batch-size 64 --lr 0.001

# Train the baseline (no alignment layer) for comparison
python main.py --mode train --model baseline --epochs 20
```

---

## 🏋️ Training

### Basic Training

```bash
python main.py --mode train --config configs/default.yaml
```

### Advanced Training

```bash
# Custom experiment with name
python experiments/run_experiment.py \
    --config configs/default.yaml \
    --model cmsan \
    --name my_experiment \
    --epochs 100

# Using shell script
bash scripts/train.sh --epochs 100 --name production_run
```

### Training Features

- ✅ Config-driven (YAML)
- ✅ Automatic checkpointing (best + periodic)
- ✅ TensorBoard logging
- ✅ Early stopping
- ✅ Learning rate scheduling (cosine, step, plateau)
- ✅ Gradient clipping
- ✅ Spike activity regularization

### Monitor Training

```bash
# Launch TensorBoard
tensorboard --logdir logs/
```

---

## 📊 Evaluation

```bash
# Evaluate the best model
python main.py --mode eval --checkpoint checkpoints/best_model.pt

# Using shell script
bash scripts/eval.sh --checkpoint checkpoints/best_model.pt
```

### Metrics Reported

| Metric | Description |
|---|---|
| Accuracy | Overall classification accuracy |
| Precision | Positive predictive value |
| Recall | Sensitivity / true positive rate |
| F1 Score | Harmonic mean of precision and recall |
| Spike Rate | Mean firing rate per modality |
| Active Neurons | Fraction of non-silent neurons |
| Latency | Inference time per batch |

---

## 🧪 Experiments & Ablations

### Run All Ablations

```bash
python main.py --mode ablation

# Or specific ablation
python experiments/ablation.py --ablation alignment --epochs 20
```

### Ablation Studies

| Ablation | What it Tests |
|---|---|
| `alignment` | CMSAN vs. baseline (with/without alignment layer) |
| `encoding` | Temporal vs. rate coding for audio |
| `window` | Coincidence window size (1, 3, 5, 7 timesteps) |
| `readout` | Temporal readout strategy (mean, max, last) |

---

## ⚙️ Configuration

All settings are controlled via YAML files in `configs/`.

### Key Parameters

```yaml
model:
  neuron:
    threshold: 1.0       # Spike threshold voltage
    decay: 0.9           # Membrane decay (beta)
    surrogate:
      function: "fast_sigmoid"  # Surrogate gradient type
      slope: 25.0               # Gradient steepness

  alignment:
    coincidence_window: 3       # Temporal tolerance (timesteps)
    num_coincidence_neurons: 64 # Detector neurons
    use_lateral_inhibition: true

training:
  epochs: 100
  learning_rate: 1.0e-3
  loss:
    spike_regularization: 0.01  # Spike rate penalty
    temporal_weight: 0.1        # Temporal consistency penalty
```

---

## 📈 Results

### Expected Output (Dummy Dataset)

After training for 50 epochs on the synthetic dataset:

```
Evaluation Results:
  Accuracy:  0.85 - 0.95
  Precision: 0.84 - 0.94
  Recall:    0.86 - 0.96
  F1 Score:  0.85 - 0.95
  Spike Stats:
    vision_spikes_rate:  0.15 - 0.25
    audio_spikes_rate:   0.10 - 0.20
    coincidence_rate:    0.05 - 0.15
```

### Visualizations Generated

- **Spike raster plots**: Individual neuron activity patterns
- **Alignment heatmaps**: Coincidence neuron activation over time
- **Temporal overlap**: Cross-modal spike synchrony analysis
- **Training curves**: Loss and accuracy progression
- **Confusion matrices**: Classification performance breakdown

---

## 🔮 Future Work

- [ ] **Real dataset integration**: LRS2, VoxCeleb, AVSpeech
- [ ] **STDP learning**: Online spike-timing-dependent plasticity
- [ ] **Neuromorphic hardware**: Deployment on Loihi / SpiNNaker
- [ ] **Multi-modal fusion**: More than two modalities
- [ ] **Temporal precision**: Sub-timestep spike timing
- [ ] **Energy benchmarking**: Comparison against transformer baselines
- [ ] **Streaming inference**: Online processing for real-time applications
- [ ] **Spiking attention hybrid**: Combine coincidence detection with sparse attention

---

## 📚 References

1. Neftci, E.O., Mostafa, H., & Zenke, F. (2019). *Surrogate Gradient Learning in Spiking Neural Networks*. IEEE Signal Processing Magazine.
2. Carr, C.E. & Konishi, M. (1990). *A circuit for detection of interaural time differences in the brain stem of the barn owl*. J. Neuroscience.
3. Gerstner, W. et al. (2014). *Neuronal Dynamics: From Single Neurons to Networks*. Cambridge University Press.
4. Zenke, F. & Ganguli, S. (2018). *SuperSpike: Supervised Learning in Multilayer Spiking Neural Networks*. Neural Computation.

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

<p align="center">
  <b>CMSAN</b> — Aligning modalities through spikes, not attention. 🧠⚡
</p>
