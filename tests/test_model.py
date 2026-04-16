"""
CMSAN Unit Tests - Model Components
=====================================

Tests for spiking neurons, encoders, alignment layer, and full network.
Validates shapes, forward pass execution, and gradient flow.
"""

import sys
from pathlib import Path

import pytest
import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
from models.neurons import LIFNeuron, LIFLayer, get_spike_function
from models.encoders import VisionEncoder, AudioEncoder, TextEncoder
from models.alignment import CoincidenceDetector, TemporalAlignmentLayer
from models.network import CMSAN, CMSANBaseline
from models.utils import count_parameters, compute_spike_statistics


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def default_config():
    """Load default configuration for tests."""
    config_path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    if config_path.exists():
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    # Fallback minimal config
    return {
        "project": {"seed": 42, "device": "cpu"},
        "model": {
            "neuron": {
                "type": "lif",
                "threshold": 1.0,
                "decay": 0.9,
                "reset": "subtract",
                "surrogate": {
                    "enabled": True,
                    "function": "fast_sigmoid",
                    "slope": 25.0,
                },
            },
            "encoders": {
                "vision": {
                    "method": "rate",
                    "input_dim": 64,
                    "hidden_dim": 32,
                    "spike_dim": 16,
                    "num_steps": 10,
                },
                "audio": {
                    "method": "temporal",
                    "input_dim": 32,
                    "hidden_dim": 32,
                    "spike_dim": 16,
                    "num_steps": 10,
                },
                "text": {
                    "enabled": False,
                    "method": "burst",
                    "input_dim": 32,
                    "hidden_dim": 32,
                    "spike_dim": 16,
                    "num_steps": 10,
                },
            },
            "alignment": {
                "spike_dim": 16,
                "coincidence_window": 2,
                "num_coincidence_neurons": 8,
                "sync_threshold": 0.5,
                "use_lateral_inhibition": True,
                "readout": "mean",
            },
            "classifier": {
                "hidden_dim": 16,
                "num_classes": 2,
                "dropout": 0.1,
            },
        },
    }


@pytest.fixture
def batch_size():
    return 4


@pytest.fixture
def num_steps():
    return 10


# =============================================================================
# Test: Surrogate Gradient Functions
# =============================================================================

class TestSurrogateGradients:
    """Test surrogate gradient spike functions."""

    def test_fast_sigmoid_forward(self):
        """Test that fast sigmoid produces binary output."""
        fn = get_spike_function("fast_sigmoid")
        membrane = torch.randn(4, 16)
        spikes = fn.apply(membrane, 0.0, 25.0)
        assert set(spikes.unique().tolist()).issubset({0.0, 1.0})

    def test_fast_sigmoid_backward(self):
        """Test that surrogate gradient flows backward."""
        fn = get_spike_function("fast_sigmoid")
        membrane = torch.randn(4, 16, requires_grad=True)
        spikes = fn.apply(membrane, 0.5, 25.0)
        loss = spikes.sum()
        loss.backward()
        assert membrane.grad is not None
        assert not torch.all(membrane.grad == 0)

    def test_all_surrogates_registered(self):
        """Test all surrogate functions are available."""
        for name in ["fast_sigmoid", "arctan", "straight_through"]:
            fn = get_spike_function(name)
            assert fn is not None

    def test_unknown_surrogate_raises(self):
        """Test that unknown name raises ValueError."""
        with pytest.raises(ValueError):
            get_spike_function("nonexistent")


# =============================================================================
# Test: LIF Neuron
# =============================================================================

class TestLIFNeuron:
    """Test Leaky Integrate-and-Fire neuron."""

    def test_basic_forward(self, batch_size):
        """Test LIF neuron produces spikes and membrane potential."""
        neuron = LIFNeuron(threshold=1.0, decay=0.9)
        current = torch.ones(batch_size, 16) * 1.5
        spikes, membrane = neuron(current)
        assert spikes.shape == (batch_size, 16)
        assert membrane.shape == (batch_size, 16)

    def test_zero_input_no_spikes(self, batch_size):
        """Test that zero input produces no spikes."""
        neuron = LIFNeuron(threshold=1.0, decay=0.9)
        current = torch.zeros(batch_size, 16)
        spikes, membrane = neuron(current)
        assert spikes.sum() == 0

    def test_subtract_reset(self, batch_size):
        """Test that subtract reset preserves residual potential."""
        neuron = LIFNeuron(threshold=1.0, decay=0.9, reset_mode="subtract")
        current = torch.ones(batch_size, 16) * 1.5
        spikes, membrane = neuron(current)
        # After spiking, membrane = 1.5 - 1.0 = 0.5
        spiked = spikes.bool()
        if spiked.any():
            assert torch.allclose(
                membrane[spiked],
                torch.tensor(0.5),
                atol=1e-5,
            )

    def test_zero_reset(self, batch_size):
        """Test that zero reset clears membrane."""
        neuron = LIFNeuron(threshold=1.0, decay=0.9, reset_mode="zero")
        current = torch.ones(batch_size, 16) * 1.5
        spikes, membrane = neuron(current)
        spiked = spikes.bool()
        if spiked.any():
            assert torch.allclose(
                membrane[spiked],
                torch.tensor(0.0),
                atol=1e-5,
            )

    def test_learnable_decay(self, batch_size):
        """Test that learnable decay is parameterized."""
        neuron = LIFNeuron(decay=0.9, learnable_decay=True)
        assert hasattr(neuron, "decay_logit")
        assert neuron.decay_logit is not None
        assert neuron.decay_logit.requires_grad


# =============================================================================
# Test: LIF Layer
# =============================================================================

class TestLIFLayer:
    """Test fully-connected LIF layer."""

    def test_static_input(self, batch_size, num_steps):
        """Test LIF layer with static (2D) input."""
        layer = LIFLayer(in_features=32, out_features=16, num_steps=num_steps)
        x = torch.randn(batch_size, 32)
        spikes = layer(x)
        assert spikes.shape == (batch_size, num_steps, 16)

    def test_temporal_input(self, batch_size, num_steps):
        """Test LIF layer with temporal (3D) input."""
        layer = LIFLayer(in_features=32, out_features=16, num_steps=num_steps)
        x = torch.randn(batch_size, num_steps, 32)
        spikes = layer(x)
        assert spikes.shape == (batch_size, num_steps, 16)

    def test_gradient_flow(self, batch_size, num_steps):
        """Test that gradients flow through the LIF layer."""
        layer = LIFLayer(in_features=32, out_features=16, num_steps=num_steps)
        x = torch.randn(batch_size, 32, requires_grad=True)
        spikes = layer(x)
        loss = spikes.sum()
        loss.backward()
        assert x.grad is not None

    def test_return_membrane(self, batch_size, num_steps):
        """Test membrane potential return."""
        layer = LIFLayer(in_features=32, out_features=16, num_steps=num_steps)
        x = torch.randn(batch_size, 32)
        spikes, membrane = layer(x, return_membrane=True)
        assert membrane.shape == (batch_size, num_steps, 16)


# =============================================================================
# Test: Encoders
# =============================================================================

class TestEncoders:
    """Test modality-specific spike encoders."""

    def test_vision_encoder_2d(self, batch_size):
        """Test vision encoder with static features."""
        enc = VisionEncoder(input_dim=64, hidden_dim=32, spike_dim=16, num_steps=10)
        x = torch.randn(batch_size, 64)
        spikes = enc(x)
        assert spikes.shape == (batch_size, 10, 16)

    def test_vision_encoder_3d(self, batch_size):
        """Test vision encoder with temporal features."""
        enc = VisionEncoder(input_dim=64, hidden_dim=32, spike_dim=16, num_steps=10)
        x = torch.randn(batch_size, 10, 64)
        spikes = enc(x)
        assert spikes.shape == (batch_size, 10, 16)

    def test_audio_encoder_2d(self, batch_size):
        """Test audio encoder with static features."""
        enc = AudioEncoder(input_dim=32, hidden_dim=32, spike_dim=16, num_steps=10)
        x = torch.randn(batch_size, 32)
        spikes = enc(x)
        assert spikes.shape == (batch_size, 10, 16)

    def test_audio_encoder_3d(self, batch_size):
        """Test audio encoder with temporal features."""
        enc = AudioEncoder(input_dim=32, hidden_dim=32, spike_dim=16, num_steps=10)
        x = torch.randn(batch_size, 10, 32)
        spikes = enc(x)
        assert spikes.shape == (batch_size, 10, 16)

    def test_text_encoder(self, batch_size):
        """Test text encoder with embeddings."""
        enc = TextEncoder(input_dim=32, hidden_dim=32, spike_dim=16, num_steps=10)
        x = torch.randn(batch_size, 32)
        spikes = enc(x)
        assert spikes.shape == (batch_size, 10, 16)

    def test_text_encoder_3d(self, batch_size):
        """Test text encoder with sequence input."""
        enc = TextEncoder(input_dim=32, hidden_dim=32, spike_dim=16, num_steps=10)
        x = torch.randn(batch_size, 5, 32)  # 5 tokens
        spikes = enc(x)
        assert spikes.shape == (batch_size, 10, 16)

    def test_encoder_gradient_flow(self, batch_size):
        """Test gradient flow through all encoders."""
        for EncClass, dim in [
            (VisionEncoder, 64),
            (AudioEncoder, 32),
            (TextEncoder, 32),
        ]:
            enc = EncClass(
                input_dim=dim, hidden_dim=32, spike_dim=16, num_steps=10
            )
            x = torch.randn(batch_size, dim, requires_grad=True)
            spikes = enc(x)
            loss = spikes.sum()
            loss.backward()
            assert x.grad is not None, f"{EncClass.__name__} has no gradient"


# =============================================================================
# Test: Alignment Module
# =============================================================================

class TestAlignment:
    """Test coincidence detection and alignment layer."""

    def test_coincidence_detector(self, batch_size, num_steps):
        """Test coincidence detector output shapes."""
        detector = CoincidenceDetector(
            spike_dim=16, num_coincidence_neurons=8, window_size=2
        )
        spikes_a = torch.rand(batch_size, num_steps, 16) > 0.5
        spikes_b = torch.rand(batch_size, num_steps, 16) > 0.5
        spikes_a = spikes_a.float()
        spikes_b = spikes_b.float()

        coincidence_spikes, coincidence_signal = detector(spikes_a, spikes_b)
        assert coincidence_spikes.shape == (batch_size, num_steps, 8)
        assert coincidence_signal.shape == (batch_size, num_steps, 8)

    def test_alignment_layer(self, batch_size, num_steps):
        """Test full alignment layer output."""
        layer = TemporalAlignmentLayer(
            spike_dim=16,
            num_coincidence_neurons=8,
            coincidence_window=2,
            use_lateral_inhibition=True,
            readout="mean",
        )
        spikes_a = (torch.rand(batch_size, num_steps, 16) > 0.5).float()
        spikes_b = (torch.rand(batch_size, num_steps, 16) > 0.5).float()

        output = layer(spikes_a, spikes_b)

        assert "alignment_features" in output
        assert output["alignment_features"].shape == (batch_size, 8)
        assert "coincidence_spikes" in output
        assert "coincidence_signal" in output

    def test_alignment_gradient(self, batch_size, num_steps):
        """Test gradient flow through alignment layer."""
        layer = TemporalAlignmentLayer(
            spike_dim=16, num_coincidence_neurons=8,
        )
        spikes_a = torch.randn(batch_size, num_steps, 16, requires_grad=True)
        spikes_b = torch.randn(batch_size, num_steps, 16, requires_grad=True)

        output = layer(spikes_a, spikes_b)
        loss = output["alignment_features"].sum()
        loss.backward()

        assert spikes_a.grad is not None
        assert spikes_b.grad is not None


# =============================================================================
# Test: Full Network
# =============================================================================

class TestCMSAN:
    """Test full CMSAN model."""

    def test_forward_pass(self, default_config, batch_size):
        """Test complete forward pass."""
        model = CMSAN(default_config)
        v_dim = default_config["model"]["encoders"]["vision"]["input_dim"]
        a_dim = default_config["model"]["encoders"]["audio"]["input_dim"]

        vision = torch.randn(batch_size, v_dim)
        audio = torch.randn(batch_size, a_dim)

        output = model(vision, audio)

        assert "logits" in output
        assert output["logits"].shape == (batch_size, 2)

    def test_backward_pass(self, default_config, batch_size):
        """Test that loss backward works."""
        model = CMSAN(default_config)
        v_dim = default_config["model"]["encoders"]["vision"]["input_dim"]
        a_dim = default_config["model"]["encoders"]["audio"]["input_dim"]

        vision = torch.randn(batch_size, v_dim)
        audio = torch.randn(batch_size, a_dim)
        labels = torch.randint(0, 2, (batch_size,))

        output = model(vision, audio)
        loss = torch.nn.functional.cross_entropy(output["logits"], labels)
        loss.backward()

        # Check that at least some parameters have gradients
        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in model.parameters()
        )
        assert has_grad

    def test_spike_statistics(self, default_config, batch_size):
        """Test spike statistics computation."""
        model = CMSAN(default_config)
        v_dim = default_config["model"]["encoders"]["vision"]["input_dim"]
        a_dim = default_config["model"]["encoders"]["audio"]["input_dim"]

        vision = torch.randn(batch_size, v_dim)
        audio = torch.randn(batch_size, a_dim)

        output = model(vision, audio)
        stats = model.get_spike_statistics(output)

        assert "vision_spikes_rate" in stats
        assert "audio_spikes_rate" in stats

    def test_parameter_count(self, default_config):
        """Test that model has parameters."""
        model = CMSAN(default_config)
        num_params = count_parameters(model)
        assert num_params > 0


class TestCMSANBaseline:
    """Test baseline model without alignment layer."""

    def test_forward_pass(self, default_config, batch_size):
        """Test baseline forward pass."""
        model = CMSANBaseline(default_config)
        v_dim = default_config["model"]["encoders"]["vision"]["input_dim"]
        a_dim = default_config["model"]["encoders"]["audio"]["input_dim"]

        vision = torch.randn(batch_size, v_dim)
        audio = torch.randn(batch_size, a_dim)

        output = model(vision, audio)
        assert "logits" in output
        assert output["logits"].shape == (batch_size, 2)

    def test_no_alignment_output(self, default_config, batch_size):
        """Test that baseline does not produce alignment features."""
        model = CMSANBaseline(default_config)
        v_dim = default_config["model"]["encoders"]["vision"]["input_dim"]
        a_dim = default_config["model"]["encoders"]["audio"]["input_dim"]

        vision = torch.randn(batch_size, v_dim)
        audio = torch.randn(batch_size, a_dim)

        output = model(vision, audio)
        assert "coincidence_spikes" not in output


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
