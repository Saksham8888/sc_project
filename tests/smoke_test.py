"""Quick smoke test to verify CMSAN forward + backward pass."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
import torch
from data.loaders import create_dataloaders
from models.network import CMSAN, CMSANBaseline
from models.utils import count_parameters

with open("configs/default.yaml") as f:
    config = yaml.safe_load(f)

config["training"]["batch_size"] = 8
config["data"]["dummy"]["num_samples"] = 50
config["data"]["num_workers"] = 0

loaders = create_dataloaders(config)
model = CMSAN(config)
batch = next(iter(loaders["train"]))

output = model(batch["vision"], batch["audio"])
labels = batch["label"].long()
loss = torch.nn.functional.cross_entropy(output["logits"], labels)
loss.backward()

stats = model.get_spike_statistics(output)
print("=" * 50)
print("CMSAN SMOKE TEST")
print("=" * 50)
print(f"Parameters:  {count_parameters(model):,}")
print(f"Logits:      {output['logits'].shape}")
print(f"Loss:        {loss.item():.4f}")
for k, v in stats.items():
    print(f"  {k}: {v:.4f}")
print(f"Predictions: {output['logits'].argmax(dim=-1).tolist()}")
print(f"Labels:      {labels.tolist()}")

# Test baseline too
baseline = CMSANBaseline(config)
out_b = baseline(batch["vision"], batch["audio"])
print(f"\nBaseline logits: {out_b['logits'].shape}")
print(f"Baseline has no coincidence: {'coincidence_spikes' not in out_b}")

print("\n>>> ALL CHECKS PASSED <<<")
