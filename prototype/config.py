"""P0 prototype - central configuration: contrastive autoencoder + latent diffusion over MLP weights.

Everything that other modules need to agree on (paths, the target MLP architecture,
device selection) lives here so there is a single source of truth.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Same three roots as the main package (weightspace/paths.py), so the prototype shares the
# downloaded Fashion-MNIST files and keeps heavy outputs out of the repository.
REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = Path(os.environ.get("WS_DATA", REPO_ROOT / "data"))      # torchvision root: <data>/FashionMNIST/raw
_WORK = Path(os.environ.get("WS_WORK", REPO_ROOT / "work")) / "prototype"
ZOO_DIR = _WORK / "model_zoo"                                         # saved zoo tensors + metadata
CKPT_DIR = _WORK / "checkpoints"                                      # autoencoders, diffusion models
RESULTS_DIR = Path(os.environ.get("WS_RESULTS", REPO_ROOT / "results_repro")) / "prototype"   # figures, summaries, generated_*.pt

for _d in (RAW_DIR, ZOO_DIR, CKPT_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Consolidated zoo artifacts
ZOO_WEIGHTS = ZOO_DIR / "zoo_weights.pt"        # dict: weights [N,D], metadata
ZOO_ALIGNED = ZOO_DIR / "zoo_aligned.pt"        # dict: aligned weights [N,D]
ZOO_METADATA_CSV = ZOO_DIR / "metadata.csv"

# ---------------------------------------------------------------------------
# Target MLP architecture (what we generate parameters for)
# ---------------------------------------------------------------------------
INPUT_DIM = 784          # 28*28 FashionMNIST
HIDDEN_DIMS = (128, 64, 32)
OUTPUT_DIM = 10
LAYER_SIZES = (INPUT_DIM, *HIDDEN_DIMS, OUTPUT_DIM)  # (784,128,64,32,10)

# ---------------------------------------------------------------------------
# Zoo generation
# ---------------------------------------------------------------------------
N_MODELS = 300
ZOO_BATCH_SIZE = 128
# Diversity levers. LR alone leaves a FashionMNIST MLP at ~86% regardless, so we
# also vary the number of epochs and the fraction of training data each model
# sees. This produces a genuine ~0.70-0.90 accuracy spread (functional variation
# the contrastive objective can organize around). lr >= 1e-1 diverges, so it is
# excluded.
LEARNING_RATES = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
EPOCH_CHOICES = (1, 2, 3, 4, 5, 6, 8, 10, 12)
FRAC_CHOICES = (0.05, 0.1, 0.25, 0.5, 1.0)

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


DEVICE = get_device()

# Reproducibility seed offset so zoo/AE/diffusion seeds don't collide
GLOBAL_SEED = 0
