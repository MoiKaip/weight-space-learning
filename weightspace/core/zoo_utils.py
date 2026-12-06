"""Helpers for the studies that analyse the Fashion-MNIST zoos: representation (R1) and compression/combination (C1).

  R1 representation  - do weights encode a network's behaviour and history, better than chance?
  C1 compression     - accuracy vs compression ratio, per-model and zoo-level (weight-space) methods
  C1 combination     - many-model weight averaging ("soups") vs ensembles
WS_SMOKE=1 = tiny runs into a separate folder.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

from weightspace import paths
from weightspace.core.mlp import (D_PARAMS, DEVICE, PARAM_SPEC, batched_forward, eval_vectors, load_data,  # noqa: F401
                                  pack, unpack)
from weightspace.core.alignment import apply_perm, weight_matching  # noqa: F401

SMOKE = paths.SMOKE
WORK = paths.REPR_WORK                    # the 400-run hyperparameter zoo (repzoo.pt)
RES = paths.REPR_MLP_RESULTS              # rep_results.json
WORK.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)
ZOO200 = paths.ZOO_SCALE_WORK / "zoo200_raw.pt"   # the 200-network zoo built by the zoo-scale study (G3)
BAR = 0.89027
FP32_BYTES = D_PARAMS * 4                             # 437,544 bytes per uncompressed classifier


def say(s):
    print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)


def save_json(obj, name, folder=None):
    folder = Path(folder) if folder else RES
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps(obj, indent=1), encoding="utf-8")


def fwd_each(V, x):
    """Per-model inputs: V [B, D], x [B, N, 784] -> logits [B, N, 10]."""
    p = unpack(V)
    h = torch.relu(torch.einsum("bnd,bhd->bnh", x, p["W1"]) + p["b1"][:, None])
    h = torch.relu(torch.einsum("bnd,bhd->bnh", h, p["W2"]) + p["b2"][:, None])
    return torch.einsum("bnd,bhd->bnh", h, p["W3"]) + p["b3"][:, None]

