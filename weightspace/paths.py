"""Every file location used by the project, in one place.

Three roots, each overridable with an environment variable:

  WS_DATA     datasets in torchvision's raw layout (default: <repo>/data)
              FashionMNIST/raw, MNIST/raw, KMNIST/raw, EMNIST/raw, cifar-10-batches-py
              -> run `python scripts/download_data.py` once.
  WS_WORK     heavy outputs that are NOT committed: model zoos, trained generators,
              generated weight vectors (default: <repo>/work; ~30 GB after every study)
  WS_RESULTS  run records: experiments.jsonl, logs, summaries (default: <repo>/results_repro).
              The committed record of the original runs is <repo>/results; point WS_RESULTS
              there only to add to it on purpose.

WS_SMOKE=1 switches every study to tiny step counts (where the study supports it) and redirects
outputs to <work>/_smoke and <repo>/results_smoke, so a pipeline can be tested in minutes without
touching the real results.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SMOKE = bool(os.environ.get("WS_SMOKE"))

DATA_DIR = Path(os.environ.get("WS_DATA", ROOT / "data"))
WORK_DIR = Path(os.environ.get("WS_WORK", ROOT / "work"))
RESULTS_DIR = Path(os.environ.get("WS_RESULTS", ROOT / "results_repro"))
if SMOKE:
    WORK_DIR = WORK_DIR / "_smoke"
    RESULTS_DIR = ROOT / "results_smoke"


def work(*parts: str) -> Path:
    """<work>/<parts...>, created if needed."""
    p = WORK_DIR.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def results(*parts: str) -> Path:
    """<results>/<parts...>, created if needed."""
    p = RESULTS_DIR.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def data(*parts: str) -> Path:
    """<data>/<parts...> (not created: data must be downloaded first)."""
    return DATA_DIR.joinpath(*parts)


# ---- the locations each study uses (one line each, so the layout is easy to see) ----------------
# generation/families (G1): the 10-network Fashion-MNIST zoo and the five generator families.
# The zoo-scale study (G3) and the distinct-samples study (G5) re-run the same scripts on other zoos
# by pointing WS_FAMILIES_DIR at a zoo "condition" folder and WS_LOG at their own results file.
FAMILIES_DIR = Path(os.environ["WS_FAMILIES_DIR"]) if os.environ.get("WS_FAMILIES_DIR") else WORK_DIR / "generation" / "families"
FAMILIES_RESULTS = RESULTS_DIR / "generation" / "families"
DATASETS_WORK = WORK_DIR / "generation" / "datasets"              # G2 zoos (ckpt/) and generated weights (gen/)
DATASETS_RESULTS = RESULTS_DIR / "generation" / "datasets"
ZOO_SCALE_WORK = WORK_DIR / "generation" / "zoo_scale"            # G3: zoo200_raw.pt + one folder per condition
ZOO_SCALE_RESULTS = RESULTS_DIR / "generation" / "zoo_scale"
CONV_WORK = WORK_DIR / "generation" / "conv_scaling"              # G4 CNN / CIFAR zoos and generators
CONV_RESULTS = RESULTS_DIR / "generation" / "conv_scaling"
DISTINCT_RESULTS = RESULTS_DIR / "generation" / "distinct_samples"  # G5
REPR_WORK = WORK_DIR / "representation"                          # R1/R2 hyperparameter-varied zoos
REPR_MLP_RESULTS = RESULTS_DIR / "representation" / "mlp"         # R1
REPR_CNN_RESULTS = RESULTS_DIR / "representation" / "cnn"         # R2
MERGE_WORK = WORK_DIR / "generalization" / "merging"              # X1
MERGE_RESULTS = RESULTS_DIR / "generalization" / "merging"
SUBSETS_WORK = WORK_DIR / "generalization" / "class_subsets"      # X3
SUBSETS_RESULTS = RESULTS_DIR / "generalization" / "class_subsets"
COMPRESSION_RESULTS = RESULTS_DIR / "compression"                # C1
STATS_RESULTS = RESULTS_DIR / "statistics"                       # S1
