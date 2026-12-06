"""Download every dataset the project uses into <data> (default <repo>/data; override with WS_DATA).

    python scripts/download_data.py            # all six datasets (~2.7 GB on disk, mostly EMNIST)
    python scripts/download_data.py fmnist     # only some: fmnist mnist kmnist emnist cifar10

Layout (torchvision's own; the code reads these files directly):
    FashionMNIST/raw/  MNIST/raw/  KMNIST/raw/  EMNIST/raw/  cifar-10-batches-py/

Behind a TLS-intercepting proxy, point SSL_CERT_FILE at a CA bundle that includes the proxy's
certificate before running this.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torchvision.datasets as tvd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("WS_DATA", ROOT / "data"))

SETS = {
    "fmnist": lambda: [tvd.FashionMNIST(str(DATA), train=t, download=True) for t in (True, False)],
    "mnist": lambda: [tvd.MNIST(str(DATA), train=t, download=True) for t in (True, False)],
    "kmnist": lambda: [tvd.KMNIST(str(DATA), train=t, download=True) for t in (True, False)],
    # one EMNIST download contains every split; 'letters' and 'balanced' are the ones used
    "emnist": lambda: [tvd.EMNIST(str(DATA), split="balanced", train=t, download=True) for t in (True, False)],
    "cifar10": lambda: [tvd.CIFAR10(str(DATA), train=t, download=True) for t in (True, False)],
}

CHECK = {
    "fmnist": DATA / "FashionMNIST" / "raw" / "train-images-idx3-ubyte",
    "mnist": DATA / "MNIST" / "raw" / "train-images-idx3-ubyte",
    "kmnist": DATA / "KMNIST" / "raw" / "train-images-idx3-ubyte",
    "emnist": DATA / "EMNIST" / "raw" / "emnist-letters-train-images-idx3-ubyte",
    "cifar10": DATA / "cifar-10-batches-py" / "data_batch_1",
}


def main():
    wanted = sys.argv[1:] or list(SETS)
    DATA.mkdir(parents=True, exist_ok=True)
    for name in wanted:
        if name not in SETS:
            raise SystemExit(f"unknown dataset {name!r}; choose from {', '.join(SETS)}")
        print(f"{name:8s} -> {DATA}", flush=True)
        SETS[name]()
        print(f"{name:8s} {'ok' if CHECK[name].exists() else 'MISSING ' + str(CHECK[name])}", flush=True)


if __name__ == "__main__":
    main()
