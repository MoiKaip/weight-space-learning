"""Step 1: build the model zoo.

Trains N_MODELS SmallMLPs on FashionMNIST with varying seed and learning rate,
then saves every model's flattened weight vector plus metadata (accuracy, lr, seed).

For speed the whole FashionMNIST train/test set is loaded once onto the GPU and
trained with manual mini-batching (no DataLoader overhead) -- each tiny MLP then
trains in a couple of seconds.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms

from config import (DEVICE, EPOCH_CHOICES, FRAC_CHOICES, LEARNING_RATES,
                    N_MODELS, RAW_DIR, ZOO_BATCH_SIZE, ZOO_METADATA_CSV,
                    ZOO_WEIGHTS)
from model import WEIGHT_DIM, SmallMLP, flatten_model


def load_fashionmnist_to_device(device):
    """Return (X_train, y_train, X_test, y_test) as tensors on `device`.

    Images are flattened to 784 and normalized with the standard FashionMNIST
    mean/std. The whole dataset fits comfortably in GPU memory (~180 MB).
    """
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train = datasets.FashionMNIST(str(RAW_DIR), train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(str(RAW_DIR), train=False, download=True, transform=tf)

    def stack(ds):
        X = torch.stack([ds[i][0] for i in range(len(ds))]).reshape(len(ds), -1)
        y = torch.tensor([ds[i][1] for i in range(len(ds))], dtype=torch.long)
        return X.to(device), y.to(device)

    Xtr, ytr = stack(train)
    Xte, yte = stack(test)
    return Xtr, ytr, Xte, yte


@torch.no_grad()
def evaluate(model, X, y, batch=4096):
    model.eval()
    correct = 0
    for i in range(0, X.shape[0], batch):
        logits = model(X[i:i + batch])
        correct += (logits.argmax(1) == y[i:i + batch]).sum().item()
    return correct / X.shape[0]


def train_one(seed, lr, epochs, frac, Xtr, ytr, Xte, yte, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SmallMLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # each model sees a (seeded) random subset of the training data
    n_all = Xtr.shape[0]
    n = max(ZOO_BATCH_SIZE, int(n_all * frac))
    subset = torch.randperm(n_all, device=device)[:n]
    Xs, ys = Xtr[subset], ytr[subset]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, ZOO_BATCH_SIZE):
            idx = perm[i:i + ZOO_BATCH_SIZE]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(Xs[idx]), ys[idx])
            loss.backward()
            opt.step()
    acc = evaluate(model, Xte, yte)
    train_acc = evaluate(model, Xs, ys)
    return model, acc, train_acc


def main():
    device = DEVICE
    print(f"Device: {device}  |  WEIGHT_DIM = {WEIGHT_DIM}")
    print("Loading FashionMNIST...")
    Xtr, ytr, Xte, yte = load_fashionmnist_to_device(device)
    print(f"  train {tuple(Xtr.shape)}  test {tuple(Xte.shape)}")

    weights = torch.empty(N_MODELS, WEIGHT_DIM, dtype=torch.float32)
    rows = []
    t0 = time.time()
    rng = np.random.default_rng(1234)  # chooses hyperparameters reproducibly
    for seed in range(N_MODELS):
        lr = float(rng.choice(LEARNING_RATES))
        epochs = int(rng.choice(EPOCH_CHOICES))
        frac = float(rng.choice(FRAC_CHOICES))
        model, acc, train_acc = train_one(seed, lr, epochs, frac,
                                          Xtr, ytr, Xte, yte, device)
        weights[seed] = flatten_model(model).detach().cpu()
        rows.append(dict(model_id=seed, seed=seed, lr=lr, epochs=epochs,
                         frac=frac, test_acc=acc, train_acc=train_acc))
        if (seed + 1) % 20 == 0 or seed == 0:
            el = time.time() - t0
            print(f"  [{seed + 1:3d}/{N_MODELS}] lr={lr:.0e} ep={epochs:2d} "
                  f"frac={frac:.2f} test_acc={acc:.4f}  "
                  f"({el:.0f}s, {el / (seed + 1):.2f}s/model)")

    meta = pd.DataFrame(rows)
    meta.to_csv(ZOO_METADATA_CSV, index=False)
    torch.save({
        "weights": weights,                       # [N, D] float32, raw (unaligned)
        "model_id": meta["model_id"].to_numpy(),
        "seed": meta["seed"].to_numpy(),
        "lr": meta["lr"].to_numpy(),
        "epochs": meta["epochs"].to_numpy(),
        "frac": meta["frac"].to_numpy(),
        "test_acc": meta["test_acc"].to_numpy(),
        "train_acc": meta["train_acc"].to_numpy(),
        "weight_dim": WEIGHT_DIM,
    }, ZOO_WEIGHTS)

    print(f"\nSaved {N_MODELS} models -> {ZOO_WEIGHTS}")
    print(f"Metadata -> {ZOO_METADATA_CSV}")
    print("\nTest-accuracy distribution:")
    a = meta["test_acc"].to_numpy()
    print(f"  min={a.min():.3f}  max={a.max():.3f}  mean={a.mean():.3f}  std={a.std():.3f}")
    for lo, hi in [(0, .6), (.6, .75), (.75, .82), (.82, .86), (.86, .90), (.90, 1.0)]:
        c = int(((a >= lo) & (a < hi)).sum())
        print(f"  [{lo:.2f},{hi:.2f}): {c:3d}  {'#' * (c // 2)}")


if __name__ == "__main__":
    main()
