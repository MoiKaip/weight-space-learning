"""The five 28x28 datasets of the five-dataset study (G2), and helpers shared by G2, X2 and X3.

G2 repeats the best generator recipes from G1 on several datasets.

Every dataset is a 28x28 grayscale task, so the target network keeps the same shape
(784-128-64-k, k = number of classes) and every generator carries over unchanged.

  mnist           handwritten digits                       k=10
  fmnist          Fashion-MNIST (replication of G1)  k=10
  kmnist          Kuzushiji-MNIST, cursive Japanese         k=10
  emnist_letters  EMNIST letters a-z (upper+lower merged)   k=26
  emnist_balanced EMNIST balanced digits+letters            k=47

Splits as in G1: the official training set loses 10,000 images (seed 1234) to a
validation split; the official test set is used only for reporting. Inputs are
standardized with the dataset's own train mean/std.

Heavy files (zoos, generators, generated weights) live in WORK (<work>/generation/datasets);
the run log is results/generation/datasets/experiments.jsonl.
"""
from __future__ import annotations

import datetime
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from weightspace import paths
from weightspace.core.mlp_kclass import (H1, H2, IN, Timer, _read_idx, apply_perm, detokenize, dim, forward, init_vectors,  # noqa: E402,F401
                     pack, positions, spec, token_mask, tokenize, unpack, weight_matching)

RES = paths.DATASETS_RESULTS
SMOKE = paths.SMOKE   # WS_SMOKE=1: tiny step counts, separate folders: for testing the pipeline
WORK = paths.DATASETS_WORK
CK, GEN = WORK / "ckpt", WORK / "gen"
DATAW = paths.DATA_DIR
for _d in (RES, CK, GEN):
    _d.mkdir(parents=True, exist_ok=True)
LOG = RES / ("smoke.jsonl" if SMOKE else "experiments.jsonl")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_EMN = DATAW / "EMNIST" / "raw"
DATASETS = {
    "mnist": dict(k=10, raw=DATAW / "MNIST" / "raw", files=("train", "t10k"), title="MNIST digits",
                  names=[str(i) for i in range(10)]),
    "fmnist": dict(k=10, raw=DATAW / "FashionMNIST" / "raw", files=("train", "t10k"), title="Fashion-MNIST",
                   names=["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]),
    "kmnist": dict(k=10, raw=DATAW / "KMNIST" / "raw", files=("train", "t10k"), title="Kuzushiji-MNIST",
                   names=["o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo"]),
    "emnist_letters": dict(k=26, raw=_EMN, files=("emnist-letters-train", "emnist-letters-test"), offset=-1, transpose=True,
                           title="EMNIST letters", names=[chr(97 + i) for i in range(26)]),
    "emnist_balanced": dict(k=47, raw=_EMN, files=("emnist-balanced-train", "emnist-balanced-test"), transpose=True,
                            title="EMNIST balanced",
                            names=list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ") + list("abdefghnqrt")),
}


def steps_of(n):
    """step count, shrunk in smoke tests"""
    return max(2, n // 100) if SMOKE else n


def ds_k(ds):
    return DATASETS[ds]["k"]


def raw_arrays(ds):
    c = DATASETS[ds]
    out = []
    for f in c["files"]:
        x = _read_idx(c["raw"] / f"{f}-images-idx3-ubyte").reshape(-1, 28, 28)
        if c.get("transpose"):
            x = x.transpose(0, 2, 1)
        y = _read_idx(c["raw"] / f"{f}-labels-idx1-ubyte").astype(np.int64) + c.get("offset", 0)
        out += [np.ascontiguousarray(x.reshape(-1, IN)), y]
    return out  # xtr_u8, ytr, xte_u8, yte


_CACHE = {}


def load(ds):
    if ds in _CACHE:
        return _CACHE[ds]
    xtr, ytr, xte, yte = raw_arrays(ds)
    xtr, xte = xtr.astype(np.float32) / 255., xte.astype(np.float32) / 255.
    perm = np.random.default_rng(1234).permutation(len(xtr))
    va, tr = perm[:10000], perm[10000:]
    mu, sd = xtr[tr].mean(), xtr[tr].std()
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(DEVICE)
    d = dict(xtr=T((xtr[tr] - mu) / sd), ytr=T(ytr[tr]), xva=T((xtr[va] - mu) / sd), yva=T(ytr[va]),
             xte=T((xte - mu) / sd), yte=T(yte), mu=float(mu), sd=float(sd), k=ds_k(ds))
    d["steps_full"] = 20 * (len(tr) // 128) if not SMOKE else 60   # the zoo recipe: 20 epochs at batch 128
    _CACHE[ds] = d
    return d


@torch.no_grad()
def acc_of(V, x, y, k, chunk=16):
    out = []
    for i in range(0, V.shape[0], chunk):
        out.append((forward(V[i:i + chunk].to(DEVICE).float(), x, k).argmax(-1) == y[None]).float().mean(1))
    return torch.cat(out).cpu()


def train_batched(V, d, steps, lr=1e-3, seed=0, chunk=64, snap_every=0, snap_from=0, curve_every=0):
    """B independent Adam runs as one tensor, each with its own minibatches (batch 128).
    Optionally keeps snapshots (fp16, every snap_every steps after snap_from) and a learning curve."""
    k, X, Y = d["k"], d["xtr"], d["ytr"]
    outs, snaps, curves, t_total = [], [], [], 0.0
    for c in range(0, V.shape[0], chunk):
        P = V[c:c + chunk].clone().float().to(DEVICE).requires_grad_(True)
        opt = torch.optim.Adam([P], lr=lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        g = torch.Generator(device=DEVICE).manual_seed(seed + c)
        sn, cv, t_run = [], [], 0.0
        for step in range(1, steps + 1):
            with Timer() as t:
                idx = torch.randint(0, X.shape[0], (P.shape[0], 128), device=DEVICE, generator=g)
                loss = F.cross_entropy(forward(P, X[idx], k).reshape(-1, k), Y[idx].reshape(-1)) * P.shape[0]
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sch.step()
            t_run += t.elapsed
            if snap_every and step > snap_from and step % snap_every == 0:
                sn.append(P.detach().half().cpu())
            if curve_every and (step % curve_every == 0 or step == 1):
                Q = P.detach()
                cv.append(dict(step=step, time=t_run, val=acc_of(Q, d["xva"], d["yva"], k).tolist(),
                               test=acc_of(Q, d["xte"], d["yte"], k).tolist()))
        t_total += t_run
        outs.append(P.detach().cpu())
        if sn:
            snaps.append(torch.stack(sn, 1))
        curves.append(cv)
    return torch.cat(outs), t_total, (torch.cat(snaps) if snaps else None), curves


class Normalizer:
    def __init__(self, V, k=None, mu=None, sd=None):
        if mu is not None:
            self.mu, self.sd = mu.to(DEVICE), sd.to(DEVICE)
            return
        mu, sd, o = torch.empty(V.shape[1]), torch.empty(V.shape[1]), 0
        for _, s in spec(k):
            m = int(np.prod(s))
            seg = V[:, o:o + m].float()
            mu[o:o + m], sd[o:o + m] = seg.mean(), seg.std()
            o += m
        self.mu, self.sd = mu.to(DEVICE), sd.to(DEVICE)

    def norm(self, V):
        return (V.to(DEVICE).float() - self.mu) / self.sd

    def denorm(self, Z):
        return Z * self.sd + self.mu

    def state(self):
        return dict(mu=self.mu.cpu(), sd=self.sd.cpu())


class Pos(nn.Module):
    """(layer, neuron, chunk) position embedding for the k-output token layout."""

    def __init__(self, k, d):
        super().__init__()
        L, N, C = positions(k)
        self.l, self.n, self.c = nn.Embedding(3, d), nn.Embedding(H1, d), nn.Embedding(4, d)
        self.register_buffer("L", L, persistent=False)
        self.register_buffer("N", N, persistent=False)
        self.register_buffer("C", C, persistent=False)

    def forward(self):
        return self.l(self.L) + self.n(self.N) + self.c(self.C)


def zoo(ds):
    return torch.load(CK / f"zoo_{ds}.pt", weights_only=False)


@torch.no_grad()
def diversity(V, d):
    V = V[:10].to(DEVICE).float()
    single = acc_of(V, d["xte"], d["yte"], d["k"]).mean().item()
    p = forward(V, d["xte"], d["k"]).softmax(-1).mean(0)
    ens = (p.argmax(-1) == d["yte"]).float().mean().item()
    return dict(spread_l2=torch.pdist(V).mean().item(), ens10_acc=ens, ens10_gain=ens - single)


def report(ds, name, V, timings, family, config=None, note="", extra=None):
    """Score V [N, D] identically to G1 and append one line to experiments.jsonl."""
    d = load(ds)
    V = V.float().cpu()
    te, va = acc_of(V, d["xte"], d["yte"], d["k"]), acc_of(V, d["xva"], d["yva"], d["k"])
    zf = CK / f"zoo_{ds}.pt"
    zs = torch.load(zf, weights_only=False)["summary"] if zf.exists() else {}
    bar = zs.get("test_mean", float("nan"))
    (GEN / ds).mkdir(exist_ok=True)
    torch.save(dict(V=V, test_acc=te, val_acc=va, timings=timings), GEN / ds / f"{name}.pt")
    rec = dict(time=datetime.datetime.now().isoformat(timespec="seconds"), dataset=ds, name=name, family=family,
               note=note, n=len(te), test_mean=te.mean().item(), test_median=te.median().item(),
               test_min=te.min().item(), test_max=te.max().item(), test_std=te.std().item() if len(te) > 1 else 0.0,
               val_mean=va.mean().item(), best_by_val_test=te[int(va.argmax())].item(),
               frac_ge_bar=(te >= bar).float().mean().item() if bar == bar else None, bar=bar,
               timings=timings, config=config or {}, diversity=diversity(V, d) if len(V) > 1 else {},
               extra=extra or {})
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[{ds}/{name}] n={len(te)} test mean {te.mean():.4f} max {te.max():.4f} min {te.min():.4f}"
          f" | bar {bar:.4f} | {json.dumps({k: round(v, 4) for k, v in rec['diversity'].items()})}", flush=True)
    return te, va
