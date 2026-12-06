"""784-128-64-k MLPs for any 28x28 dataset: flat weight vectors, batched training, matching, tokens.

Written for the merging study (X1) and re-used by the five-dataset study (G2, via core.datasets)
and everything built on it (X2, X3).

Original task (X1, merging):

Task: two parents with the same shape, 784-128-64-10 MLPs,
  A_i  trained on MNIST (digits, classes 0-9)
  B_j  trained on Fashion-MNIST (clothing, classes 10-19)
should become ONE network of the same hidden size, 784-128-64-20, that does both.

Every model reads the same standardized 28x28 input (union-train mean/std), so
parents and merged models live in comparable weight spaces.

Splits: each dataset's 60k training images are split 50k train / 10k validation
with seed 1234 (same rule as G1); the official 10k test sets are used only
for reporting.
"""
from __future__ import annotations

import datetime
import gzip
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from weightspace import paths

CKPT = paths.MERGE_WORK          # parent zoos, training pairs, merge generators
RES = paths.MERGE_RESULTS        # experiments.jsonl / experiments_v2.jsonl
MNIST_RAW = paths.data("MNIST", "raw")
FMNIST_RAW = paths.data("FashionMNIST", "raw")
for _d in (CKPT, RES):
    _d.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOG = RES / "experiments.jsonl"

MNIST_NAMES = [str(i) for i in range(10)]
FMNIST_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
UNION_NAMES = [f"digit {n}" for n in MNIST_NAMES] + FMNIST_NAMES


# ---------------------------------------------------------------------------
# Networks as flat vectors: W1, b1, W2, b2, W3, b3 (k = number of outputs)
# ---------------------------------------------------------------------------
H1, H2, IN = 128, 64, 784


def spec(k):
    return [("W1", (H1, IN)), ("b1", (H1,)), ("W2", (H2, H1)), ("b2", (H2,)), ("W3", (k, H2)), ("b3", (k,))]


def dim(k):
    return sum(int(np.prod(s)) for _, s in spec(k))


def unpack(V, k):
    out, o, lead = {}, 0, V.shape[:-1]
    for n, s in spec(k):
        m = int(np.prod(s))
        out[n] = V[..., o:o + m].reshape(*lead, *s)
        o += m
    return out


def pack(p):
    lead = p["b1"].shape[:-1]
    return torch.cat([p[n].reshape(*lead, -1) for n in ("W1", "b1", "W2", "b2", "W3", "b3")], -1)


def forward(V, x, k):
    """V [B, D]; x [N, 784] (shared) or [B, N, 784] (per model) -> logits [B, N, k]."""
    p = unpack(V, k)
    if x.dim() == 2:
        h = F.relu(torch.einsum("nd,bhd->bnh", x, p["W1"]) + p["b1"][:, None])
    else:
        h = F.relu(torch.einsum("bnd,bhd->bnh", x, p["W1"]) + p["b1"][:, None])
    h = F.relu(torch.einsum("bnd,bhd->bnh", h, p["W2"]) + p["b2"][:, None])
    return torch.einsum("bnd,bhd->bnh", h, p["W3"]) + p["b3"][:, None]


def init_vectors(n, k, seed):
    """PyTorch nn.Linear default init: U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for weights and biases."""
    g = torch.Generator().manual_seed(seed)
    parts = {}
    for name, s in spec(k):
        fan_in = s[1] if name.startswith("W") else {"b1": IN, "b2": H1, "b3": H2}[name]
        b = 1 / math.sqrt(fan_in)
        parts[name] = (torch.rand((n, *s), generator=g) * 2 - 1) * b
    return pack(parts)


@torch.no_grad()
def accuracy(V, x, y, k, chunk=16, cols=None):
    """Accuracy of every model in V. cols restricts the argmax to a subset of outputs
    (e.g. range(10) = 'which digit', within-domain accuracy)."""
    out = []
    for i in range(0, V.shape[0], chunk):
        lg = forward(V[i:i + chunk].to(DEVICE).float(), x, k)
        if cols is not None:
            lg = lg[..., cols]
        out.append((lg.argmax(-1) == y[None]).float().mean(1))
    return torch.cat(out).cpu()


@torch.no_grad()
def predictions(V, x, k, cols=None, chunk=16):
    out = []
    for i in range(0, V.shape[0], chunk):
        lg = forward(V[i:i + chunk].to(DEVICE).float(), x, k)
        out.append((lg[..., cols] if cols is not None else lg).argmax(-1))
    return torch.cat(out)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _read_idx(path: Path):
    for p in (path, path.with_suffix(path.suffix + ".gz")):
        if p.exists():
            data = (gzip.open if p.suffix == ".gz" else open)(p, "rb").read()
            nd = data[3]
            dims = [int.from_bytes(data[4 + 4 * i:8 + 4 * i], "big") for i in range(nd)]
            return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * nd).reshape(dims)
    raise FileNotFoundError(path)


def _raw(folder):
    xtr = _read_idx(folder / "train-images-idx3-ubyte").reshape(-1, IN).astype(np.float32) / 255.
    ytr = _read_idx(folder / "train-labels-idx1-ubyte").astype(np.int64)
    xte = _read_idx(folder / "t10k-images-idx3-ubyte").reshape(-1, IN).astype(np.float32) / 255.
    yte = _read_idx(folder / "t10k-labels-idx1-ubyte").astype(np.int64)
    perm = np.random.default_rng(1234).permutation(len(xtr))
    return xtr[perm[10000:]], ytr[perm[10000:]], xtr[perm[:10000]], ytr[perm[:10000]], xte, yte


_CACHE = {}


def load_data():
    """dict: mn / fm / un, each with xtr, ytr, xva, yva, xte, yte on the GPU.
    Fashion labels are 0-9 inside 'fm' and 10-19 inside the union 'un'."""
    if "d" in _CACHE:
        return _CACHE["d"]
    m, f = _raw(MNIST_RAW), _raw(FMNIST_RAW)
    allx = np.concatenate([m[0], f[0]])
    mu, sd = float(allx.mean()), float(allx.std())
    T = lambda a: torch.from_numpy(a).to(DEVICE)
    N = lambda a: T((a - mu) / sd)
    d = {"mu": mu, "sd": sd}
    for key, r in (("mn", m), ("fm", f)):
        d[key] = dict(xtr=N(r[0]), ytr=T(r[1]), xva=N(r[2]), yva=T(r[3]), xte=N(r[4]), yte=T(r[5]))
    d["un"] = {k: torch.cat([d["mn"][k], d["fm"][k] + (10 if k.startswith("y") else 0)]) for k in d["mn"]}
    _CACHE["d"] = d
    return d


# ---------------------------------------------------------------------------
# Batched training: B independent models trained as one tensor (Adam is elementwise,
# so this is exactly B separate Adam runs). Each model draws its own minibatches.
# ---------------------------------------------------------------------------
def train_batched(V, X, Y, k, steps, lr=1e-3, bs=128, seed=0, chunk=64, log=None):
    out, t_total = [], 0.0
    for c in range(0, V.shape[0], chunk):
        P = V[c:c + chunk].clone().to(DEVICE).requires_grad_(True)
        opt = torch.optim.Adam([P], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        g = torch.Generator(device=DEVICE).manual_seed(seed + c)
        with Timer() as t:
            for step in range(steps):
                idx = torch.randint(0, X.shape[0], (P.shape[0], bs), device=DEVICE, generator=g)
                lg = forward(P, X[idx], k)
                loss = F.cross_entropy(lg.reshape(-1, k), Y[idx].reshape(-1)) * P.shape[0]
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
        t_total += t.elapsed
        out.append(P.detach().cpu())
        if log:
            log(f"  trained models {c}-{c + P.shape[0] - 1}: {t.elapsed:.1f}s")
    return torch.cat(out), t_total


# ---------------------------------------------------------------------------
# Alignment (Git Re-Basin)
# ---------------------------------------------------------------------------
def apply_perm(V, k, P1, P2):
    p = unpack(V, k)
    return pack(dict(W1=p["W1"][..., P1, :], b1=p["b1"][..., P1], W2=p["W2"][..., P2, :][..., :, P1],
                     b2=p["b2"][..., P2], W3=p["W3"][..., :, P2], b3=p["b3"]))


def weight_matching(ref, tgt, k, iters=50, seed=0):
    r = {n: v.double() for n, v in unpack(ref, k).items()}
    t = {n: v.double() for n, v in unpack(tgt, k).items()}
    P = [np.arange(H1), np.arange(H2)]
    rng = np.random.default_rng(seed)
    for _ in range(iters):
        changed = False
        for h in rng.permutation(2):
            if h == 0:
                A = r["W1"] @ t["W1"].T + torch.outer(r["b1"], t["b1"]) + r["W2"].T @ t["W2"][P[1]]
            else:
                A = r["W2"] @ t["W2"][:, P[0]].T + torch.outer(r["b2"], t["b2"]) + r["W3"].T @ t["W3"]
            ri, ci = linear_sum_assignment(A.numpy(), maximize=True)
            new = ci[np.argsort(ri)]
            changed |= not np.array_equal(new, P[h])
            P[h] = new
        if not changed:
            break
    return torch.as_tensor(P[0]), torch.as_tensor(P[1])


@torch.no_grad()
def activation_matching(ref, tgt, k, x):
    """Permute tgt's hidden units to best correlate with ref's on inputs x (for models
    trained on different data, where weight matching has nothing to hold on to)."""
    def acts(V):
        p = unpack(V.to(DEVICE).float(), k)
        h1 = F.relu(x @ p["W1"].T + p["b1"])
        h2 = F.relu(h1 @ p["W2"].T + p["b2"])
        return h1, h2

    def corr(a, b):
        a = (a - a.mean(0)) / (a.std(0) + 1e-6)
        b = (b - b.mean(0)) / (b.std(0) + 1e-6)
        return (a.T @ b / a.shape[0]).double().cpu().numpy()
    (r1, r2), (t1, t2) = acts(ref), acts(tgt)
    ri, ci = linear_sum_assignment(corr(r1, t1), maximize=True)
    P1 = torch.as_tensor(ci[np.argsort(ri)])
    ri, ci = linear_sum_assignment(corr(r2, t2), maximize=True)
    P2 = torch.as_tensor(ci[np.argsort(ri)])
    return P1, P2


def naive_merge(VA, VB):
    """Average the hidden layers of two aligned 10-way parents and stack their output layers -> 20-way."""
    a, b = unpack(VA, 10), unpack(VB, 10)
    return pack(dict(W1=(a["W1"] + b["W1"]) / 2, b1=(a["b1"] + b["b1"]) / 2, W2=(a["W2"] + b["W2"]) / 2,
                     b2=(a["b2"] + b["b2"]) / 2, W3=torch.cat([a["W3"], b["W3"]], -2), b3=torch.cat([a["b3"], b["b3"]], -1)))


# ---------------------------------------------------------------------------
# Neuron-chunk tokens (as in G1): every neuron's [incoming weights, bias]
# cut into 256-value chunks with a (layer, neuron, chunk) position.
# k=10 -> 586 tokens, k=20 -> 596 tokens.
# ---------------------------------------------------------------------------
TOK = 256


def layout(k):
    return [(H1, IN + 1), (H2, H1 + 1), (k, H2 + 1)]


def positions(k):
    L, Nn, C = [], [], []
    for l, (n, row) in enumerate(layout(k)):
        c = math.ceil(row / TOK)
        for r in range(n):
            for j in range(c):
                L.append(l); Nn.append(r); C.append(j)
    return torch.tensor(L), torch.tensor(Nn), torch.tensor(C)


def token_mask(k):
    m = []
    for n, row in layout(k):
        c = math.ceil(row / TOK)
        mm = torch.zeros(n, c * TOK)
        mm[:, :row] = 1
        m.append(mm.reshape(n * c, TOK))
    return torch.cat(m)


def tokenize(V, k):
    p, B, out = unpack(V, k), V.shape[0], []
    for l, (n, row) in enumerate(layout(k)):
        c = math.ceil(row / TOK)
        rows = torch.cat([p[f"W{l + 1}"], p[f"b{l + 1}"][..., None]], -1)
        out.append(F.pad(rows, (0, c * TOK - row)).reshape(B, n * c, TOK))
    return torch.cat(out, 1)


def detokenize(T, k):
    B, p, s = T.shape[0], {}, 0
    for l, (n, row) in enumerate(layout(k)):
        c = math.ceil(row / TOK)
        rows = T[:, s:s + n * c].reshape(B, n, c * TOK)[..., :row]
        p[f"W{l + 1}"], p[f"b{l + 1}"] = rows[..., :-1], rows[..., -1]
        s += n * c
    return pack(p)


class Normalizer:
    """Per-tensor standardization (each of W1..b3 by its zoo mean/std)."""

    def __init__(self, V, k):
        mu, sd = torch.empty(V.shape[1]), torch.empty(V.shape[1])
        o = 0
        for _, s in spec(k):
            m = int(np.prod(s))
            mu[o:o + m], sd[o:o + m] = V[:, o:o + m].mean(), V[:, o:o + m].std()
            o += m
        self.mu, self.sd = mu.to(DEVICE), sd.to(DEVICE)

    def norm(self, V):
        return (V.to(DEVICE) - self.mu) / self.sd

    def denorm(self, Z):
        return Z * self.sd + self.mu


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
class Timer:
    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.elapsed = time.perf_counter() - self.t0


def log_result(rec):
    rec = {"time": datetime.datetime.now().isoformat(timespec="seconds"), **rec}
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("LOGGED", json.dumps({k: v for k, v in rec.items() if not isinstance(v, (list, dict))}), flush=True)


class Block(nn.Module):
    """Pre-LN transformer block."""

    def __init__(self, d, heads, mlp=4):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp * d), nn.GELU(), nn.Linear(mlp * d, d))

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D))
        return x + self.mlp(self.n2(x))
