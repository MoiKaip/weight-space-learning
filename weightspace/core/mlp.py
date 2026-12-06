"""The Fashion-MNIST target network and everything every generator shares.

Used by the generator-families study (G1) and every study built on its zoo (G3, G5, R1, C1).

* FashionMNIST loaded straight onto the GPU (train 50k / val 10k / test 10k).
  Generators may only use train+val; test is touched only for final reporting.
* The target classifier: an MLP 784 -> 128 -> 64 -> 10 that outputs a class id,
  which `predict_names` maps to a human-readable label ("Ankle boot", ...).
* A canonical flat-vector layout of its parameters, plus a *batched* functional
  forward so that hundreds of generated weight vectors can be evaluated at once.
* Neuron-chunk tokenization (SANE / NNiT style) shared by the token-based
  generators.
"""
from __future__ import annotations

import gzip
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from weightspace import paths

DATA_DIR = paths.data("FashionMNIST", "raw")
# CKPT_DIR    the zoo (zoo.pt, zoo_aligned.pt) and trained generators (gen_<tag>.pt)
# OUT_DIR     generated weight vectors, one file per run (gen_<tag>.pt: V, test_acc, val_acc, timings)
# RESULTS_DIR committed summaries (zoo_summary.json, comparison.json); the run log is reporting.LOG
# WS_FAMILIES_DIR points the same scripts at a different zoo (used by G3 and G5) without
# touching the G1 files; see weightspace/paths.py.
CKPT_DIR = paths.FAMILIES_DIR / "checkpoints"
OUT_DIR = paths.FAMILIES_DIR / "outputs"
RESULTS_DIR = paths.FAMILIES_RESULTS
for _d in (CKPT_DIR, OUT_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

# ---------------------------------------------------------------------------
# Target classifier
# ---------------------------------------------------------------------------
LAYERS = (784, 128, 64, 10)
# (name, shape) in canonical order: W1, b1, W2, b2, W3, b3
PARAM_SPEC = []
for _i in range(len(LAYERS) - 1):
    PARAM_SPEC.append((f"W{_i + 1}", (LAYERS[_i + 1], LAYERS[_i])))
    PARAM_SPEC.append((f"b{_i + 1}", (LAYERS[_i + 1],)))
PARAM_NUMEL = [int(np.prod(s)) for _, s in PARAM_SPEC]
PARAM_OFFSETS = np.concatenate([[0], np.cumsum(PARAM_NUMEL)]).tolist()
D_PARAMS = int(sum(PARAM_NUMEL))  # 109,386


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        x = x.flatten(1)
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))


def model_to_vec(m: MLP) -> torch.Tensor:
    return torch.cat([m.fc1.weight.reshape(-1), m.fc1.bias, m.fc2.weight.reshape(-1),
                      m.fc2.bias, m.fc3.weight.reshape(-1), m.fc3.bias]).detach()


def vec_to_model(v: torch.Tensor) -> MLP:
    m = MLP().to(v.device)
    p = unpack(v)
    with torch.no_grad():
        m.fc1.weight.copy_(p["W1"]); m.fc1.bias.copy_(p["b1"])
        m.fc2.weight.copy_(p["W2"]); m.fc2.bias.copy_(p["b2"])
        m.fc3.weight.copy_(p["W3"]); m.fc3.bias.copy_(p["b3"])
    return m


def unpack(v: torch.Tensor) -> dict:
    """Flat vector(s) [..., D] -> dict of parameter tensors [..., *shape]."""
    lead = v.shape[:-1]
    out = {}
    for (name, shape), a, b in zip(PARAM_SPEC, PARAM_OFFSETS[:-1], PARAM_OFFSETS[1:]):
        out[name] = v[..., a:b].reshape(*lead, *shape)
    return out


def pack(p: dict) -> torch.Tensor:
    lead = p["b1"].shape[:-1]
    return torch.cat([p[name].reshape(*lead, -1) for name, _ in PARAM_SPEC], dim=-1)


def batched_forward(V: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Logits of B models (rows of V [B, D]) on inputs x [N, 784] -> [B, N, 10].

    Differentiable w.r.t. V, so it is also how the hypernetwork trains.
    """
    p = unpack(V)
    h = F.relu(torch.einsum("nd,bhd->bnh", x, p["W1"]) + p["b1"][:, None])
    h = F.relu(torch.einsum("bnd,bhd->bnh", h, p["W2"]) + p["b2"][:, None])
    return torch.einsum("bnd,bhd->bnh", h, p["W3"]) + p["b3"][:, None]


@torch.no_grad()
def eval_vectors(V: torch.Tensor, x: torch.Tensor, y: torch.Tensor,
                 chunk: int = 32, return_preds: bool = False):
    """Accuracy of each weight vector in V on (x, y)."""
    accs, preds = [], []
    for i in range(0, V.shape[0], chunk):
        logits = batched_forward(V[i:i + chunk].to(x.device).float(), x)
        pr = logits.argmax(-1)
        accs.append((pr == y[None]).float().mean(1))
        if return_preds:
            preds.append(pr)
    accs = torch.cat(accs).cpu()
    return (accs, torch.cat(preds)) if return_preds else accs


def predict_names(model: MLP, x: torch.Tensor) -> list[str]:
    with torch.no_grad():
        return [CLASS_NAMES[i] for i in model(x).argmax(-1).tolist()]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _read_idx(path: Path) -> np.ndarray:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        data = f.read()
    magic = int.from_bytes(data[0:4], "big")
    ndim = magic & 0xFF
    dims = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


_DATA_CACHE = {}


def load_data(device=DEVICE):
    """Returns dict with xtr,ytr (50k), xva,yva (10k), xte,yte (10k) on device.

    Inputs are standardized with the train-split mean/std. The train/val split
    is fixed (seeded) so every script sees exactly the same data.
    """
    if "d" in _DATA_CACHE:
        return _DATA_CACHE["d"]
    xtr = _read_idx(DATA_DIR / "train-images-idx3-ubyte").reshape(-1, 784).astype(np.float32) / 255.
    ytr = _read_idx(DATA_DIR / "train-labels-idx1-ubyte").astype(np.int64)
    xte = _read_idx(DATA_DIR / "t10k-images-idx3-ubyte").reshape(-1, 784).astype(np.float32) / 255.
    yte = _read_idx(DATA_DIR / "t10k-labels-idx1-ubyte").astype(np.int64)
    perm = np.random.default_rng(1234).permutation(len(xtr))
    va, tr = perm[:10000], perm[10000:]
    mu, sd = xtr[tr].mean(), xtr[tr].std()
    t = lambda a: torch.from_numpy(a).to(device)
    d = dict(xtr=t((xtr[tr] - mu) / sd), ytr=t(ytr[tr]),
             xva=t((xtr[va] - mu) / sd), yva=t(ytr[va]),
             xte=t((xte - mu) / sd), yte=t(yte))
    _DATA_CACHE["d"] = d
    return d


# ---------------------------------------------------------------------------
# Neuron-chunk tokenization (SANE / NNiT style)
# ---------------------------------------------------------------------------
# Each output neuron of layer l is the row [W_l[r, :], b_l[r]] (fan_in + 1 values).
# Rows are cut into chunks of TOKEN_DIM, zero-padded. Each token carries a
# (layer, neuron, chunk) position. Total tokens: 128*4 + 64*1 + 10*1 = 586.
TOKEN_DIM = 256


def _token_layout():
    layout = []  # per layer: (n_neurons, row_len, n_chunks)
    for i in range(len(LAYERS) - 1):
        row = LAYERS[i] + 1
        layout.append((LAYERS[i + 1], row, int(np.ceil(row / TOKEN_DIM))))
    return layout


TOKEN_LAYOUT = _token_layout()
N_TOKENS = sum(n * c for n, _, c in TOKEN_LAYOUT)


def _positions():
    lay, neu, chk = [], [], []
    for l, (n, _, c) in enumerate(TOKEN_LAYOUT):
        for r in range(n):
            for k in range(c):
                lay.append(l); neu.append(r); chk.append(k)
    return torch.tensor(lay), torch.tensor(neu), torch.tensor(chk)


TOK_LAYER, TOK_NEURON, TOK_CHUNK = _positions()


def _mask():
    m = []
    for n, row, c in TOKEN_LAYOUT:
        mm = torch.zeros(n, c * TOKEN_DIM)
        mm[:, :row] = 1
        m.append(mm.reshape(n * c, TOKEN_DIM))
    return torch.cat(m)


TOKEN_MASK = _mask()  # [N_TOKENS, TOKEN_DIM], 1 = real value


def tokenize(V: torch.Tensor) -> torch.Tensor:
    """[B, D] -> [B, N_TOKENS, TOKEN_DIM]."""
    p = unpack(V)
    B = V.shape[0]
    toks = []
    for l, (n, row, c) in enumerate(TOKEN_LAYOUT):
        rows = torch.cat([p[f"W{l + 1}"], p[f"b{l + 1}"][..., None]], -1)  # [B,n,row]
        rows = F.pad(rows, (0, c * TOKEN_DIM - row))
        toks.append(rows.reshape(B, n * c, TOKEN_DIM))
    return torch.cat(toks, 1)


def detokenize(T: torch.Tensor) -> torch.Tensor:
    """[B, N_TOKENS, TOKEN_DIM] -> [B, D]."""
    B = T.shape[0]
    p, s = {}, 0
    for l, (n, row, c) in enumerate(TOKEN_LAYOUT):
        rows = T[:, s:s + n * c].reshape(B, n, c * TOKEN_DIM)[..., :row]
        p[f"W{l + 1}"] = rows[..., :-1]
        p[f"b{l + 1}"] = rows[..., -1]
        s += n * c
    return pack(p)


# ---------------------------------------------------------------------------
# Per-parameter-tensor standardization (all generators work in this space)
# ---------------------------------------------------------------------------
class Normalizer:
    """Standardize each parameter tensor (W1, b1, ...) by its zoo mean/std."""

    def __init__(self, V: torch.Tensor):
        mu, sd = torch.empty(D_PARAMS), torch.empty(D_PARAMS)
        for a, b in zip(PARAM_OFFSETS[:-1], PARAM_OFFSETS[1:]):
            mu[a:b] = V[:, a:b].mean()
            sd[a:b] = V[:, a:b].std()
        self.mu, self.sd = mu, sd

    def to(self, device):
        self.mu, self.sd = self.mu.to(device), self.sd.to(device)
        return self

    def norm(self, V):
        return (V - self.mu.to(V.device)) / self.sd.to(V.device)

    def denorm(self, Z):
        return Z * self.sd.to(Z.device) + self.mu.to(Z.device)

    def state(self):
        return {"mu": self.mu.cpu(), "sd": self.sd.cpu()}


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
class Timer:
    """Wall-clock timer that synchronizes CUDA so GPU work is counted fairly."""

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.elapsed = time.perf_counter() - self.t0


def random_permute(V: torch.Tensor) -> torch.Tensor:
    """Apply an independent random hidden-unit permutation to every row of V [B, D].
    Function-preserving, so it is a 'free' data augmentation of a weight-space dataset
    (Shamsian et al., arXiv 2402.04081). Works on raw or per-tensor-standardized vectors."""
    p, B = unpack(V), V.shape[0]
    P1 = torch.argsort(torch.rand(B, LAYERS[1], device=V.device), 1)
    P2 = torch.argsort(torch.rand(B, LAYERS[2], device=V.device), 1)
    W1 = torch.gather(p["W1"], 1, P1[:, :, None].expand(-1, -1, LAYERS[0]))
    W2 = torch.gather(p["W2"], 1, P2[:, :, None].expand(-1, -1, LAYERS[1]))
    W2 = torch.gather(W2, 2, P1[:, None, :].expand(-1, LAYERS[2], -1))
    W3 = torch.gather(p["W3"], 2, P2[:, None, :].expand(-1, LAYERS[3], -1))
    return pack(dict(W1=W1, b1=torch.gather(p["b1"], 1, P1), W2=W2, b2=torch.gather(p["b2"], 1, P2),
                     W3=W3, b3=p["b3"]))


PERM_AUG = bool(os.environ.get("WS_PERM_AUG"))   # G3: augment generator training batches


def aug(V: torch.Tensor) -> torch.Tensor:
    return random_permute(V) if PERM_AUG else V


def teacher_finals(z):
    """The models whose averaged predictions are the distillation teacher. Default: every final
    in the zoo (G1-G2). G3 sets WS_TEACHER_N=10 to keep the teacher fixed to the
    10 original models whatever the zoo size, so zoo size and teacher strength are not mixed."""
    n = int(os.environ.get("WS_TEACHER_N", "0"))
    return z["finals"][:n] if n else z["finals"]


def seed_all(s: int):
    torch.manual_seed(s); np.random.seed(s)


def save_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=2))


def load_zoo(aligned: bool = True):
    return torch.load(CKPT_DIR / ("zoo_aligned.pt" if aligned else "zoo.pt"), weights_only=False)


if __name__ == "__main__":
    print("D_PARAMS", D_PARAMS, "N_TOKENS", N_TOKENS, TOKEN_LAYOUT)
    V = torch.randn(3, D_PARAMS)
    assert torch.equal(detokenize(tokenize(V)), V)
    m = MLP(); v = model_to_vec(m)
    x = torch.randn(5, 784)
    assert torch.allclose(m(x), batched_forward(v[None], x)[0], atol=1e-5)
    assert torch.equal(model_to_vec(vec_to_model(v)), v)
    d = load_data()
    print({k: tuple(t.shape) for k, t in d.items()})
    print("ok")
