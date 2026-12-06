"""Convolutional networks and CIFAR-10: shared code of the scaling study (G4) and the CNN representation study (R2).

G4 is the scaling test ("until failure") on convolutional networks and colour images.

Everything earlier is a 784-128-64-k MLP on 28x28 grayscale. G4 keeps the two recipes that worked
(functional hypernetwork; output-loss DiT) and the representation test, and changes the network:

  cnn_f   Fashion-MNIST, conv(1>16,3)+pool, conv(16>32,3)+pool, fc 1568>64, fc 64>10   105,866 params
  cnn_c   CIFAR-10,      conv(3>32,3)+pool, conv(32>64,3)+pool, conv(64>64,3)+pool,
                         fc 1024>64, fc 64>10                                           122,570 params
  mlp_c   CIFAR-10,      fc 3072>128>64>10 (the earlier MLP on colour images)          402,250 params

Architecture-generic pieces (used by every G4 script):
  ARCH[name]       parameter shapes in a fixed order; a network = one flat vector
  forward(V, x)    batched forward pass of B networks on shared inputs (torch.func.vmap)
  tokens           every output unit of every layer (a neuron, or a conv filter) = its incoming weights
                   + bias, cut into TOKEN_DIM chunks with (layer, unit, chunk) positions, as in SANE/G1
  weight_matching  Git Re-Basin for any chain of conv/linear layers (a filter is permuted like a neuron)
WS_SMOKE=1 = tiny runs into separate folders.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from weightspace import paths

SMOKE = paths.SMOKE
WORK = paths.CONV_WORK            # zoos, generator checkpoints, generated weights
RES = paths.CONV_RESULTS          # experiments.jsonl
DATA = paths.DATA_DIR
WORK.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True   # fixed shapes: ~3x faster convolutions
LOG = RES / "experiments.jsonl"
TOKEN_DIM = 256


def say(s):
    print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)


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


# ------------------------------------------------------------------------------------------------
# architectures: list of layers (kind, in, out, kernel); pool after every conv; flatten before fc
# ------------------------------------------------------------------------------------------------
ARCH = {
    "cnn_f": dict(ds="fmnist", inp=(1, 28, 28), layers=[("conv", 1, 16, 3), ("conv", 16, 32, 3), ("fc", 1568, 64, 0), ("fc", 64, 10, 0)]),
    "cnn_c": dict(ds="cifar10", inp=(3, 32, 32), layers=[("conv", 3, 32, 3), ("conv", 32, 64, 3), ("conv", 64, 64, 3), ("fc", 1024, 64, 0), ("fc", 64, 10, 0)]),
    "mlp_c": dict(ds="cifar10", inp=(3, 32, 32), layers=[("fc", 3072, 128, 0), ("fc", 128, 64, 0), ("fc", 64, 10, 0)]),
}


class Spec:
    def __init__(self, name):
        a = ARCH[name]
        self.name, self.ds, self.inp, self.layers = name, a["ds"], a["inp"], a["layers"]
        self.has_conv = any(l[0] == "conv" for l in self.layers)
        self.shapes = []                     # (W shape, b shape) per layer
        for kind, i, o, k in self.layers:
            self.shapes.append(((o, i, k, k) if kind == "conv" else (o, i), (o,)))
        self.numel = [int(np.prod(w)) + b[0] for w, b in self.shapes]
        self.offsets = np.concatenate([[0], np.cumsum(self.numel)]).tolist()
        self.D = int(sum(self.numel))
        # tokens: unit r of layer l = [W_l[r].flatten(), b_l[r]] cut into TOKEN_DIM chunks
        lay, unit, chunk, seg = [], [], [], []
        for l, (w, b) in enumerate(self.shapes):
            fan = int(np.prod(w[1:])) + 1
            nch = math.ceil(fan / TOKEN_DIM)
            for r in range(w[0]):
                for c in range(nch):
                    lay.append(l); unit.append(r); chunk.append(c)
            seg.append((w[0], fan, nch))
        self.tok_layer, self.tok_unit, self.tok_chunk = map(torch.tensor, (lay, unit, chunk))
        self.seg = seg
        self.n_tokens = len(lay)
        m = torch.zeros(self.n_tokens, TOKEN_DIM)
        i = 0
        for (o, fan, nch) in seg:
            row = torch.zeros(nch * TOKEN_DIM); row[:fan] = 1
            m[i:i + o * nch] = row.view(nch, TOKEN_DIM).repeat(o, 1)
            i += o * nch
        self.mask = m

    def unpack(self, V):
        """[..., D] -> list of (W, b) per layer."""
        lead = V.shape[:-1]
        out = []
        for (w, b), a, e in zip(self.shapes, self.offsets[:-1], self.offsets[1:]):
            n = int(np.prod(w))
            out.append((V[..., a:a + n].reshape(*lead, *w), V[..., a + n:e].reshape(*lead, *b)))
        return out

    def pack(self, P):
        lead = P[0][1].shape[:-1]
        return torch.cat([t.reshape(*lead, -1) for W, b in P for t in (W, b)], -1)

    def rows(self, V):
        """[B, D] -> per layer [B, units, fan_in+1] (incoming weights + bias of every unit)."""
        return [torch.cat([W.flatten(2), b[..., None]], -1) for W, b in self.unpack(V)]

    def from_rows(self, R):
        P = []
        for (w, b), r in zip(self.shapes, R):
            P.append((r[..., :-1].reshape(*r.shape[:-2], *w), r[..., -1]))
        return self.pack(P)

    def tokenize(self, V):
        out = []
        for r, (o, fan, nch) in zip(self.rows(V), self.seg):
            r = F.pad(r, (0, nch * TOKEN_DIM - fan))
            out.append(r.reshape(r.shape[0], o * nch, TOKEN_DIM))
        return torch.cat(out, 1)

    def detokenize(self, T):
        R, i = [], 0
        for (o, fan, nch) in self.seg:
            R.append(T[:, i:i + o * nch].reshape(T.shape[0], o, nch * TOKEN_DIM)[..., :fan])
            i += o * nch
        return self.from_rows(R)

    # -------------------------------------------------------------------------- forward
    def forward1(self, V, x):
        """One network (flat V [D]) on x [N, C, H, W] -> logits [N, 10]."""
        P = self.unpack(V)
        h = x
        for li, ((kind, i, o, k), (W, b)) in enumerate(zip(self.layers, P)):
            if kind == "conv":
                h = F.max_pool2d(F.relu(F.conv2d(h, W, b, padding=k // 2)), 2)
            else:
                h = F.linear(h.flatten(1), W, b)
                if li < len(self.layers) - 1:
                    h = F.relu(h)
        return h

    # vmap is fast for the MLP; for convolutions a plain loop with cudnn.benchmark is ~3x faster (measured:
    # 25 CIFAR CNNs, 128 images, fwd+bwd: vmap 0.27 s/step, loop ~0.09 s/step)
    def forward(self, V, x):
        """B networks [B, D] on shared x [N, ...] -> [B, N, 10] (differentiable in V)."""
        if self.has_conv:
            return torch.stack([self.forward1(V[i], x) for i in range(V.shape[0])])
        return torch.func.vmap(self.forward1, in_dims=(0, None))(V, x)

    def forward_each(self, V, x):
        """B networks on their own inputs x [B, N, ...] -> [B, N, 10]."""
        if self.has_conv:
            return torch.stack([self.forward1(V[i], x[i]) for i in range(V.shape[0])])
        return torch.func.vmap(self.forward1, in_dims=(0, 0))(V, x)

    def init(self, n, gen, scale=None):
        """PyTorch default init (U(+-1/sqrt(fan_in)) for weights and biases), optional per-network scale."""
        P = []
        for (w, b) in self.shapes:
            fan = int(np.prod(w[1:]))
            P.append(((torch.rand(n, *w, generator=gen, device=DEVICE) * 2 - 1) / math.sqrt(fan),
                      (torch.rand(n, *b, generator=gen, device=DEVICE) * 2 - 1) / math.sqrt(fan)))
        V = self.pack(P)
        return V if scale is None else V * scale[:, None]


# ------------------------------------------------------------------------------------------------
# data: fixed train/val split (seed 1234), per-channel standardization from the training split
# ------------------------------------------------------------------------------------------------
_DC = {}


def load(ds):
    if ds in _DC:
        return _DC[ds]
    if ds == "fmnist":
        from weightspace.core.mlp import load_data
        d0 = load_data()
        d = {k: (v.view(-1, 1, 28, 28) if k.startswith("x") else v) for k, v in d0.items()}
    else:
        import torchvision
        tr = torchvision.datasets.CIFAR10(str(DATA), train=True, download=False)
        te = torchvision.datasets.CIFAR10(str(DATA), train=False, download=False)
        xtr = torch.tensor(tr.data).permute(0, 3, 1, 2).float() / 255
        ytr = torch.tensor(tr.targets)
        xte = torch.tensor(te.data).permute(0, 3, 1, 2).float() / 255
        yte = torch.tensor(te.targets)
        perm = torch.as_tensor(np.random.default_rng(1234).permutation(len(xtr)))
        va, trn = perm[:5000], perm[5000:]
        mu = xtr[trn].mean((0, 2, 3), keepdim=True); sd = xtr[trn].std((0, 2, 3), keepdim=True)
        f = lambda t: ((t - mu) / sd).to(DEVICE)
        d = dict(xtr=f(xtr[trn]), ytr=ytr[trn].to(DEVICE), xva=f(xtr[va]), yva=ytr[va].to(DEVICE), xte=f(xte), yte=yte.to(DEVICE))
    if SMOKE:
        d = {k: v[:2000] for k, v in d.items()}
    _DC[ds] = d
    return d


@torch.no_grad()
def acc_of(spec, V, x, y, chunk=None, return_preds=False):
    chunk = chunk or (4 if spec.name == "cnn_c" else 8)
    accs, preds = [], []
    for i in range(0, V.shape[0], chunk):
        pr = torch.cat([spec.forward(V[i:i + chunk].to(DEVICE).float(), x[j:j + 2500]).argmax(-1) for j in range(0, len(x), 2500)], 1)
        accs.append((pr == y[None]).float().mean(1).cpu())
        if return_preds:
            preds.append(pr.cpu())
    a = torch.cat(accs)
    return (a, torch.cat(preds)) if return_preds else a


# ------------------------------------------------------------------------------------------------
# batched training of B networks (each its own minibatches); Adam, cosine schedule
# ------------------------------------------------------------------------------------------------
def train_batched(spec, V, d, steps, lr=1e-3, seed=0, bs=128, snap_at=(), teacher=None, kd=0.0, T=4.0, wd=0.0):
    V = V.clone().to(DEVICE).requires_grad_(True)
    opt = torch.optim.Adam([V], lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    n, B = d["xtr"].shape[0], V.shape[0]
    snaps = []
    for st in range(1, steps + 1):
        idx = torch.randint(0, n, (B, bs), generator=g, device=DEVICE)
        lg = spec.forward_each(V, d["xtr"][idx])
        loss = F.cross_entropy(lg.reshape(-1, 10), d["ytr"][idx].reshape(-1), reduction="sum") / bs
        if kd > 0:
            with torch.no_grad():
                tp = (spec.forward(teacher, d["xtr"][idx.reshape(-1)]) / T).softmax(-1).mean(0).view(B, bs, 10)
            kl = F.kl_div((lg / T).log_softmax(-1), tp, reduction="sum") / bs * T * T
            loss = (1 - kd) * loss + kd * kl
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
        if st in snap_at:
            snaps.append(V.detach().cpu().clone())
    return V.detach(), snaps


# ------------------------------------------------------------------------------------------------
# Git Re-Basin weight matching for a chain of conv / fc layers
# ------------------------------------------------------------------------------------------------
def _out_w(spec, P, l, perm_prev=None):
    """Outgoing weights of layer l's units, as [units, rest] (the next layer's input axis)."""
    W = P[l + 1][0]
    kind_next = spec.layers[l + 1][0]
    o = spec.shapes[l][0][0]
    if kind_next == "conv":
        return W.transpose(0, 1).reshape(o, -1)
    s = W.shape[1] // o                                  # fc after flatten: each channel feeds s inputs
    return W.reshape(W.shape[0], o, s).transpose(0, 1).reshape(o, -1)


def apply_perms(spec, V, perms):
    """perms[l] permutes the units of hidden layer l (all layers but the last)."""
    P = [list(x) for x in spec.unpack(V)]
    for l, p in enumerate(perms):
        P[l][0] = P[l][0][p]; P[l][1] = P[l][1][p]
        W = P[l + 1][0]
        if spec.layers[l + 1][0] == "conv" or W.shape[1] == len(p):
            P[l + 1][0] = W[:, p]
        else:
            o = len(p); s = W.shape[1] // o
            P[l + 1][0] = W.reshape(W.shape[0], o, s)[:, p].reshape(W.shape[0], -1)
    return spec.pack([tuple(x) for x in P])


def weight_matching(spec, ref, tgt, iters=30, seed=0):
    """Permutations aligning tgt [D] to ref [D] (coordinate descent, Hungarian per layer)."""
    R = [(W.double().flatten(1), b.double()) for W, b in spec.unpack(ref.cpu())]
    n_h = len(spec.layers) - 1
    perms = [torch.arange(spec.shapes[l][0][0]) for l in range(n_h)]
    rng = np.random.default_rng(seed)
    PR = spec.unpack(ref.cpu().double())
    for _ in range(iters):
        changed = False
        for l in rng.permutation(n_h):
            T = spec.unpack(apply_perms(spec, tgt.cpu().double(), [perms[j] if j != l else torch.arange(len(perms[l])) for j in range(n_h)]))
            A = R[l][0] @ T[l][0].flatten(1).T + torch.outer(R[l][1], T[l][1])
            A += _out_w(spec, PR, l) @ _out_w(spec, T, l).T
            ri, ci = linear_sum_assignment(A.numpy(), maximize=True)
            new = torch.as_tensor(ci[np.argsort(ri)])
            changed |= not torch.equal(new, perms[l])
            perms[l] = new
        if not changed:
            break
    return perms


def align_to(spec, ref, V):
    return torch.stack([apply_perms(spec, v.double(), weight_matching(spec, ref, v)).float() for v in V])


def random_permute(spec, V, gen=None):
    out = []
    for v in V:
        ps = [torch.randperm(spec.shapes[l][0][0], generator=gen) for l in range(len(spec.layers) - 1)]
        out.append(apply_perms(spec, v, ps))
    return torch.stack(out)


class Normalizer:
    """Standardize each parameter tensor by its zoo mean/std."""

    def __init__(self, spec, V):
        mu, sd = torch.empty(spec.D), torch.empty(spec.D)
        for a, b, (w, bb) in zip(spec.offsets[:-1], spec.offsets[1:], spec.shapes):
            n = int(np.prod(w))
            for s, e in ((a, a + n), (a + n, b)):
                mu[s:e] = V[:, s:e].mean(); sd[s:e] = V[:, s:e].std()
        self.mu, self.sd = mu.to(DEVICE), sd.to(DEVICE)

    def norm(self, V):
        return (V.to(self.mu.device) - self.mu) / self.sd

    def denorm(self, Z):
        return Z * self.sd + self.mu

    def state(self):
        return dict(mu=self.mu.cpu(), sd=self.sd.cpu())


# ------------------------------------------------------------------------------------------------
# evaluation + logging (same metrics as G1-G3)
# ------------------------------------------------------------------------------------------------
def diversity(spec, V, d):
    V10 = V[:10].to(DEVICE).float()
    with torch.no_grad():
        probs = []
        for j in range(0, len(d["xte"]), 2500):
            probs.append(torch.cat([spec.forward(V10[i:i + 2], d["xte"][j:j + 2500]).softmax(-1) for i in range(0, len(V10), 2)]))
        P = torch.cat(probs, 1)
        ens = (P.mean(0).argmax(-1) == d["yte"]).float().mean().item()
        ind = (P.argmax(-1) == d["yte"][None]).float().mean(1).mean().item()
    return dict(spread_l2=torch.pdist(V10).mean().item(), ens10_acc=ens, ens10_gain=ens - ind)


def report(spec, name, V, timings, family, bar, note="", extra=None):
    d = load(spec.ds)
    te, pr = acc_of(spec, V, d["xte"], d["yte"], return_preds=True)
    va = acc_of(spec, V, d["xva"], d["yva"])
    torch.save(dict(V=V.cpu(), test_acc=te, val_acc=va, timings=timings), WORK / f"gen_{spec.name}_{name}.pt")
    rec = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), arch=spec.name, dataset=spec.ds, name=name, family=family, note=note,
               n=len(V), test_mean=te.mean().item(), test_median=te.median().item(), test_min=te.min().item(), test_max=te.max().item(),
               test_std=te.std().item() if len(te) > 1 else 0.0, val_mean=va.mean().item(),
               best_by_val_test=te[va.argmax()].item(), bar=bar, frac_ge_bar=(te >= bar).float().mean().item() if bar else None,
               timings=timings, diversity=diversity(spec, V, d) if len(V) >= 10 else {}, extra=extra or {})
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    say(f"[{spec.name}/{name}] n={len(V)} test mean {rec['test_mean']:.4f} max {rec['test_max']:.4f} min {rec['test_min']:.4f}"
        f" | bar {bar} | div {rec['diversity']} | {timings}")
    return rec


def bar_of(spec):
    z = torch.load(WORK / f"zoo_{spec.name}.pt", weights_only=False)
    return float(z["test_acc"][:10].mean())
