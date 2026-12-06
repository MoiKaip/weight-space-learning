"""Merge experiment v2: the right merge must depend on the parents.

Three parent pools (all 784-128-64-10, same input standardization as v1):
  mn = MNIST digits (zoo A), fm = Fashion-MNIST (zoo B), km = Kuzushiji-MNIST (zoo K, new)
Three combinations, each merged into a 20-way network (first parent's classes 0-9,
second parent's classes 10-19):  mn+fm, mn+km, fm+km.
A generator trained on two combinations is tested on the third, which it never saw:
it cannot memorize one joint network there, it has to read the parents.
"""
from __future__ import annotations

import numpy as np
import torch

from weightspace import paths
from weightspace.core.mlp_kclass import CKPT, DEVICE, forward, load_data, predictions, _raw

COMBOS = [("mn", "fm"), ("mn", "km"), ("fm", "km")]
KM_RAW = paths.data("KMNIST", "raw")
_C = {}


def data():
    """mn / fm from v1 plus km, all standardized with v1's union constants."""
    if "d" in _C:
        return _C["d"]
    d = dict(load_data())
    mu, sd = d["mu"], d["sd"]
    r = _raw(KM_RAW)
    T = lambda a: torch.from_numpy(a).to(DEVICE)
    N = lambda a: T((a - mu) / sd)
    d["km"] = dict(xtr=N(r[0]), ytr=T(r[1]), xva=N(r[2]), yva=T(r[3]), xte=N(r[4]), yte=T(r[5]))
    _C["d"] = d
    return d


def test_pairs(ci, n=64):
    """The 64 (i, j) pairs of unseen parents (80-95) used for combo ci by every method."""
    g = torch.Generator().manual_seed(90 + ci)
    return torch.stack([80 + torch.randint(0, 16, (n,), generator=g), 80 + torch.randint(0, 16, (n,), generator=g)], 1).tolist()


def combo_split(c, split):
    d = data()
    a, b = d[c[0]], d[c[1]]
    return torch.cat([a["x" + split], b["x" + split]]), torch.cat([a["y" + split], b["y" + split] + 10]), len(a["y" + split])


def pools():
    z = torch.load(CKPT / "zoo.pt", weights_only=False)
    k = torch.load(CKPT / "zoo_km.pt", weights_only=False)
    return dict(mn=z["A"], fm=z["B"], km=k["K"]), z["C"]


@torch.no_grad()
def evaluate_combo(M, pairs, c, P):
    """M [n, D20] merges of pairs [(i, j)] for combo c=(X, Y); P = parent pools."""
    d = data()
    x, y, nx = combo_split(c, "te")
    pu = predictions(M.float(), x, 20)
    acc = (pu == y[None]).float().mean(1).cpu()

    def faith(idx, pool, xs, cols):
        own = predictions(pool[idx], xs, 10)
        other = predictions(pool[torch.roll(torch.as_tensor(idx), 1)], xs, 10)
        m = predictions(M.float(), xs, 20, cols=cols)
        dis = own != other
        so, sx = ((m == own) & dis).float().sum(1), ((m == other) & dis).float().sum(1)
        return (so / (so + sx).clamp(min=1)).mean().item()
    fA = faith([p[0] for p in pairs], P[c[0]], d[c[0]]["xte"], list(range(10)))
    fB = faith([p[1] for p in pairs], P[c[1]], d[c[1]]["xte"], list(range(10, 20)))
    n = min(10, len(M))
    agree = torch.stack([(pu[i] == pu[j]).float().mean() for i in range(n) for j in range(i + 1, n)]).mean().item()
    return dict(combo="+".join(c), n=len(M), union_acc=acc.mean().item(), union_min=acc.min().item(), union_max=acc.max().item(),
                first_acc=(pu[:, :nx] == y[None, :nx]).float().mean().item(),
                second_acc=(pu[:, nx:] == y[None, nx:]).float().mean().item(),
                faithful_A=fA, faithful_B=fB, pair_agree=agree)
