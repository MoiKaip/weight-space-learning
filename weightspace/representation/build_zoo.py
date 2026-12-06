"""R1 step 1: a hyperparameter-varied Fashion-MNIST zoo for the representation tests.

Every earlier zoo used one recipe and kept only late snapshots (test accuracy 0.890 +- 0.001),
so there is nothing to predict from those weights. This zoo varies what the literature varies
(Unterthiner et al. 2020; Schurholt et al. model zoos): per run a random
  learning rate   log-uniform 1e-4 .. 1e-2 (Adam, decoupled weight decay)
  weight decay    0 (30%) or log-uniform 1e-5 .. 1e-1
  data fraction   log-uniform 0.02 .. 1 of the 50k training images
  label noise     0 (30%) or uniform 0 .. 0.6 of its training labels replaced at random
  init scale      log-uniform 0.5 .. 2 x the default PyTorch init
and keeps 9 checkpoints per run (steps 25 .. 4000), so behaviour ranges from barely trained to
fully trained and from good to badly over-fitted. Same 784-128-64-10 network as G1.

Output: WORK/repzoo.pt  (V [runs, ckpts, D] fp32, per-checkpoint accuracies, hyperparameters).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from weightspace.core.zoo_utils import D_PARAMS, DEVICE, SMOKE, WORK, eval_vectors, fwd_each, load_data, pack, say

N_RUNS = 16 if SMOKE else 400
STEPS = 200 if SMOKE else 4000
CKPTS = [25, 50, 100] if SMOKE else [25, 50, 100, 200, 400, 800, 1600, 2800, 4000]
CHUNK = 100
BS = 128


def sample_hparams(n, rng):
    lr = 10 ** rng.uniform(-4, -2, n)
    wd = np.where(rng.random(n) < 0.3, 0.0, 10 ** rng.uniform(-5, -1, n))
    frac = 10 ** rng.uniform(math.log10(0.02), 0, n)
    noise = np.where(rng.random(n) < 0.3, 0.0, rng.uniform(0, 0.6, n))
    init = 10 ** rng.uniform(math.log10(0.5), math.log10(2), n)
    return dict(lr=lr, wd=wd, frac=frac, noise=noise, init=init)


def init_vecs(n, scale, gen):
    """nn.Linear default init (U(+-1/sqrt(fan_in)) for weights and biases) times a per-run scale."""
    p = {}
    for name, fan_in, shape in (("W1", 784, (128, 784)), ("b1", 784, (128,)), ("W2", 128, (64, 128)),
                                ("b2", 128, (64,)), ("W3", 64, (10, 64)), ("b3", 64, (10,))):
        p[name] = (torch.rand(n, *shape, generator=gen, device=DEVICE) * 2 - 1) / math.sqrt(fan_in)
    V = pack(p)
    return V * scale[:, None]


def main():
    d = load_data()
    xtr, ytr, xva, yva, xte, yte = d["xtr"], d["ytr"], d["xva"], d["yva"], d["xte"], d["yte"]
    ntr = xtr.shape[0]
    rng = np.random.default_rng(5000)
    hp = sample_hparams(N_RUNS, rng)
    Vs = torch.zeros(N_RUNS, len(CKPTS), D_PARAMS)
    acc = {k: torch.zeros(N_RUNS, len(CKPTS)) for k in ("test", "val", "train_own", "train_clean_all")}
    tic = time.perf_counter()
    for c0 in range(0, N_RUNS, CHUNK):
        sl = slice(c0, min(N_RUNS, c0 + CHUNK))
        B = sl.stop - sl.start
        T = lambda a: torch.as_tensor(a[sl], dtype=torch.float32, device=DEVICE)
        lr, wd, frac, noise, scale = T(hp["lr"]), T(hp["wd"]), T(hp["frac"]), T(hp["noise"]), T(hp["init"])
        gen = torch.Generator(device=DEVICE).manual_seed(7000 + c0)
        V = init_vecs(B, scale, gen).requires_grad_(True)
        # each run's own training subset and its own (partly corrupted) labels
        nsub = (frac * ntr).round().clamp(min=BS).long()
        table = torch.stack([torch.randperm(ntr, generator=gen, device=DEVICE) for _ in range(B)])   # [B, ntr]
        ylab = ytr[None].repeat(B, 1)
        flip = torch.rand(B, ntr, generator=gen, device=DEVICE) < noise[:, None]
        wrong = (ylab + torch.randint(1, 10, (B, ntr), generator=gen, device=DEVICE)) % 10
        ylab = torch.where(flip, wrong, ylab)
        m = torch.zeros_like(V); v = torch.zeros_like(V)
        b1, b2, eps = 0.9, 0.999, 1e-8
        ci = 0
        for step in range(1, STEPS + 1):
            r = (torch.rand(B, BS, generator=gen, device=DEVICE) * nsub[:, None]).long()
            idx = table.gather(1, r)
            logits = fwd_each(V, xtr[idx])
            loss = F.cross_entropy(logits.reshape(-1, 10), ylab.gather(1, idx).reshape(-1), reduction="sum") / BS
            g, = torch.autograd.grad(loss, V)
            with torch.no_grad():
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                mh = m / (1 - b1 ** step)
                vh = v / (1 - b2 ** step)
                V.mul_(1 - lr[:, None] * wd[:, None])
                V.sub_(lr[:, None] * mh / (vh.sqrt() + eps))
            if step in CKPTS:
                with torch.no_grad():
                    W = V.detach()
                    Vs[sl, ci] = W.cpu()
                    acc["test"][sl, ci] = eval_vectors(W, xte, yte)
                    acc["val"][sl, ci] = eval_vectors(W, xva, yva)
                    # accuracy on its own training subset with its own labels (what it was fitted to)
                    own = []
                    for b in range(B):
                        ii = table[b, :min(int(nsub[b]), 10000)]
                        own.append((fwd_each(W[b:b + 1], xtr[ii][None]).argmax(-1)[0] == ylab[b, ii]).float().mean())
                    acc["train_own"][sl, ci] = torch.stack(own).cpu()
                    acc["train_clean_all"][sl, ci] = eval_vectors(W, xtr[:10000], ytr[:10000])
                ci += 1
                say(f"runs {sl.start}-{sl.stop - 1} step {step}: test mean {acc['test'][sl, ci - 1].mean():.4f} "
                    f"min {acc['test'][sl, ci - 1].min():.4f} max {acc['test'][sl, ci - 1].max():.4f}")
        del table, ylab, flip, wrong, m, v, V
        torch.cuda.empty_cache()
    secs = time.perf_counter() - tic
    torch.save(dict(V=Vs, ckpts=CKPTS, hp={k: torch.as_tensor(a) for k, a in hp.items()}, acc=acc, train_secs=secs,
                    steps=STEPS, batch=BS), WORK / "repzoo.pt")
    fin = acc["test"][:, -1]
    say(f"saved {N_RUNS} runs x {len(CKPTS)} checkpoints in {secs:.0f} s; final test acc "
        f"mean {fin.mean():.4f}, quartiles {fin.quantile(torch.tensor([.25, .5, .75])).tolist()}")


if __name__ == "__main__":
    main()
