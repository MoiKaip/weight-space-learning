"""C1: compression (accuracy vs compression ratio) and combination (many models -> one).

Proposal: "Compression will be evaluated on accuracy versus compression ratio, and combination will be
evaluated on accuracy and usefulness of any effectively combined networks."

Models: the 200-model Fashion-MNIST zoo of G3. Held-out set = models 0-49 (contains the 10 G1
originals that define the bar); models 50-199 are the "zoo" that zoo-level methods may learn from.
Uncompressed classifier: 109,386 float32 numbers = 437,544 bytes.

C1.1  per-model compression (no other models needed): uniform quantization (per-row scale/offset),
      global magnitude pruning (+ int8 values), per-layer low-rank SVD.
C1.2  weight-space (zoo-level) compression: a held-out network is stored relative to what the zoo shares
        projection   k coefficients on the zoo's principal directions (raw vs aligned zoo)
        delta        quantize (network - zoo mean) instead of the network (raw vs aligned mean)
        subspace     TRAIN a new network with only k free numbers inside the zoo's principal subspace,
                     vs a random k-dim subspace (intrinsic dimension, Li et al. 2018): how much does the
                     zoo's structure buy? (better than random = structure is real)
C1.3  are generated networks as compressible as trained ones? (G3 hypernetwork / DiT samples)
C1.4  combination: weight averages ("soups") of N networks, raw vs aligned, +- short repair,
      against the ensemble of the same N (N x the cost) and single models.
Output: results/compression/compress_results.json
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from weightspace import paths
from weightspace.core.zoo_utils import (BAR, D_PARAMS, DEVICE, FP32_BYTES, PARAM_SPEC, SMOKE, ZOO200, batched_forward, eval_vectors,
                      load_data, pack, save_json, say, unpack)

WM200 = paths.ZOO_SCALE_WORK / "wm200"   # the weight-matched 200-network zoo condition of G3
N_TEST = 10 if SMOKE else 50
WEIGHTS = [n for n, s in PARAM_SPEC if len(s) == 2]


def acc_of(V, d):
    return eval_vectors(V.to(DEVICE), d["xte"], d["yte"])


def point(method, family, nbytes, accs, **kw):
    a = accs.float()
    return dict(method=method, family=family, bytes=float(nbytes), ratio=FP32_BYTES / float(nbytes),
                acc_mean=float(a.mean()), acc_min=float(a.min()), acc_max=float(a.max()), **kw)


# ---------------------------------------------------------------------------------------------------
# per-model methods
# ---------------------------------------------------------------------------------------------------
def quantize(V, bits):
    """Per-row affine quantization of every weight matrix, per-tensor for biases; 2 fp16 numbers per group."""
    p = unpack(V)
    q, groups = {}, 0
    for k, t in p.items():
        g = t if t.dim() == 3 else t[:, None, :]          # [B, rows, cols]
        lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
        s = (hi - lo).clamp(min=1e-12) / (2 ** bits - 1)
        r = torch.round((g - lo) / s) * s + lo
        q[k] = r.reshape(t.shape)
        groups += g.shape[1]
    return pack(q), D_PARAMS * bits / 8 + groups * 4


def prune(V, keep, int8=False):
    """Global magnitude pruning of the weight matrices (biases kept, fp16). Storage: values + bitmask."""
    p = unpack(V)
    W = torch.cat([p[k].reshape(V.shape[0], -1) for k in WEIGHTS], 1)
    nk = int(round(keep * W.shape[1]))
    thr = W.abs().kthvalue(W.shape[1] - nk + 1, dim=1, keepdim=True).values if nk < W.shape[1] else W.abs().min(1, keepdim=True).values
    q = {}
    for k in p:
        t = p[k]
        if k in WEIGHTS:
            t = t * (t.abs() >= thr.view(-1, *([1] * (t.dim() - 1)))).to(t.dtype)
            if int8:
                s = t.abs().amax(dim=tuple(range(1, t.dim())), keepdim=True) / 127
                t = torch.round(t / s.clamp(min=1e-12)) * s
        q[k] = t
    nb = sum(p[k][0].numel() for k in p if k not in WEIGHTS)
    vb = 1 if int8 else 2
    index = min(W.shape[1] / 8, nk * 4)                    # bitmask, or 32-bit positions if sparser
    return pack(q), nk * vb + index + nb * 2 + (len(WEIGHTS) * 2 if int8 else 0)


def lowrank(V, r):
    p = unpack(V)
    q, nbytes = {}, 0
    for k, t in p.items():
        if k in WEIGHTS and r < min(t.shape[1:]):
            U, S, Vh = torch.linalg.svd(t, full_matrices=False)
            q[k] = (U[..., :r] * S[:, None, :r]) @ Vh[:, :r]
            nbytes += 2 * r * (t.shape[1] + t.shape[2])
        else:
            q[k] = t
            nbytes += 2 * t[0].numel()
    return pack(q), nbytes


def per_model_curve(V, d, tag):
    pts = [point("float32 (none)", "none", FP32_BYTES, acc_of(V, d), model_set=tag)]
    for b in [16, 8, 6, 5, 4, 3, 2]:
        if b == 16:
            pts.append(point("float16", "quantize", D_PARAMS * 2, acc_of(V.half().float(), d), model_set=tag, bits=16))
            continue
        W, nb = quantize(V.to(DEVICE), b)
        pts.append(point(f"{b}-bit", "quantize", nb, acc_of(W, d), model_set=tag, bits=b))
    for keep in [0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01]:
        W, nb = prune(V.to(DEVICE), keep)
        pts.append(point(f"prune keep {keep:.0%}", "prune", nb, acc_of(W, d), model_set=tag, keep=keep))
        W, nb = prune(V.to(DEVICE), keep, int8=True)
        pts.append(point(f"prune keep {keep:.0%} + int8", "prune+int8", nb, acc_of(W, d), model_set=tag, keep=keep))
    for r in [64, 32, 16, 8, 4, 2, 1]:
        W, nb = lowrank(V.to(DEVICE), r)
        pts.append(point(f"rank {r}", "low-rank", nb, acc_of(W, d), model_set=tag, rank=r))
    return pts


# ---------------------------------------------------------------------------------------------------
# zoo-level methods
# ---------------------------------------------------------------------------------------------------
def basis(Z, k):
    Z = Z.to(DEVICE)
    mu = Z.mean(0)
    _, S, Vh = torch.linalg.svd(Z - mu, full_matrices=False)
    ev = (S ** 2) / (S ** 2).sum()
    return mu, Vh[:k].T.contiguous(), ev.cpu()


def subspace_train(offset, U, d, steps, n_seeds, lr=0.05, bs=256):
    """Train c in V = offset + U c (k free numbers) on the training set. n_seeds independent starts c~N(0, 0.01)."""
    k = U.shape[1]
    g = torch.Generator(device=DEVICE).manual_seed(11)
    c = (0.01 * torch.randn(n_seeds, k, generator=g, device=DEVICE)).requires_grad_(True)
    opt = torch.optim.Adam([c], lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    xtr, ytr = d["xtr"], d["ytr"]
    for st in range(steps):
        i = torch.randint(0, xtr.shape[0], (bs,), generator=g, device=DEVICE)
        V = offset[None] + c @ U.T
        loss = F.cross_entropy(batched_forward(V, xtr[i]).reshape(-1, 10), ytr[i].repeat(n_seeds))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        return acc_of(offset[None] + c @ U.T, d)


def random_orthonormal(k, seed):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(D_PARAMS, k, generator=g, device=DEVICE))
    return Q


def default_init(seed):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    p = {}
    for name, shape in PARAM_SPEC:
        fan_in = shape[1] if len(shape) == 2 else {"b1": 784, "b2": 128, "b3": 64}[name]
        p[name] = ((torch.rand(1, *shape, generator=g, device=DEVICE) * 2 - 1) / math.sqrt(fan_in))
    return pack(p)[0]


# ---------------------------------------------------------------------------------------------------
def main():
    d = load_data()
    raw = torch.load(ZOO200, map_location="cpu", weights_only=False)["finals"]
    ali = torch.load(WM200 / "checkpoints" / "zoo_aligned.pt", map_location="cpu", weights_only=False)["finals"]
    te, zo = slice(0, N_TEST), slice(50, 200)
    out = dict(n_test=N_TEST, n_zoo=150, fp32_bytes=FP32_BYTES, bar=BAR)
    base = acc_of(raw[te], d)
    out["test_models_acc"] = float(base.mean())
    say(f"held-out models 0-{N_TEST - 1}: mean test acc {base.mean():.4f}")

    # ---- C1.1 per-model --------------------------------------------------------------------------
    say("per-model compression")
    out["per_model"] = per_model_curve(raw[te], d, "trained (zoo 0-49)")
    for p in out["per_model"]:
        say(f"  {p['method']:24s} x{p['ratio']:6.1f}  acc {p['acc_mean']:.4f}")

    # ---- C1.2 zoo-level ----------------------------------------------------------------------------
    say("zoo-level: projection and delta coding")
    zl = []
    ks = [1, 2, 5, 10, 20, 50, 100, 149]
    for name, Z in (("raw zoo", raw), ("aligned zoo", ali)):
        mu, U, ev = basis(Z[zo], 149)
        out.setdefault("zoo_variance", {})[name] = [round(float(x), 5) for x in ev.cumsum(0)[:149]]
        X = Z[te].to(DEVICE) - mu
        for k in ks:
            Wk = mu + (X @ U[:, :k]) @ U[:, :k].T
            zl.append(point(f"{name}: project on {k} directions", "zoo projection", 2 * k, acc_of(Wk, d), zoo=name, k=k,
                            amortized_bytes=2 * k + 2 * k * D_PARAMS / 200))
        zl.append(point(f"{name}: mean only", "zoo projection", 2, acc_of(mu[None], d), zoo=name, k=0))
        for b in [8, 6, 5, 4, 3, 2]:
            Wq, nb = quantize(X, b)
            zl.append(point(f"{name}: mean + {b}-bit difference", "zoo delta", nb, acc_of(mu + Wq, d), zoo=name, bits=b,
                            amortized_bytes=nb + 4 * D_PARAMS / 200))
        say(f"  {name}: mean alone {acc_of(mu[None], d).item():.4f}; "
            + " ".join(f"k{p['k']}={p['acc_mean']:.3f}" for p in zl if p.get('zoo') == name and 'k' in p and p['k']))
    out["zoo_level"] = zl

    say("subspace training: k free numbers inside the zoo subspace vs a random subspace")
    steps = 150 if SMOKE else 1500
    seeds = 4 if SMOKE else 8
    sub = []
    kss = [1, 2, 5, 10, 20, 50, 100, 149] if not SMOKE else [2, 10]
    mu_a, U_a, _ = basis(ali[zo], 149)
    mu_r, U_r, _ = basis(raw[zo], 149)
    init = default_init(21)
    for k in kss:
        Ur = random_orthonormal(k, 31 + k)
        for label, off, U in [("aligned zoo subspace", mu_a, U_a[:, :k]), ("raw zoo subspace", mu_r, U_r[:, :k]),
                              ("random subspace at aligned zoo mean", mu_a, Ur), ("random subspace at random init", init, Ur)]:
            a = subspace_train(off, U, d, steps, seeds)
            sub.append(dict(space=label, k=k, acc_mean=float(a.mean()), acc_max=float(a.max()), acc_min=float(a.min()),
                            bytes=2 * k, steps=steps))
            say(f"  k={k:4d} {label:38s} acc {a.mean():.4f} (best {a.max():.4f})")
    # reference: the same mean with nothing trained, and full training at the same step budget
    out["subspace"] = sub
    out["subspace_ref"] = dict(aligned_mean_untrained=float(acc_of(mu_a[None], d)), raw_mean_untrained=float(acc_of(mu_r[None], d)))

    # ---- C1.3 generated vs trained -----------------------------------------------------------------
    say("are generated networks as compressible as trained ones?")
    gp = []
    for tag, f in [("hypernetwork (wm200)", "gen_wm200_hyper.pt"), ("guided DiT + 1k fine-tune (wm200)", "gen_wm200_dit_g01_ft1000.pt")]:
        fp = WM200 / "outputs" / f
        if not fp.exists():
            continue
        G = torch.load(fp, map_location="cpu", weights_only=False)["V"][:N_TEST]
        gp += per_model_curve(G, d, tag)
    out["generated"] = gp

    # ---- C1.4 combination ---------------------------------------------------------------------------
    say("combination: soups vs ensembles")
    comb = []
    xtr, ytr = d["xtr"], d["ytr"]
    for N in [1, 2, 3, 5, 10, 20, 50, 100, 200]:
        if N > raw.shape[0]:
            continue
        for name, Z in (("raw", raw), ("aligned", ali)):
            soup = Z[:N].mean(0, keepdim=True).to(DEVICE)
            a = float(acc_of(soup, d))
            # repair: 300 Adam steps of ordinary training from the soup (lr 1e-4)
            W = soup.clone().requires_grad_(True)
            opt = torch.optim.Adam([W], 1e-4)
            g = torch.Generator(device=DEVICE).manual_seed(N)
            for _ in range(20 if SMOKE else 300):
                i = torch.randint(0, xtr.shape[0], (128,), generator=g, device=DEVICE)
                loss = F.cross_entropy(batched_forward(W, xtr[i])[0], ytr[i])
                opt.zero_grad(); loss.backward(); opt.step()
            comb.append(dict(N=N, kind=f"{name} weight average", acc=a, acc_repaired=float(acc_of(W.detach(), d)),
                             cost_x=1))
        with torch.no_grad():
            pr = torch.zeros(d["xte"].shape[0], 10, device=DEVICE)
            for i in range(N):
                pr += torch.softmax(batched_forward(raw[i:i + 1].to(DEVICE), d["xte"])[0], -1)
            comb.append(dict(N=N, kind="ensemble (average outputs)", acc=float((pr.argmax(1) == d["yte"]).float().mean()),
                             cost_x=N))
        say(f"  N={N:3d} " + " ".join(f"{c['kind']}={c['acc']:.4f}" + (f"->{c['acc_repaired']:.4f}" if 'acc_repaired' in c else "")
                                      for c in comb if c["N"] == N))
    out["combination"] = comb
    save_json(out, "compress_results.json", paths.COMPRESSION_RESULTS)
    say("saved results/compression/compress_results.json")


if __name__ == "__main__":
    main()
