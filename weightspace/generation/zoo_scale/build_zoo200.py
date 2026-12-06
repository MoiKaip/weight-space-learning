"""G3, step 1: expand the Fashion-MNIST zoo from 10 to 200 trained originals.

  * models 0-9  = the 10 G1 originals, unchanged (trained one at a time, seeds 0-9),
                  flagged original=True; their mean test accuracy stays THE BAR (0.89027).
  * models 10-199 = 190 new originals, seeds 10-199, with the identical recipe:
      PyTorch default init drawn exactly as MLP() under seed_all(seed); Adam lr 1e-3;
      cosine schedule over 7,800 steps; batch 128; 20 epochs; a fresh shuffle of the 50k
      training images every epoch (separately for every model).
    The only difference: they are trained 64 at a time as one tensor (batched; Adam is
    element-wise, so the arithmetic per model is the same as training alone).
  * snapshots: every 100 steps in the last 5 epochs (steps 5,900 ... 7,800 = 20 per model,
    the last equal to the final weights). For the originals these are taken from their
    G1 snapshots (every 10 steps from 5,860) at exactly the same steps.
Output: <work>/generation/zoo_scale/zoo200_raw.pt
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from weightspace import paths
from weightspace.core.mlp import (CKPT_DIR, DEVICE, MLP, Timer, batched_forward, eval_vectors, load_data,  # noqa: E402
                    model_to_vec, seed_all)

WORK = paths.ZOO_SCALE_WORK
WORK.mkdir(parents=True, exist_ok=True)
SNAP_STEPS = list(range(5900, 7801, 100))  # 20 steps


def train_new(seeds, d, steps=7800, bs=128, chunk=64):
    finals, snaps, secs = [], [], 0.0
    n = d["xtr"].shape[0]
    spe = n // bs
    for c in range(0, len(seeds), chunk):
        S = seeds[c:c + chunk]
        inits = []
        for s in S:
            seed_all(s)
            inits.append(model_to_vec(MLP()))
        P = torch.stack(inits).to(DEVICE).requires_grad_(True)
        opt = torch.optim.Adam([P], lr=1e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        g = torch.Generator(device=DEVICE).manual_seed(10_000 + c)
        sn, step = [], 0
        for ep in range(steps // spe):
            perm = torch.argsort(torch.rand(len(S), n, device=DEVICE, generator=g), dim=1)  # own shuffle per model
            for i in range(spe):
                with Timer() as t:
                    idx = perm[:, i * bs:(i + 1) * bs]
                    lg = batched_forward_per(P, d["xtr"][idx])
                    loss = F.cross_entropy(lg.reshape(-1, 10), d["ytr"][idx].reshape(-1)) * len(S)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    sch.step()
                secs += t.elapsed
                step += 1
                if step in SNAP_STEPS:
                    sn.append(P.detach().half().cpu())
        finals.append(P.detach().cpu())
        snaps.append(torch.stack(sn, 1))
        print(f"  models {S[0]}-{S[-1]} done ({secs:.0f}s of training so far)", flush=True)
    return torch.cat(finals), torch.cat(snaps), secs


def batched_forward_per(V, X):
    """V [B, D], X [B, N, 784] (own images per model) -> [B, N, 10]."""
    from weightspace.core.mlp import unpack
    p = unpack(V)
    h = F.relu(torch.einsum("bnd,bhd->bnh", X, p["W1"]) + p["b1"][:, None])
    h = F.relu(torch.einsum("bnd,bhd->bnh", h, p["W2"]) + p["b2"][:, None])
    return torch.einsum("bnd,bhd->bnh", h, p["W3"]) + p["b3"][:, None]


def main():
    d = load_data()
    z = torch.load(CKPT_DIR / "zoo.pt", weights_only=False)          # G1 originals, unaligned
    orig_steps = [5860 + 10 * k for k in range(z["snapshots"].shape[1])]
    pick = [orig_steps.index(s) for s in SNAP_STEPS]
    of, osn = z["finals"].float(), z["snapshots"][:, pick].half()
    print(f"originals: {tuple(of.shape)}, snapshots at the new steps {tuple(osn.shape)}", flush=True)
    seeds = list(range(10, 200))
    t0 = time.time()
    nf, nsn, secs = train_new(seeds, d)
    F_ = torch.cat([of, nf])
    S_ = torch.cat([osn, nsn])
    te = eval_vectors(F_.to(DEVICE), d["xte"], d["yte"])
    va = eval_vectors(F_.to(DEVICE), d["xva"], d["yva"])
    tr = eval_vectors(F_.to(DEVICE), d["xtr"][:10000], d["ytr"][:10000])
    torch.save(dict(finals=F_, snapshots=S_, seeds=list(range(200)), original=[i < 10 for i in range(200)],
                    test_acc=te, val_acc=va, train_acc_10k=tr, snap_steps=SNAP_STEPS,
                    orig_train_times=z["train_times"], new_train_secs_total=secs, new_count=len(seeds)),
               WORK / "zoo200_raw.pt")
    print(f"zoo200: originals {te[:10].mean():.5f} ± {te[:10].std():.5f}; new 190 {te[10:].mean():.5f} ± {te[10:].std():.5f}; "
          f"all 200 {te.mean():.5f} (min {te.min():.4f}, max {te.max():.4f}); batched training {secs:.0f}s "
          f"= {secs / len(seeds):.2f}s per model; wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
