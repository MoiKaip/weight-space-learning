"""Merge v2, step 1: 96 Kuzushiji-MNIST parents, aligned like the others, and the
per-combination baselines every merge generator is compared with.

Baselines for each combo on 64 pairs of unseen test parents (80-95):
  naive merge; naive merge + 100 / 300 / 1,000 steps of joint training;
  32 networks trained jointly from scratch on that combo (full 15,600 steps) = the bar.
"""
from __future__ import annotations

import json

import torch

from weightspace.generalization.merging.pairings import COMBOS, combo_split, data, evaluate_combo, pools, test_pairs
from weightspace.core.mlp_kclass import (CKPT, RES, DEVICE, activation_matching, apply_perm, init_vectors, naive_merge, train_batched,
                     weight_matching, log_result)

LOG2 = RES / "experiments_v2.jsonl"


def log2(rec):
    with open(LOG2, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("LOGGED", json.dumps({k: v for k, v in rec.items() if not isinstance(v, (list, dict))}), flush=True)


def main():
    d = data()
    if not (CKPT / "zoo_km.pt").exists():
        K, t = train_batched(init_vectors(96, 10, 5), d["km"]["xtr"], d["km"]["ytr"], 10, 7800, seed=5,
                             log=lambda s: print(s, flush=True))
        al = [K[0]]
        for i in range(1, 96):
            P1, P2 = weight_matching(K[0], K[i], 10)
            al.append(apply_perm(K[i][None], 10, P1, P2)[0])
        K = torch.stack(al)
        A = torch.load(CKPT / "zoo.pt", weights_only=False)["A"]
        mix = torch.cat([d["mn"]["xtr"][:10000], d["km"]["xtr"][:10000]])
        P1, P2 = activation_matching(A[0], K[0], 10, mix)
        K = apply_perm(K, 10, P1, P2)
        from weightspace.core.mlp_kclass import accuracy
        acc = accuracy(K.to(DEVICE), d["km"]["xte"], d["km"]["yte"], 10)
        torch.save(dict(K=K, accK=acc, time_per_model=t / 96), CKPT / "zoo_km.pt")
        print(f"KMNIST parents: {acc.mean():.4f} ± {acc.std():.4f}", flush=True)
    P, _ = pools()
    for ci, c in enumerate(COMBOS):
        te = test_pairs(ci)
        N0 = naive_merge(P[c[0]][[p[0] for p in te]], P[c[1]][[p[1] for p in te]])
        x, y, _ = combo_split(c, "tr")
        dd = dict(xtr=x, ytr=y)
        log2(dict(name="naive_merge", kind="baseline", time_per_model=0.0, **evaluate_combo(N0, te, c, P)))
        for steps in (100, 300, 1000):
            V, t = train_batched(N0, x, y, 20, steps, seed=70 + steps)
            log2(dict(name=f"naive_ft_{steps}", kind="baseline", steps=steps, time_per_model=t / 64, **evaluate_combo(V, te, c, P)))
        V, t = train_batched(init_vectors(32, 20, 77), x, y, 20, 15600, seed=77)
        log2(dict(name="scratch_full", kind="baseline", steps=15600, time_per_model=t / 32,
                  **evaluate_combo(V, te[:32], c, P)))
    torch.save(dict(test_pairs_seed=9), CKPT / "v2_baselines_done.pt")


if __name__ == "__main__":
    main()
