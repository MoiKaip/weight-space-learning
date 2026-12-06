"""Step 2: Git Re-Basin weight matching (Ainsworth et al., 2023).

Permuting hidden units is an exact symmetry of the MLP. We align every run to
run 0: one permutation per run is found from its final weights (coordinate
descent over the two hidden layers, Hungarian assignment on the summed
incoming+outgoing weight correlations) and applied to the run's final weights
and to all of its trajectory snapshots (same basin, so the same permutation).
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from weightspace.core.mlp import (CKPT_DIR, DEVICE, eval_vectors, load_data, pack, unpack)


def apply_perm(V, P1, P2):
    """V [B, D]; P1 perm of 128 hidden units, P2 perm of 64."""
    p = unpack(V)
    q = dict(W1=p["W1"][:, P1], b1=p["b1"][:, P1],
             W2=p["W2"][:, P2][:, :, P1], b2=p["b2"][:, P2],
             W3=p["W3"][:, :, P2], b3=p["b3"])
    return pack(q)


def weight_matching(ref, tgt, iters=50, seed=0):
    r, t = unpack(ref[None]), unpack(tgt[None])
    r = {k: v[0].double() for k, v in r.items()}
    t = {k: v[0].double() for k, v in t.items()}
    P = [np.arange(128), np.arange(64)]
    rng = np.random.default_rng(seed)
    for _ in range(iters):
        changed = False
        for h in rng.permutation(2):
            if h == 0:
                A = r["W1"] @ t["W1"].T + torch.outer(r["b1"], t["b1"])
                A += r["W2"].T @ t["W2"][P[1]]           # outgoing, rows permuted by P2
            else:
                A = r["W2"] @ t["W2"][:, P[0]].T + torch.outer(r["b2"], t["b2"])
                A += r["W3"].T @ t["W3"]
            ri, ci = linear_sum_assignment(A.numpy(), maximize=True)
            new = ci[np.argsort(ri)]
            changed |= not np.array_equal(new, P[h])
            P[h] = new
        if not changed:
            break
    return torch.as_tensor(P[0]), torch.as_tensor(P[1])


def main():
    z = torch.load(CKPT_DIR / "zoo.pt", weights_only=False)
    Fv, S = z["finals"], z["snapshots"]  # [R, D], [R, K, D]
    d = load_data()
    al_f, al_s = [Fv[0]], [S[0]]
    for i in range(1, len(Fv)):
        P1, P2 = weight_matching(Fv[0], Fv[i])
        al_f.append(apply_perm(Fv[i][None], P1, P2)[0])
        al_s.append(apply_perm(S[i], P1, P2))
    AF, AS = torch.stack(al_f), torch.stack(al_s)

    # function preserved?
    a0 = eval_vectors(Fv.to(DEVICE), d["xte"], d["yte"])
    a1 = eval_vectors(AF.to(DEVICE), d["xte"], d["yte"])
    print("max acc change after permutation:", (a0 - a1).abs().max().item())
    db = ((Fv[1:] - Fv[0]) ** 2).sum(1).mean().item()
    da = ((AF[1:] - AF[0]) ** 2).sum(1).mean().item()
    print(f"mean L2^2 to ref: before {db:.1f}  after {da:.1f}  ({100 * (1 - da / db):.1f}% lower)")

    # linear-mode-connectivity check: midpoint of ref and each run
    mid_raw = eval_vectors(((Fv[0] + Fv[1:]) / 2).to(DEVICE), d["xte"], d["yte"])
    mid_al = eval_vectors(((AF[0] + AF[1:]) / 2).to(DEVICE), d["xte"], d["yte"])
    print(f"midpoint acc  raw {mid_raw.mean():.4f}  aligned {mid_al.mean():.4f}")
    torch.save({**z, "finals": AF, "snapshots": AS,
                "align_stats": dict(l2_before=db, l2_after=da,
                                    mid_raw=mid_raw.mean().item(),
                                    mid_aligned=mid_al.mean().item())},
               CKPT_DIR / "zoo_aligned.pt")


if __name__ == "__main__":
    main()
