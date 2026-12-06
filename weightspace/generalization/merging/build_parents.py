"""Step 1: the parents and the joint-training reference.

  A: 96 MLPs 784-128-64-10 on MNIST           (7,800 steps = 20 epochs of 50k)
  B: 96 MLPs 784-128-64-10 on Fashion-MNIST   (7,800 steps)
  C: 32 MLPs 784-128-64-20 on the union        (15,600 steps = 20 epochs of 100k)
All with the G1 recipe (Adam 1e-3, cosine, batch 128), trained 64 at a time.

Then: Git Re-Basin weight matching of every A to A_0, every B to B_0, every C to C_0,
and activation matching of B_0 to A_0 on union images (applied to all B), so that
'hidden unit r' means as nearly the same thing as possible in every parent.
"""
from __future__ import annotations

import torch

from weightspace.core.mlp_kclass import (CKPT, DEVICE, accuracy, activation_matching, apply_perm, init_vectors, load_data,
                     log_result, naive_merge, train_batched, weight_matching)

N_AB, N_C = 96, 32


def align_all(V, k):
    out = [V[0]]
    for i in range(1, len(V)):
        P1, P2 = weight_matching(V[0], V[i], k)
        out.append(apply_perm(V[i][None], k, P1, P2)[0])
    return torch.stack(out)


def main():
    d = load_data()
    mn, fm, un = d["mn"], d["fm"], d["un"]
    say = lambda s: print(s, flush=True)

    say("training A (MNIST)")
    A, tA = train_batched(init_vectors(N_AB, 10, 1), mn["xtr"], mn["ytr"], 10, 7800, seed=1, log=say)
    say("training B (Fashion-MNIST)")
    B, tB = train_batched(init_vectors(N_AB, 10, 2), fm["xtr"], fm["ytr"], 10, 7800, seed=2, log=say)
    say("training C (union, joint)")
    C, tC = train_batched(init_vectors(N_C, 20, 3), un["xtr"], un["ytr"], 20, 15600, seed=3, log=say)
    say("timing one joint model trained alone")
    _, tC1 = train_batched(init_vectors(1, 20, 4), un["xtr"], un["ytr"], 20, 15600, seed=4)

    accA0 = accuracy(A.to(DEVICE), mn["xte"], mn["yte"], 10)
    say("aligning")
    A, B, C = align_all(A, 10), align_all(B, 10), align_all(C, 20)
    P1, P2 = activation_matching(A[0], B[0], 10, un["xtr"][torch.randperm(len(un["xtr"]))[:20000].to(DEVICE)])
    B = apply_perm(B, 10, P1, P2)
    accA = accuracy(A.to(DEVICE), mn["xte"], mn["yte"], 10)
    accB = accuracy(B.to(DEVICE), fm["xte"], fm["yte"], 10)
    assert (accA - accA0).abs().max() < 1e-6, "alignment changed a function"
    accC = accuracy(C.to(DEVICE), un["xte"], un["yte"], 20)
    accC_mn = accuracy(C.to(DEVICE), mn["xte"], mn["yte"], 20)
    accC_fm = accuracy(C.to(DEVICE), fm["xte"], fm["yte"] + 10, 20)
    M = naive_merge(A[:N_C], B[:N_C])
    accM = accuracy(M.to(DEVICE), un["xte"], un["yte"], 20)

    torch.save(dict(A=A, B=B, C=C, accA=accA, accB=accB, accC=accC, accC_mn=accC_mn, accC_fm=accC_fm,
                    times=dict(A=tA / N_AB, B=tB / N_AB, C_batched=tC / N_C, C_single=tC1)), CKPT / "zoo.pt")
    log_result(dict(name="zoo", kind="zoo",
                    A_mnist_test=accA.mean().item(), A_std=accA.std().item(),
                    B_fmnist_test=accB.mean().item(), B_std=accB.std().item(),
                    C_union_test=accC.mean().item(), C_std=accC.std().item(),
                    C_mnist_part=accC_mn.mean().item(), C_fmnist_part=accC_fm.mean().item(),
                    naive_merge_union_test=accM.mean().item(),
                    time_per_model=dict(A=tA / N_AB, B=tB / N_AB, C_batched=tC / N_C, C_single=tC1)))


if __name__ == "__main__":
    main()
