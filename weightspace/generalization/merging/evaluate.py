"""One evaluation for every way of producing merged models (so all are judged identically).

For merged 20-way models M[p] built from parent pairs (A_i, B_j):
  union_acc        20-way accuracy on the 20k union test set (MNIST test + Fashion test)
  mnist_acc / fmnist_acc   20-way accuracy on each half
  faithful_A / faithful_B  parent specificity: on test images where the model's own parent
                   and a different parent disagree (and the merge picks one of the two),
                   the share where the merge sides with its OWN parent. 0.5 = ignores which
                   parents it was given; 1.0 = follows them exactly.
  pair_agree       mean pairwise 20-way prediction agreement between merges of different pairs
  ens10_gain       accuracy of averaging 10 merges' probabilities minus their mean accuracy
"""
from __future__ import annotations

import torch

from weightspace.core.mlp_kclass import DEVICE, forward, load_data, predictions


@torch.no_grad()
def evaluate(M, pairs, A, B):
    d = load_data()
    un, mn, fm = d["un"], d["mn"], d["fm"]
    M = M.float()
    pu = predictions(M, un["xte"], 20)
    acc = (pu == un["yte"][None]).float().mean(1).cpu()
    n_mn = len(mn["yte"])
    acc_mn = (pu[:, :n_mn] == mn["yte"][None]).float().mean(1).cpu()
    acc_fm = (pu[:, n_mn:] == (fm["yte"] + 10)[None]).float().mean(1).cpu()

    def faith(par_idx, P, x, cols):
        own = predictions(P[par_idx], x, 10)                       # [n, N] parent predictions
        other_idx = torch.roll(torch.as_tensor(par_idx), 1)        # a different parent for each pair
        other = predictions(P[other_idx], x, 10)
        m = predictions(M, x, 20, cols=cols)                       # merge's within-domain answer
        dis = own != other
        side_own = ((m == own) & dis).float().sum(1)
        side_other = ((m == other) & dis).float().sum(1)
        return (side_own / (side_own + side_other).clamp(min=1)).cpu(), \
            (m == own).float().mean(1).cpu(), (m == other).float().mean(1).cpu()
    fA, agA, agA_o = faith([p[0] for p in pairs], A, mn["xte"], list(range(10)))
    fB, agB, agB_o = faith([p[1] for p in pairs], B, fm["xte"], list(range(10, 20)))

    n = min(10, len(M))
    agree = torch.stack([(pu[i] == pu[j]).float().mean() for i in range(n) for j in range(i + 1, n)]).mean().item() if n > 1 else 1.0
    probs = torch.stack([forward(M[i:i + 1].to(DEVICE), un["xte"], 20)[0].softmax(-1) for i in range(n)]).mean(0)
    ens = (probs.argmax(-1) == un["yte"]).float().mean().item()
    return dict(n=len(M), union_acc=acc.mean().item(), union_std=acc.std().item() if len(M) > 1 else 0.0,
                union_min=acc.min().item(), union_max=acc.max().item(),
                mnist_acc=acc_mn.mean().item(), fmnist_acc=acc_fm.mean().item(),
                faithful_A=fA.mean().item(), faithful_B=fB.mean().item(),
                agree_own_A=agA.mean().item(), agree_other_A=agA_o.mean().item(),
                agree_own_B=agB.mean().item(), agree_other_B=agB_o.mean().item(),
                pair_agree=agree, ens10_acc=ens, ens10_gain=ens - acc[:n].mean().item(),
                per_model=acc.tolist())
