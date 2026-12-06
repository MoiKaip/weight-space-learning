"""Fair test, step 1 (29 Oct): the leak-free split, a body that never saw a novel class, and class tokens
that use nothing a novel class would not have.

Why. In the first two queues (a) the 103-way model whose body the --base generators start from was
trained on the 'held-out' classes, (b) 9 of the 12 held-out classes have a same-concept twin that was
trained on (MNIST 7 ~ balanced 7, letters m ~ balanced M, ...) and the class name is in the token, and
(c) tokens of a held-out class come from zoo networks trained on it (saliency, output row, confident
images). Here:

  split    fair_split() (p4common): 25 novel classes = the 12 held-out closed under twins; meta-
           validation classes for checkpoint selection; 32-image support set per class.
  body     5 networks 784-128-64-78 trained on the 78 base classes only (same recipe as allclass:
           Adam 1e-3, cosine, batch 128, 20 epochs of their images) -> body_fair.pt. Used as the
           frozen feature extractor of the baselines, as --base fair, and for the token features.
  tokens   tokens_fair.pt, view v of class c (10 views):
             novel class: its 32 support images through body network v % 5
             base class:  view 0 = its support images, views 1-9 = other random 32-image draws
           features: proto, spread (pixels; group inp) and mean h1, h2 of the body (group hid).
           No zoo network, saliency, output row or confidence-based image choice is used.
           EX = the support images (the staged generator's exemplars).
"""
from __future__ import annotations

import torch

from weightspace.generalization.class_subsets.common import (C, CLASSES, DEVICE, N_SUP, N_ZOO, WORK, acts, fair_bank, fair_split, init_vectors, log_exp, say,
                      steps_of, train_loop)
from weightspace.core.datasets import acc_of


def main():
    f = fair_split()
    B = fair_bank()
    say(f"novel ({len(f['novel'])}): {f['novel_names']}")
    say(f"metaval ({len(f['metaval'])}): {f['metaval_names']}")
    base = f["base"]
    K = len(base)
    to_local = torch.full((C,), -1, dtype=torch.long, device=DEVICE)
    to_local[torch.tensor(base, device=DEVICE)] = torch.arange(K, device=DEVICE)

    tr = B.pool["fs"][to_local[B.G["tr"][B.pool["fs"]]] >= 0]           # every training image of a base class
    steps = steps_of(20 * (len(tr) // 128))

    def batch(g, n=5):
        idx = tr[torch.randint(0, len(tr), (n, 128), device=DEVICE, generator=g)]
        return B.xg(idx, "tr"), to_local[B.G["tr"][idx]]
    say(f"[body_fair] 5 x 784-128-64-{K} on the base classes, {steps} steps")
    A, t = train_loop(init_vectors(5, K, 9300), K, steps, 1e-3, batch, seed=9300)
    with torch.no_grad():
        te = torch.nonzero(to_local[B.G["te"]] >= 0).squeeze(1)
        acc = acc_of(A, B.xg(te, "te"), to_local[B.G["te"][te]], K)
    torch.save(dict(finals=A.cpu(), k=K, gids=base, test=acc, steps=steps, time=t), WORK / "body_fair.pt")
    say(f"[body_fair] {K}-way test acc {acc.mean():.4f} ({t:.0f}s)")
    log_exp(dict(name="body_fair", k=K, test=acc.mean().item(), steps=steps, train_time=t))

    feat = {n: torch.zeros(C, N_ZOO, d) for n, d in (("proto", 784), ("spread", 784), ("h1", 128), ("h2", 64))}
    EX = torch.zeros(C, N_SUP, 784, dtype=torch.float16)
    g = torch.Generator(device=DEVICE).manual_seed(4400)
    novel = set(f["novel"])
    with torch.no_grad():
        for c in range(C):
            sup = torch.tensor(f["support"][c], device=DEVICE)
            EX[c] = B.xg(sup, "tr").half().cpu()
            a, n = int(B.start["tr"][c]), int(B.count["tr"][c])
            for v in range(N_ZOO):
                idx = sup if (c in novel or v == 0) else B.pool["tr"][a + torch.randperm(n, device=DEVICE, generator=g)[:N_SUP]]
                x = B.xg(idx, "tr")
                h1, h2, _ = acts(A[v % 5:v % 5 + 1].to(DEVICE), x, K)
                for name, val in (("proto", x.mean(0)), ("spread", x.std(0)), ("h1", h1[0].mean(0)), ("h2", h2[0].mean(0))):
                    feat[name][c, v] = val.cpu()
    torch.save(dict(feat=feat, EX=EX, classes=CLASSES, src="fair"), WORK / "tokens_fair.pt")
    say("saved tokens_fair.pt: " + ", ".join(f"{n}{tuple(v.shape)}" for n, v in feat.items()))


if __name__ == "__main__":
    main()
