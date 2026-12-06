"""Step 2: parent pairs and the merge targets the generator learns to match.

Train pairs: 512 random (A_i, B_j) with i, j in 0..79.  Test pairs: 64 from parents
80..95 that the generator never sees.

For every pair: the naive merge (averaged hidden layers, stacked heads) is used as the
starting point and trained on the union data with the full joint recipe (15,600 steps).
The result C_ij is 'the merge that training would give' — it depends on both parents,
so the generator has a real input -> output relationship to learn.

Baselines on the test pairs (all logged with the same evaluation):
  naive merge (0 steps); naive merge + 100 / 300 / 1,000 / 3,000 steps; + full (= C_ij);
  joint training from scratch at 1,000 / 3,000 / full steps (no parents at all).
"""
from __future__ import annotations

import torch

from weightspace.core.mlp_kclass import CKPT, init_vectors, load_data, log_result, naive_merge, train_batched
from weightspace.generalization.merging.evaluate import evaluate

FULL = 15600


def main():
    z = torch.load(CKPT / "zoo.pt", weights_only=False)
    A, B, C = z["A"], z["B"], z["C"]
    d = load_data()
    un = d["un"]
    g = torch.Generator().manual_seed(7)
    tr = torch.stack([torch.randint(0, 80, (512,), generator=g), torch.randint(0, 80, (512,), generator=g)], 1)
    allte = torch.cartesian_prod(torch.arange(80, 96), torch.arange(80, 96))
    te = allte[torch.randperm(len(allte), generator=g)[:64]]
    pairs = torch.cat([tr, te])
    N0 = naive_merge(A[pairs[:, 0]], B[pairs[:, 1]])
    print(f"merging {len(pairs)} pairs with the full joint recipe", flush=True)
    Cij, t_full = train_batched(N0, un["xtr"], un["ytr"], 20, FULL, seed=11, log=lambda s: print(s, flush=True))
    torch.save(dict(train_pairs=tr, test_pairs=te, naive=N0, Cij=Cij, t_full_per_model=t_full / len(pairs)),
                CKPT / "pairs.pt")

    te_l = te.tolist()
    nte = N0[512:]
    base = dict(kind="baseline", parents="test pairs (unseen parents 80-95)")
    log_result(dict(name="naive_merge", note="average hidden layers, stack output heads; 0 training", **base,
                    time_per_model=0.0, **evaluate(nte, te_l, A, B)))
    for steps in (100, 300, 1000, 3000):
        V, t = train_batched(nte, un["xtr"], un["ytr"], 20, steps, seed=20 + steps)
        log_result(dict(name=f"naive_ft_{steps}", note=f"naive merge + {steps} steps of joint training", **base,
                        steps=steps, time_per_model=t / len(nte), **evaluate(V, te_l, A, B)))
    log_result(dict(name=f"naive_ft_{FULL}", note="naive merge + full joint training (= the generator's targets C_ij)",
                    **base, steps=FULL, time_per_model=t_full / len(pairs), **evaluate(Cij[512:], te_l, A, B)))
    for steps in (1000, 3000):
        V, t = train_batched(init_vectors(64, 20, 30 + steps), un["xtr"], un["ytr"], 20, steps, seed=40 + steps)
        log_result(dict(name=f"scratch_{steps}", note=f"joint training from random init, {steps} steps (ignores the parents)",
                        **base, steps=steps, time_per_model=t / 64, **evaluate(V, te_l, A, B)))
    log_result(dict(name=f"scratch_{FULL}", note="joint training from random init, full recipe (zoo C)", **base, steps=FULL,
                    time_per_model=z["times"]["C_batched"], time_single=z["times"]["C_single"],
                    **evaluate(C, [tuple(p) for p in te_l[:len(C)]], A, B)))


if __name__ == "__main__":
    main()
