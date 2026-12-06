"""Step 1: every trained network made as good as possible, plus the all-classes baseline.

  * zoo_ft_<ds>: each G2 zoo network (10 per dataset, aligned) fine-tuned 1,000 more
    steps (Adam 3e-4, cosine, batch 128, own minibatches; the "ft1000" recipe of earlier
    studies). Generators never see these: they are trained on the un-fine-tuned zoo and
    compared against the fine-tuned one.
  * allclass: 5 networks 784-128-64-103 trained on the pooled training images of all five
    datasets (shared standardization; zoo recipe = Adam 1e-3, cosine, batch 128, 20 epochs
    of the pool), then the same 1,000-step fine-tune -> allclass_ft. This is "one model that
    outputs every class at once".
"""
from __future__ import annotations

import torch

from weightspace.generalization.class_subsets.common import (C, DATASETS, DEVICE, DS_ORDER, WORK, bank, init_vectors, log_exp, say, steps_of, train_loop,
                      zoo_unft)
from weightspace.core.datasets import acc_of


def ds_batch(B, di, k):
    rows = B.ds_rows("tr", di)

    def fn(g, n_models):
        idx = rows[torch.randint(0, len(rows), (n_models, 128), device=DEVICE, generator=g)]
        return B.xd(idx, "tr", di), B.L["tr"][idx]
    return fn


@torch.no_grad()
def ds_test_acc(B, V, di, k):
    rows = B.ds_rows("te", di)
    return acc_of(V, B.xd(rows, "te", di), B.L["te"][rows], k)


def main():
    B = bank()
    for di, ds in enumerate(DS_ORDER):
        k = DATASETS[ds]["k"]
        V0 = zoo_unft(ds)
        fn = ds_batch(B, di, k)
        V1, t = train_loop(V0, k, steps_of(1000), 3e-4, lambda g: fn(g, V0.shape[0]), seed=7000 + di)
        a0, a1 = ds_test_acc(B, V0, di, k), ds_test_acc(B, V1, di, k)
        torch.save(dict(finals=V1.cpu(), test_before=a0, test_after=a1, steps=steps_of(1000), lr=3e-4),
                   WORK / f"zoo_ft_{ds}.pt")
        say(f"[{ds}] zoo {a0.mean():.4f} -> ft1000 {a1.mean():.4f}  ({t:.1f}s for 10)")
        log_exp(dict(name=f"zoo_ft_{ds}", dataset=ds, test_before=a0.mean().item(), test_after=a1.mean().item(),
                     test_before_all=a0.tolist(), test_after_all=a1.tolist(), ft_time=t))

    # one network for every class
    n_tr = len(B.G["tr"])
    steps = steps_of(20 * (n_tr // 128))

    def all_batch(g, n=5):
        idx = torch.randint(0, n_tr, (n, 128), device=DEVICE, generator=g)
        return B.xg(idx, "tr"), B.G["tr"][idx]
    say(f"[allclass] 5 x 784-128-64-{C}, {steps} steps")
    A0, t0 = train_loop(init_vectors(5, C, 9100), C, steps, 1e-3, all_batch, seed=9100)
    A1, t1 = train_loop(A0, C, steps_of(1000), 3e-4, all_batch, seed=9200)
    with torch.no_grad():
        te = torch.arange(len(B.G["te"]), device=DEVICE)
        a0, a1 = (acc_of(A, B.xg(te, "te"), B.G["te"], C) for A in (A0, A1))
    torch.save(dict(finals=A0.cpu(), test=a0, steps=steps, time=t0), WORK / "allclass.pt")
    torch.save(dict(finals=A1.cpu(), test=a1, steps=steps_of(1000), time=t1), WORK / "allclass_ft.pt")
    say(f"[allclass] 103-way test acc {a0.mean():.4f} -> ft1000 {a1.mean():.4f}  ({t0:.0f}s + {t1:.0f}s)")
    log_exp(dict(name="allclass", test_103way=a0.mean().item(), test_103way_ft=a1.mean().item(), steps=steps,
                 train_time=t0, ft_time=t1))


if __name__ == "__main__":
    main()
