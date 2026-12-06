"""Fair test, step 2: every non-generator answer that obeys the same rules as the fair generators
(full training data of the 78 base classes, only the 32 support images of a novel class), on all
198 benchmark tasks. Every score carries novel = the task contains a novel class.

  fair_body_masked   the 78-class body networks (5) with their trained output rows, argmax over the
                     task's classes - the leak-free allclass_masked. Base-only tasks only (a novel class
                     has no row).
  fair_body_proto    prototype classifier on the body (Snell et al., NeurIPS 2017; the standard few-
                     shot baseline): every class = the mean layer-2 activation of its images (base: up
                     to 1,000 training images, novel: its 32 support images); logit = -|h2 - mean|^2,
                     written as an output layer (w = 2 mean, b = -|mean|^2). No training.
                     (Imprinting trained rows + support means was tried first: the mean of non-negative
                     ReLU activations is so aligned with every input that the novel rows won every
                     image, base-class recall 0 - not a fair baseline.)
  fair_body_probe    body frozen, a new output layer for the task trained 500 steps (Adam 1e-2,
                     class-balanced batches of 128 from split 'fs')
  fair_body_ft100    the prototype network fine-tuned 100 steps, all layers (Adam 3e-4) - same budget
                     as the generators' _ft100
  fair_scratch_1k/5k a fresh 784-128-64-|S| network trained on split 'fs' (2 per task)
"""
from __future__ import annotations

import torch

from weightspace.generalization.class_subsets.common import (C, DEVICE, SMOKE, WORK, acts, eval_generated, fair_bank, fair_split, init_vectors, load_tasks,
                      log_tasks, pack, say, steps_of, train_loop, unpack)


_MEANS = {}


@torch.no_grad()
def class_means(B, A, K):
    """[5, 103, 64] mean layer-2 activation of every class under each body network (novel: support images only)"""
    if "m" not in _MEANS:
        f = fair_split()
        g = torch.Generator(device=DEVICE).manual_seed(4500)
        out = []
        for c in range(C):
            if c in f["novel"]:
                idx = torch.tensor(f["support"][c], device=DEVICE)
            else:
                a, n = int(B.start["tr"][c]), int(B.count["tr"][c])
                idx = B.pool["tr"][a + torch.randperm(n, device=DEVICE, generator=g)[:1000]]
            out.append(acts(A, B.xg(idx, "tr"), K)[1].mean(1))
        _MEANS["m"] = torch.stack(out, 1)
    return _MEANS["m"]


def proto(B, A, K, gids):
    """A [5, D_K] body networks -> [5, D_k] prototype classifiers for task gids"""
    p = unpack(A, K)
    m = class_means(B, A, K)[:, gids]                                         # [5, k, 64]
    return pack(dict(W1=p["W1"], b1=p["b1"], W2=p["W2"], b2=p["b2"], W3=2 * m, b3=-(m ** 2).sum(-1)))


def masked(A, K, base, gids):
    p = unpack(A, K)
    loc = [base.index(g) for g in gids]
    return pack(dict(W1=p["W1"], b1=p["b1"], W2=p["W2"], b2=p["b2"], W3=p["W3"][:, loc], b3=p["b3"][:, loc]))


def by_size(tasks, chunk):
    out = {}
    for t in tasks:
        out.setdefault(t["size"], []).append(t)
    for k, ts in sorted(out.items()):
        for c0 in range(0, len(ts), chunk):
            yield k, ts[c0:c0 + chunk]


def trained(B, tasks, init_fn, per_task, steps, lr, seed, head_only=False):
    novel = set(fair_split()["novel"])
    out = {}
    for k, grp in by_size(tasks, 32):
        gids = torch.tensor([t["gids"] for t in grp for _ in range(per_task)], device=DEVICE)

        def fn(g):
            lab = torch.randint(0, k, (len(gids), 128), device=DEVICE, generator=g)
            return B.xg(B.sample("fs", gids, lab, g), "tr"), lab
        V, tt = train_loop(torch.cat([init_fn(t) for t in grp]), k, steps, lr, fn, seed=seed + k, head_only=head_only)
        for i, t in enumerate(grp):
            r = eval_generated(V[i * per_task:(i + 1) * per_task], t["gids"])
            r["train_time_per_model"] = tt / len(gids)
            r["novel"] = bool(set(t["gids"]) & novel)
            out[t["tid"]] = r
    return out


def main():
    B = fair_bank()
    f = fair_split()
    novel = set(f["novel"])
    bf = torch.load(WORK / "body_fair.pt", weights_only=False)
    A, K, base = bf["finals"].to(DEVICE).float(), bf["k"], bf["gids"]
    tasks = load_tasks()["tasks"]
    if SMOKE:
        tasks = tasks[::10]
    rules = "78-class body; a novel class only through its 32 support images"

    with torch.no_grad():
        pr, mk = {}, {}
        for t in tasks:
            r = eval_generated(proto(B, A, K, t["gids"]), t["gids"])
            r["novel"] = bool(set(t["gids"]) & novel)
            pr[t["tid"]] = r
            if not r["novel"]:
                mk[t["tid"]] = dict(eval_generated(masked(A, K, base, t["gids"]), t["gids"]), novel=False)
    log_tasks("fair_body_masked", "fair_baseline", mk, note=f"{rules}: 78-way model masked to the task (base-only tasks)")
    log_tasks("fair_body_proto", "fair_baseline", pr, note=f"{rules}: prototype classifier (class means of layer 2), no training")

    def zero_head(t):
        V = proto(B, A, K, t["gids"]).clone()
        V[:, V.shape[1] - 65 * len(t["gids"]):] = 0
        return V
    log_tasks("fair_body_probe", "fair_baseline", trained(B, tasks, zero_head, 5, steps_of(500), 1e-2, 500, head_only=True),
              note=f"{rules}: frozen body, new output layer trained 500 steps")
    log_tasks("fair_body_ft100", "fair_baseline",
              trained(B, tasks, lambda t: proto(B, A, K, t["gids"]), 5, steps_of(100), 3e-4, 600),
              note=f"{rules}: prototype network, all layers fine-tuned 100 steps")
    for steps, nm in ((steps_of(1000), "fair_scratch_1k"), (steps_of(5000), "fair_scratch_5k")):
        log_tasks(nm, "fair_baseline",
                  trained(B, tasks, lambda t: init_vectors(2, len(t["gids"]), 300 + t["size"]).to(DEVICE), 2, steps, 1e-3, 700),
                  note=f"fresh network on the task, {steps} steps; novel classes only from their 32 support images")
    say("fair baselines done")


if __name__ == "__main__":
    main()
