"""Step 3: every non-generator answer to "give me a classifier for these classes", scored on
the same benchmark tasks (balanced accuracy on the official test images of the task's classes).

  allclass[_ft]          the 103-way model, argmax over ALL 103 outputs (the user's
                         "model that outputs all classes at once"; a wrong guess outside
                         the task counts as wrong)
  allclass[_ft]_masked   same model, argmax only over the task's classes (the strong control:
                         subset selection for free, no generator needed)
  zoo_concat[_ft]        the G2 specialists, no training: every image goes through the
                         zoo network of each dataset in the task (with that dataset's
                         standardization); class scores = log-probabilities of the task's
                         classes, concatenated; argmax. Mean over the 10 zoo members.
                         For a single-dataset task this is the specialist masked to the
                         task; for a 'full' task it is exactly the zoo (or fine-tuned zoo).
  scratch_1k / _5k       a fresh 784-128-64-|S| network trained on exactly the task's classes
                         (class-balanced batches of 128, Adam 1e-3, cosine), 2 per task.
"""
from __future__ import annotations

import torch

from weightspace.generalization.class_subsets.common import (C, CLASSES, DATASETS, DEVICE, DS_ORDER, N_ZOO, SMOKE, WORK, _scores, acts, bank, eval_generated,
                      init_vectors, load_tasks, log_tasks, say, steps_of, train_loop, zoo_ft, zoo_unft)


@torch.no_grad()
def allclass_scores(B, tasks, name):
    A = torch.load(WORK / f"{name}.pt", weights_only=False)["finals"].to(DEVICE)
    raw, masked = {}, {}
    for t in tasks:
        g = torch.tensor(t["gids"], device=DEVICE)
        idx, lab = B.rows("te", t["gids"])
        lg = torch.cat([acts(A, B.xg(idx[i:i + 8192], "te"), C)[2] for i in range(0, len(idx), 8192)], 1)
        k = len(g)
        hit_raw = lg.argmax(-1)                                              # global class id
        pr = torch.where(hit_raw[..., None] == g, torch.arange(k, device=DEVICE), -1).max(-1).values
        mi, ma = _scores(pr, lab, k)
        raw[t["tid"]] = dict(micro=mi.mean().item(), macro=ma.mean().item(), macro_min=ma.min().item(), macro_max=ma.max().item())
        mi, ma = _scores(lg[..., g].argmax(-1), lab, k)
        masked[t["tid"]] = dict(micro=mi.mean().item(), macro=ma.mean().item(), macro_min=ma.min().item(), macro_max=ma.max().item())
    return raw, masked


@torch.no_grad()
def zoo_concat(B, tasks, src):
    Z = {di: (zoo_unft if src == "unft" else zoo_ft)(ds).to(DEVICE) for di, ds in enumerate(DS_ORDER)}
    out = {}
    for t in tasks:
        idx, lab = B.rows("te", t["gids"])
        k = len(t["gids"])
        S = torch.empty(N_ZOO, len(idx), k, device=DEVICE)
        for di in sorted({CLASSES[g]["di"] for g in t["gids"]}):
            kd = DATASETS[DS_ORDER[di]]["k"]
            cols = [j for j, g in enumerate(t["gids"]) if CLASSES[g]["di"] == di]
            loc = torch.tensor([CLASSES[t["gids"][j]]["local"] for j in cols], device=DEVICE)
            lp = torch.cat([acts(Z[di], B.xd(idx[i:i + 8192], "te", di), kd)[2].log_softmax(-1)
                            for i in range(0, len(idx), 8192)], 1)
            S[..., cols] = lp[..., loc]
        mi, ma = _scores(S.argmax(-1), lab, k)
        out[t["tid"]] = dict(micro=mi.mean().item(), macro=ma.mean().item(), macro_min=ma.min().item(), macro_max=ma.max().item())
    return out


def scratch(B, tasks, steps, per_task=2):
    out = {}
    by_size = {}
    for t in tasks:
        by_size.setdefault(t["size"], []).append(t)
    for k, ts in sorted(by_size.items()):
        for c0 in range(0, len(ts), 32):
            grp = ts[c0:c0 + 32]
            gids = torch.tensor([t["gids"] for t in grp for _ in range(per_task)], device=DEVICE)

            def fn(g):
                lab = torch.randint(0, k, (len(gids), 128), device=DEVICE, generator=g)
                return B.xg(B.sample("tr", gids, lab, g), "tr"), lab
            V, tt = train_loop(init_vectors(len(gids), k, 300 + k + c0), k, steps, 1e-3, fn, seed=300 + k + c0)
            for i, t in enumerate(grp):
                r = eval_generated(V[i * per_task:(i + 1) * per_task], t["gids"])
                r["train_time_per_model"] = tt / len(gids)
                out[t["tid"]] = r
        say(f"  scratch {steps} steps, size {k}: {len(ts)} tasks done")
    return out


def main():
    B = bank()
    tasks = load_tasks()["tasks"]
    if SMOKE:
        tasks = tasks[::10]
    for name in ("allclass", "allclass_ft"):
        raw, masked = allclass_scores(B, tasks, name)
        log_tasks(name, "baseline", raw, note="103-way model, argmax over all 103 classes")
        log_tasks(f"{name}_masked", "baseline", masked, note="103-way model, argmax over the task's classes only")
    for src in ("unft", "ft"):
        log_tasks("zoo_concat" + ("_ft" if src == "ft" else ""), "baseline", zoo_concat(B, tasks, src),
                  note=f"G2 specialists ({src}), task-class log-probs concatenated, mean of 10 members")
    for steps, nm in ((steps_of(1000), "scratch_1k"), (steps_of(5000), "scratch_5k")):
        log_tasks(nm, "baseline", scratch(B, tasks, steps), config=dict(steps=steps, lr=1e-3, bs=128),
                  note=f"fresh |S|-way network trained on the task's classes, {steps} steps, 2 per task")


if __name__ == "__main__":
    main()
