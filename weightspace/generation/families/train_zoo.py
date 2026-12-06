"""Step 1: train the zoo of "original" classifiers.

10 identical MLPs (784-128-64-10), different seeds, Adam + cosine LR, 20 epochs.
For every run we record:
  * a learning curve (val/test accuracy vs. *pure training* wall-clock seconds;
    evaluation time is excluded) -> used for time-to-accuracy comparisons,
  * the final weights (the "originals"),
  * trajectory snapshots every 10 steps over the last 5 epochs (p-diff style
    training data for the generators; taken during the run, so they add no
    extra training cost).
"""
from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from weightspace.core.mlp import (CKPT_DIR, CLASS_NAMES, DEVICE, MLP, RESULTS_DIR, Timer,
                    eval_vectors, load_data, model_to_vec, predict_names,
                    save_json, seed_all)


def train_one(seed, d, epochs=20, bs=128, lr=1e-3, snap_last=5, snap_every=10,
              eval_every=50):
    seed_all(seed)
    m = MLP().to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    n = d["xtr"].shape[0]
    steps_per_epoch = n // bs
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    curve, snaps = [], []
    train_time, step = 0.0, 0

    def log():
        v = model_to_vec(m)[None]
        curve.append(dict(step=step, time=train_time,
                          val=eval_vectors(v, d["xva"], d["yva"]).item(),
                          test=eval_vectors(v, d["xte"], d["yte"]).item()))

    log()
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        for i in range(steps_per_epoch):
            with Timer() as t:
                idx = perm[i * bs:(i + 1) * bs]
                loss = F.cross_entropy(m(d["xtr"][idx]), d["ytr"][idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step(); sched.step()
            train_time += t.elapsed
            step += 1
            if ep >= epochs - snap_last and step % snap_every == 0:
                snaps.append(model_to_vec(m).cpu())
            if step % eval_every == 0:
                log()
    log()
    return m, curve, torch.stack(snaps), train_time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_models", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()

    d = load_data()
    finals, curves, snaps, times, seeds = [], [], [], [], []
    for s in range(args.n_models):
        m, curve, sn, tt = train_one(s, d, epochs=args.epochs)
        finals.append(model_to_vec(m).cpu()); curves.append(curve)
        snaps.append(sn); times.append(tt); seeds.append(s)
        print(f"model {s}: train {tt:6.1f}s  val {curve[-1]['val']:.4f}  "
              f"test {curve[-1]['test']:.4f}  snapshots {len(sn)}")

    F_ = torch.stack(finals)
    acc_te = eval_vectors(F_.to(DEVICE), d["xte"], d["yte"])
    acc_va = eval_vectors(F_.to(DEVICE), d["xva"], d["yva"])
    torch.save(dict(finals=F_, snapshots=torch.stack(snaps), curves=curves,
                    train_times=times, seeds=seeds, test_acc=acc_te, val_acc=acc_va),
               CKPT_DIR / "zoo.pt")

    # random-init reference
    rnd = torch.stack([model_to_vec(MLP()) for _ in range(20)])
    rnd_acc = eval_vectors(rnd.to(DEVICE), d["xte"], d["yte"])

    summary = dict(n_models=len(seeds), test_acc=acc_te.tolist(),
                   test_mean=acc_te.mean().item(), test_std=acc_te.std().item(),
                   test_min=acc_te.min().item(), test_max=acc_te.max().item(),
                   train_time_mean=sum(times) / len(times), train_time_total=sum(times),
                   random_init_test_mean=rnd_acc.mean().item())
    save_json(summary, RESULTS_DIR / "zoo_summary.json")
    print(summary)

    # what a classifier "says"
    m = MLP().to(DEVICE); m.load_state_dict({k: v for k, v in zip(
        m.state_dict().keys(), [p.to(DEVICE) for p in _split(F_[0])])})
    print("model 0 on first 8 test images:", predict_names(m, d["xte"][:8]))
    print("ground truth:                  ", [CLASS_NAMES[i] for i in d["yte"][:8].tolist()])


def _split(v):
    from weightspace.core.mlp import unpack
    p = unpack(v)
    return [p["W1"], p["b1"], p["W2"], p["b2"], p["W3"], p["b3"]]


if __name__ == "__main__":
    main()
