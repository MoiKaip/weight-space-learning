"""Per-dataset step 1: the trained originals (the bar) and the fair training baselines.

  * 10 originals, G1 recipe (Adam 1e-3, cosine, batch 128, 20 epochs), trained
    together as one tensor; ~195 snapshots per run from the last 5 epochs (generator
    training data) and a learning curve.
  * one extra model trained alone -> one-at-a-time training time.
  * Git Re-Basin alignment of every original (and its snapshots) to original 0.
  * baselines, 100 models each: batched training from scratch at 1,000 / 3,000 / full
    steps (lr 1e-3), and random inits fine-tuned like generated samples (lr 3e-4,
    1,000 / 3,000 steps) - the control for the generate-then-fine-tune route.
"""
from __future__ import annotations

import argparse

import torch

from weightspace.core.datasets import steps_of, CK, DEVICE, acc_of, apply_perm, forward, init_vectors, load, report, train_batched, weight_matching


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    a = ap.parse_args()
    d = load(a.ds)
    k, full = d["k"], d["steps_full"]
    spe = full // 20
    say = lambda s: print(s, flush=True)

    say(f"[{a.ds}] training 10 originals: {full} steps, k={k}")
    snap_every = max(10, (5 * spe) // 195)
    F_, t10, S, curves = train_batched(init_vectors(10, k, 100), d, full, seed=100, chunk=10,
                                       snap_every=snap_every, snap_from=full - 5 * spe, curve_every=max(50, spe // 2))
    _, t1, _, _ = train_batched(init_vectors(1, k, 200), d, full, seed=200)
    say(f"  batched {t10:.1f}s for 10, alone {t1:.1f}s; snapshots {tuple(S.shape)}")

    te = acc_of(F_, d["xte"], d["yte"], k)
    al_f, al_s = [F_[0]], [S[0]]
    for i in range(1, 10):
        P1, P2 = weight_matching(F_[0], F_[i], k)
        al_f.append(apply_perm(F_[i][None], k, P1, P2)[0])
        al_s.append(apply_perm(S[i].float(), k, P1, P2).half())
    AF, AS = torch.stack(al_f), torch.stack(al_s)
    assert (acc_of(AF, d["xte"], d["yte"], k) - te).abs().max() < 1e-6
    with torch.no_grad():
        mid_raw = acc_of((F_[0] + F_[1:]) / 2, d["xte"], d["yte"], k).mean().item()
        mid_al = acc_of((AF[0] + AF[1:]) / 2, d["xte"], d["yte"], k).mean().item()
        ens = (forward(AF.to(DEVICE), d["xte"], k).softmax(-1).mean(0).argmax(-1) == d["yte"]).float().mean().item()
        rnd = acc_of(init_vectors(20, k, 300), d["xte"], d["yte"], k).mean().item()
    summary = dict(test_mean=te.mean().item(), test_std=te.std().item(), test_min=te.min().item(), test_max=te.max().item(),
                   val_mean=acc_of(F_, d["xva"], d["yva"], k).mean().item(), test_acc=te.tolist(),
                   train_time_alone=t1, train_time_batched10=t10 / 10, ensemble10_test=ens, random_init_test=rnd,
                   mid_raw=mid_raw, mid_aligned=mid_al, steps=full, snapshots_per_run=AS.shape[1], k=k)
    torch.save(dict(finals=AF, snapshots=AS, curves=curves[0], summary=summary), CK / f"zoo_{a.ds}.pt")
    say(f"  zoo: {summary['test_mean']:.4f} ± {summary['test_std']:.4f}; ensemble {ens:.4f}; midpoint raw {mid_raw:.3f} aligned {mid_al:.3f}")
    report(a.ds, "zoo", AF, dict(gen_train_time=0.0, sample_time_per_model=t1, sample_time_single=t1), "zoo",
           note="10 trained originals (aligned); time = training one model alone", extra=summary)

    for steps in (steps_of(1000), steps_of(3000), full):
        V, t, _, _ = train_batched(init_vectors(100, k, 400 + steps), d, steps, seed=400 + steps)
        report(a.ds, f"scratch_{steps if steps != full else 'full'}", V,
               dict(gen_train_time=0.0, sample_time_per_model=t / 100, sample_time_single=t / 100), "baseline",
               config=dict(steps=steps, lr=1e-3), note=f"100 models trained together from random init, {steps} steps, lr 1e-3")
    for steps in (steps_of(1000), steps_of(3000)):
        V, t, _, _ = train_batched(init_vectors(100, k, 500 + steps), d, steps, lr=3e-4, seed=500 + steps)
        report(a.ds, f"random_ft_{steps}", V, dict(gen_train_time=0.0, sample_time_per_model=t / 100, sample_time_single=t / 100),
               "baseline", config=dict(steps=steps, lr=3e-4),
               note=f"control: random init through the generated-sample fine-tune recipe ({steps} steps, lr 3e-4)")


if __name__ == "__main__":
    main()
