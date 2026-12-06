"""G4 step 1 (per architecture): the originals (the bar), aligned snapshots, and the fair baselines.

  originals     10 networks, Adam 1e-3, cosine, batch 128, STEPS steps; 10 snapshots from the last 1,000 steps
                (as in G3); the mean test accuracy of the 10 = the bar
  timing        one network trained alone (the "12.7 s" of G1) and 10 trained together (the fair baseline)
  scratch_full  50 networks trained together, full budget            (batched-training baseline, G1 E.9)
  scratch_1k    50 networks, 1,000 steps                              (short-budget baseline)
  kd_full       50 networks, full budget, loss 0.3 CE + 0.7 distillation from the 10 originals
                (the distillation control: same teacher and loss as the hypernetwork, ordinary training)
  alignment     every original (+ its snapshots) weight-matched to original 0
Output: WORK/zoo_<arch>.pt; results/generation/conv_scaling/experiments.jsonl rows.
"""
from __future__ import annotations

import argparse

import torch

from weightspace.core.convnets import DEVICE, SMOKE, WORK, Spec, Timer, acc_of, align_to, apply_perms, load, report, say, train_batched, weight_matching

STEPS = {"cnn_f": 7800, "cnn_c": 6000, "mlp_c": 8000}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    a = ap.parse_args()
    spec = Spec(a.arch)
    d = load(spec.ds)
    steps = 200 if SMOKE else STEPS[a.arch]
    n100 = 10 if SMOKE else 50                  # 50 networks per baseline (CIFAR CNNs are ~3x costlier per step than the MLP)
    snap_at = [steps - 900 + 100 * i for i in range(10)] if not SMOKE else [steps - 90 + 10 * i for i in range(10)]
    say(f"{a.arch}: {spec.D:,} parameters, {spec.n_tokens} tokens, {steps} steps")

    g = torch.Generator(device=DEVICE).manual_seed(100)
    with Timer() as t10:
        F10, S = train_batched(spec, spec.init(10, g), d, steps, seed=100, snap_at=snap_at)
    S = torch.stack(S, 1)                                            # [10, 10, D]
    te = acc_of(spec, F10, d["xte"], d["yte"]); va = acc_of(spec, F10, d["xva"], d["yva"])
    bar = te.mean().item()
    say(f"originals: test {te.tolist()} -> bar {bar:.4f}")
    g = torch.Generator(device=DEVICE).manual_seed(200)
    with Timer() as t1:
        train_batched(spec, spec.init(1, g), d, steps, seed=200)
    say(f"one network alone: {t1.elapsed:.1f} s; 10 together: {t10.elapsed:.1f} s")

    say("aligning originals and snapshots to original 0")
    ref = F10[0].cpu()
    Fa, Sa = [ref], [S[0]]
    for i in range(1, 10):
        P = weight_matching(spec, ref, F10[i].cpu())
        Fa.append(apply_perms(spec, F10[i].cpu().double(), P).float())
        Sa.append(torch.stack([apply_perms(spec, s.double(), P).float() for s in S[i]]))
    Fa, Sa = torch.stack(Fa), torch.stack(Sa)
    mid_raw = acc_of(spec, ((F10[0] + F10[1]) / 2)[None], d["xte"], d["yte"]).item()
    mid_al = acc_of(spec, ((Fa[0] + Fa[1]) / 2)[None], d["xte"], d["yte"]).item()
    pd_raw = torch.pdist(F10.cpu()).mean().item(); pd_al = torch.pdist(Fa).mean().item()
    say(f"midpoint of originals 0,1: raw {mid_raw:.4f}, aligned {mid_al:.4f}; mean distance raw {pd_raw:.1f} aligned {pd_al:.1f}")
    ens = None
    with torch.no_grad():
        P = torch.cat([spec.forward(F10[i:i + 2], d["xte"]).softmax(-1) for i in range(0, 10, 2)])
        ens = (P.mean(0).argmax(-1) == d["yte"]).float().mean().item()
    torch.save(dict(finals=F10.cpu(), snapshots=S, finals_aligned=Fa, snapshots_aligned=Sa, test_acc=te, val_acc=va,
                    steps=steps, snap_at=snap_at, train_time_alone=t1.elapsed, train_time_10=t10.elapsed,
                    mid_raw=mid_raw, mid_aligned=mid_al, pdist_raw=pd_raw, pdist_aligned=pd_al, ensemble10=ens),
               WORK / f"zoo_{a.arch}.pt")
    report(spec, "zoo", F10, dict(gen_train_time=0.0, sample_time_per_model=t1.elapsed, sample_time_single=t1.elapsed),
           "zoo", bar, note="10 trained originals; time = training one network alone",
           extra=dict(mid_raw=mid_raw, mid_aligned=mid_al, pdist_raw=pd_raw, pdist_aligned=pd_al, ensemble10=ens, steps=steps))

    # baselines, trained in chunks so memory stays bounded
    chunk = 25 if a.arch == "cnn_c" else 50
    teacher = F10.to(DEVICE)
    for name, st, kd, seed, note in [("scratch_full", steps, 0.0, 400, f"{n100} networks trained together, full budget (fair batched baseline)"),
                                     ("scratch_1k", 1000 if not SMOKE else 50, 0.0, 500, f"{n100} networks trained together, 1,000 steps"),
                                     ("kd_full", steps, 0.7, 600, "distillation control: 0.3 CE + 0.7 KL to the 10 originals, full budget")]:
        Vs = []
        with Timer() as tb:
            for c in range(0, n100, chunk):
                g = torch.Generator(device=DEVICE).manual_seed(seed + c)
                V, _ = train_batched(spec, spec.init(min(chunk, n100 - c), g), d, st, seed=seed + c, teacher=teacher, kd=kd)
                Vs.append(V.cpu())
        V = torch.cat(Vs)
        report(spec, name, V, dict(gen_train_time=0.0, sample_time_per_model=tb.elapsed / len(V), sample_time_single=t1.elapsed * st / steps),
               "baseline", bar, note=note)


if __name__ == "__main__":
    main()
