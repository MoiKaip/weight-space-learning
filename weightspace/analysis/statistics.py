"""S1 - statistics for the paper: how sure are the headline numbers?

For every dataset of G2 (and every G4 architecture, when present) and every method that matters for
the headline claim (hypernetwork seeds 0/1/2, distillation control, batched scratch, G4 generators):
  * mean test accuracy of the method's networks with a 95% bootstrap interval over test images (2,000 resamples)
  * the paired difference to the originals' mean (same resampled images for both), its 95% interval, and the
    one-sided bootstrap p-value of "method <= originals"
  * McNemar exact tests between each of the first 10 generated networks and each of the 10 originals
    (100 pairs): share of pairs where the generated network is significantly better / worse (p < 0.05)
  * across hypernetwork seeds: mean, sd, min (is every seed above the bar?)
Output: results/statistics/stats.json + stats.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest

from weightspace import paths
from weightspace.core.convnets import ARCH, DEVICE, WORK, Spec, acc_of, load as load6, say

RES = paths.STATS_RESULTS
RES.mkdir(parents=True, exist_ok=True)

GEN2 = paths.DATASETS_WORK / "gen"     # generated weights of the five-dataset study (G2)
METHODS2 = ["hyper_12k", "hyper_12k_s1", "hyper_12k_s2", "hyper_d6", "scratch_kd_full", "scratch_full"]
DSS = ["mnist", "fmnist", "kmnist", "emnist_letters", "emnist_balanced"]
B = 2000


def boot(C_m, C_z, rng):
    """C_*: [nets, images] bool correctness. Bootstrap over images."""
    n = C_m.shape[1]
    pm, pz = C_m.float().mean(0).numpy(), C_z.float().mean(0).numpy()        # per-image accuracy of each set
    idx = rng.integers(0, n, (B, n))
    am, az = pm[idx].mean(1), pz[idx].mean(1)
    diff = am - az
    return dict(mean=float(pm.mean()), ci=[float(np.quantile(am, .025)), float(np.quantile(am, .975))],
                diff=float(pm.mean() - pz.mean()), diff_ci=[float(np.quantile(diff, .025)), float(np.quantile(diff, .975))],
                p_le_originals=float((diff <= 0).mean()))


def mcnemar(C_m, C_z):
    better = worse = 0
    for i in range(min(10, len(C_m))):
        for j in range(min(10, len(C_z))):
            b = int((C_m[i] & ~C_z[j]).sum()); c = int((~C_m[i] & C_z[j]).sum())
            if b + c == 0:
                continue
            p = binomtest(b, b + c, 0.5).pvalue
            if p < 0.05:
                better += b > c; worse += c > b
    tot = min(10, len(C_m)) * min(10, len(C_z))
    return dict(sig_better=better / tot, sig_worse=worse / tot)


def correct_mt(ds, V):
    from weightspace.core.datasets import forward, load
    d = load(ds)
    out = []
    with torch.no_grad():
        for i in range(0, len(V), 16):
            out.append((forward(V[i:i + 16].to(DEVICE).float(), d["xte"], d["k"]).argmax(-1) == d["yte"][None]).cpu())
    return torch.cat(out)


def main():
    rng = np.random.default_rng(0)
    res = dict(G2={}, G4={})
    lines = ["# Statistics for the headline numbers", "",
             "95% intervals: bootstrap over test images (2,000 resamples). Δ = method − originals (paired). "
             "p = bootstrap P(Δ ≤ 0). McNemar: share of the 100 (generated, original) network pairs where the generated "
             "network is significantly better / worse (exact test, p < 0.05).", ""]
    for ds in DSS:
        if not (GEN2 / ds / "zoo.pt").exists():
            continue
        Cz = correct_mt(ds, torch.load(GEN2 / ds / "zoo.pt", weights_only=False)["V"])
        row = dict(originals=dict(mean=float(Cz.float().mean()), n=len(Cz)))
        lines += [f"## G2 · {ds} (originals {row['originals']['mean']:.4f}, n = {len(Cz)})", "",
                  "| Method | n | Mean [95% CI] | Δ vs originals [95% CI] | p(Δ ≤ 0) | McNemar better / worse |", "|---|---|---|---|---|---|"]
        for m in METHODS2:
            f = GEN2 / ds / f"{m}.pt"
            if not f.exists():
                continue
            Cm = correct_mt(ds, torch.load(f, weights_only=False)["V"])
            b = boot(Cm, Cz, rng); b.update(mcnemar(Cm, Cz)); b["n"] = len(Cm)
            row[m] = b
            lines.append(f"| {m} | {len(Cm)} | {b['mean']:.4f} [{b['ci'][0]:.4f}, {b['ci'][1]:.4f}] | {100 * b['diff']:+.2f} "
                         f"[{100 * b['diff_ci'][0]:+.2f}, {100 * b['diff_ci'][1]:+.2f}] pts | {b['p_le_originals']:.3f} | "
                         f"{100 * b['sig_better']:.0f}% / {100 * b['sig_worse']:.0f}% |")
        seeds = [row[m]["mean"] for m in ("hyper_12k", "hyper_12k_s1", "hyper_12k_s2") if m in row]
        if seeds:
            row["seeds"] = dict(n=len(seeds), mean=float(np.mean(seeds)), sd=float(np.std(seeds, ddof=1)) if len(seeds) > 1 else None,
                                min=float(min(seeds)), all_above=bool(min(seeds) > row["originals"]["mean"]))
            lines += ["", f"Hypernetwork across {len(seeds)} generator seed(s): mean {row['seeds']['mean']:.4f}"
                      + (f" ± {row['seeds']['sd']:.4f}" if row['seeds']['sd'] is not None else "")
                      + f", min {row['seeds']['min']:.4f} → every seed above the originals: **{'yes' if row['seeds']['all_above'] else 'no'}**"]
        lines.append("")
        res["G2"][ds] = row
        say(f"{ds}: done")
    # G4
    for arch in ARCH:
        zf = WORK / f"zoo_{arch}.pt"
        if not zf.exists():
            continue
        spec = Spec(arch); d = load6(spec.ds)
        _, Pz = acc_of(spec, torch.load(zf, weights_only=False)["finals"], d["xte"], d["yte"], return_preds=True)
        Cz = Pz == d["yte"].cpu()[None]
        row = dict(originals=dict(mean=float(Cz.float().mean()), n=len(Cz)))
        lines += [f"## G4 · {arch} ({spec.ds}; originals {row['originals']['mean']:.4f})", "",
                  "| Method | n | Mean [95% CI] | Δ vs originals [95% CI] | p(Δ ≤ 0) | McNemar better / worse |", "|---|---|---|---|---|---|"]
        for f in sorted(WORK.glob(f"gen_{arch}_*.pt")):
            m = f.stem[len(f"gen_{arch}_"):]
            if m == "zoo":
                continue
            _, Pm = acc_of(spec, torch.load(f, weights_only=False)["V"], d["xte"], d["yte"], return_preds=True)
            Cm = Pm == d["yte"].cpu()[None]
            b = boot(Cm, Cz, rng); b.update(mcnemar(Cm, Cz)); b["n"] = len(Cm)
            row[m] = b
            lines.append(f"| {m} | {len(Cm)} | {b['mean']:.4f} [{b['ci'][0]:.4f}, {b['ci'][1]:.4f}] | {100 * b['diff']:+.2f} "
                         f"[{100 * b['diff_ci'][0]:+.2f}, {100 * b['diff_ci'][1]:+.2f}] pts | {b['p_le_originals']:.3f} | "
                         f"{100 * b['sig_better']:.0f}% / {100 * b['sig_worse']:.0f}% |")
        lines.append("")
        res["G4"][arch] = row
        say(f"{arch}: done")
    (RES / "stats.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (RES / "stats.md").write_text("\n".join(lines), encoding="utf-8")
    say("saved results/statistics/stats.json and stats.md")


if __name__ == "__main__":
    main()
