"""Compare unconditional vs accuracy-conditioned (CFG) generation.

Pulls the four generated sets (contrastive/recononly x uncond/cond), computes
accuracy stats and IoU-of-wrong novelty vs the zoo, and writes a comparison
figure + table.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import RESULTS_DIR, ZOO_ALIGNED
from evaluate import iou_wrong, zoo_wrong_masks
from generate import _test_set
from config import DEVICE

SETS = [
    ("contrastive", "contrastive (uncond)"),
    ("contrastive_cond", "contrastive (cond, CFG)"),
    ("recononly", "recon-only (uncond)"),
    ("recononly_cond", "recon-only (cond, CFG)"),
]


def main():
    device = DEVICE
    X, y = _test_set(device)
    blob = torch.load(ZOO_ALIGNED, weights_only=False)
    zoo_acc = np.asarray(blob["test_acc"], dtype=float)
    _, zoo_wrong = zoo_wrong_masks(blob["weights"].float(), X, y, device)

    rows = {}
    plt.figure(figsize=(9, 5))
    plt.hist(zoo_acc, bins=20, alpha=0.4, color="gray", label="zoo")
    for tag, label in SETS:
        p = RESULTS_DIR / f"generated_{tag}.pt"
        if not p.exists():
            print("missing", p); continue
        g = torch.load(p, weights_only=False)
        acc = np.asarray(g["acc"]); wrong = g["wrong"]
        max_sim = np.array([max(iou_wrong(wrong[i], zoo_wrong[j])
                                for j in range(zoo_wrong.shape[0]))
                            for i in range(wrong.shape[0])])
        rows[tag] = dict(label=label, mean=float(acc.mean()),
                         median=float(np.median(acc)), max=float(acc.max()),
                         gt75=int((acc > 0.75).sum()), gt80=int((acc > 0.80).sum()),
                         novelty=float(max_sim.mean()),
                         guidance=float(g.get("guidance", float("nan"))))
        plt.hist(acc, bins=20, alpha=0.5, label=label)
    plt.axvline(0.098, color="red", ls="--", label="random init")
    plt.xlabel("test accuracy"); plt.ylabel("count")
    plt.title("Unconditional vs accuracy-conditioned generation")
    plt.legend(); plt.tight_layout()
    plt.savefig(RESULTS_DIR / "conditional_comparison.png", dpi=130)
    print(f"saved -> {RESULTS_DIR / 'conditional_comparison.png'}")

    print(f"\nzoo: mean={zoo_acc.mean():.4f} max={zoo_acc.max():.4f}")
    print(f"{'variant':28s} {'mean':>6} {'med':>6} {'max':>6} {'>.75':>5} "
          f"{'>.80':>5} {'novelty':>8} {'w':>4}")
    for tag, r in rows.items():
        print(f"{r['label']:28s} {r['mean']:.4f} {r['median']:.4f} {r['max']:.4f} "
              f"{r['gt75']:5d} {r['gt80']:5d} {r['novelty']:8.4f} "
              f"{r['guidance']:4.1f}")
    (RESULTS_DIR / "conditional_summary.json").write_text(
        json.dumps({"zoo_mean": float(zoo_acc.mean()),
                    "zoo_max": float(zoo_acc.max()), "variants": rows}, indent=2))
    print(f"saved -> {RESULTS_DIR / 'conditional_summary.json'}")


if __name__ == "__main__":
    main()
