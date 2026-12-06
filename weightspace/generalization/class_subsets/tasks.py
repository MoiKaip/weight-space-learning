"""Step 0: the held-out classes and the fixed benchmark of evaluation tasks -> results/generalization/class_subsets/tasks.json.

Held-out classes (12 of 103, stratified: 1 per 10-class dataset, 3 letters, 6 EMNIST-balanced)
never appear in a training task of the 'canonical' generators; their class tokens exist
(the zoo networks know them) but the generator has never had to build a classifier for them.

Benchmark cells (4 tasks each within a dataset, 8 each across datasets, seed 4):
  within  one dataset,  sizes 2/5 (10-class sets), 2/5/10/20 (letters, balanced)
  cross   mixed datasets, sizes 2/5/10/20/40
  big     the largest conflict-free union: all of Fashion + KMNIST + EMNIST-balanced (67 classes,
          beyond the training curriculum's maximum of 50)
  x split seen (training classes only, but a combination never sampled on purpose) /
          heldout (contains held-out classes: 1 for size 2, else about a quarter)
  full    every class of one dataset (5 tasks; compare directly with that dataset's zoo)
"""
from __future__ import annotations

import json

import numpy as np

from weightspace.generalization.class_subsets.common import CLASSES, DS_ORDER, TASKS, DATASETS, compatible, sample_task, say

N_HOLD = dict(mnist=1, fmnist=1, kmnist=1, emnist_letters=3, emnist_balanced=6)
REPS = 4


def main():
    rng = np.random.default_rng(4)
    hold = []
    for ds in DS_ORDER:
        gl = [c["gid"] for c in CLASSES if c["ds"] == ds]
        hold += sorted(rng.choice(gl, N_HOLD[ds], replace=False).tolist())
    seen = [c["gid"] for c in CLASSES if c["gid"] not in hold]
    tasks = []

    def add(kind, split, gids, ds=None):
        assert compatible(gids) and len(set(gids)) == len(gids)
        tasks.append(dict(tid=f"t{len(tasks):03d}", kind=kind, split=split, size=len(gids), ds=ds, gids=[int(g) for g in gids]))

    for ds in DS_ORDER:
        gl = [c["gid"] for c in CLASSES if c["ds"] == ds]
        sizes = (2, 5) if DATASETS[ds]["k"] == 10 else (2, 5, 10, 20)
        hs = [g for g in gl if g in hold]
        ss = [g for g in gl if g not in hold]
        for k in sizes:
            for _ in range(REPS):
                add("within", "seen", sorted(rng.choice(ss, k, replace=False).tolist()), ds)
                nh = 1 if k == 2 else min(len(hs), max(1, k // 4))
                must = rng.choice(hs, nh, replace=False).tolist()
                add("within", "heldout", sorted(must + rng.choice(ss, k - nh, replace=False).tolist()), ds)
        add("full", "heldout", gl, ds)
    add("big", "heldout", [c["gid"] for c in CLASSES if c["ds"] in ("fmnist", "kmnist", "emnist_balanced")])
    for k in (2, 5, 10, 20, 40):
        for _ in range(2 * REPS):
            add("cross", "seen", sample_task(rng, k, seen, within_p=0.0))
            nh = 1 if k == 2 else max(1, k // 4)
            for _ in range(100):      # a compatible set of held-out classes to start from
                must = rng.choice(hold, min(nh, len(hold)), replace=False).tolist()
                if compatible(must):
                    break
            add("cross", "heldout", sample_task(rng, k, seen, within_p=0.0, must=must))
    out = dict(holdout=hold, holdout_names=[f"{CLASSES[g]['ds']}:{CLASSES[g]['name']}" for g in hold],
               classes=CLASSES, tasks=tasks)
    TASKS.write_text(json.dumps(out, indent=1))
    say(f"held out: {out['holdout_names']}")
    say(f"{len(tasks)} benchmark tasks -> {TASKS}")


if __name__ == "__main__":
    main()
