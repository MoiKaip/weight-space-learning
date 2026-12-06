"""Step 5: one table from task_results.jsonl -> results/generalization/class_subsets/summary.md + summary.json.

Metric everywhere: balanced accuracy (mean per-class recall) on the official test images of
the task's classes, averaged over the tasks of a cell. 'seen' / 'heldout' refers to the
canonical held-out classes; generators trained with --holdout none have seen every class
(their 'heldout' columns are then in-distribution).

Head-to-head columns (per task, generator mean vs baseline):
  >all     beats the 103-way model used as-is (the stated goal)
  >mask    beats the 103-way model masked to the task's classes
  >zooft   beats the fine-tuned specialists (concatenated)
  >s5k     beats a fresh network trained 5,000 steps on the task
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from weightspace.generalization.class_subsets.common import PRE, RES, TASK_LOG, load_tasks, say

COLS = [("within", "seen"), ("within", "heldout"), ("cross", "seen"), ("cross", "heldout"), ("full", "heldout"),
        ("big", "heldout")]
VS = [(">all", "allclass_ft"), (">mask", "allclass_ft_masked"), (">zooft", "zoo_concat_ft"), (">s5k", "scratch_5k")]


def main():
    tasks = {t["tid"]: t for t in load_tasks()["tasks"]}
    latest = {}
    for line in open(TASK_LOG):
        r = json.loads(line)
        latest[r["method"]] = r
    table, rows = {}, []
    for m, r in latest.items():
        cell = defaultdict(list)
        for tid, s in r["tasks"].items():
            t = tasks[tid]
            cell[(t["kind"], t["split"])].append(s["macro"])
            cell[("size", t["size"])].append(s["macro"])
        row = {f"{k}/{sp}": float(np.mean(cell[(k, sp)])) if cell[(k, sp)] else None for k, sp in COLS}
        row["all"] = float(np.mean([s["macro"] for s in r["tasks"].values()]))
        row["by_size"] = {str(k): float(np.mean(v)) for (kind, k), v in sorted(cell.items(), key=lambda kv: str(kv[0]))
                          if kind == "size"}
        if r["family"].startswith("generator"):
            for col, b in VS:
                if b in latest:
                    bt = latest[b]["tasks"]
                    common = [tid for tid in r["tasks"] if tid in bt]
                    row[col] = float(np.mean([r["tasks"][tid]["macro"] > bt[tid]["macro"] for tid in common])) if common else None
        table[m] = dict(family=r["family"], note=r["note"], time=r["time"], **row)
        rows.append(m)
    order = sorted(rows, key=lambda m: (table[m]["family"] != "baseline", -table[m]["all"]))
    hdr = ["method", "all"] + [f"{k}/{sp}" for k, sp in COLS] + [c for c, _ in VS]
    out = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    fmt = lambda v: "" if v is None else f"{v:.4f}"
    for m in order:
        t = table[m]
        out.append("| " + " | ".join([m] + [fmt(t.get(h)) for h in hdr[1:]]) + " |")
    sizes = sorted({int(k) for m in order for k in table[m]["by_size"]})
    out += ["", "Balanced accuracy by task size:", "",
            "| method | " + " | ".join(map(str, sizes)) + " |", "|" + "---|" * (len(sizes) + 1)]
    for m in order:
        out.append("| " + m + " | " + " | ".join(fmt(table[m]["by_size"].get(str(s))) for s in sizes) + " |")
    md = "\n".join(out)
    (RES / f"{PRE}summary.md").write_text(md + "\n", encoding="utf-8")
    (RES / f"{PRE}summary.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    say(md)


if __name__ == "__main__":
    main()
