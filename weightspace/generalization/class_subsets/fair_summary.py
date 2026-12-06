"""Fair test, step 4: results/generalization/class_subsets/fair_summary.md + fair_summary.json.

Methods: the fair baselines and every generator trained with --holdout fair (+ its _ft100).
Task groups (by the fair split, not the canonical seen/heldout labels):
  base    no novel and no meta-validation class (every method has full data for every class)
  novel   at least one of the 25 novel classes (only 32 support images each); also split by kind
  (tasks with a meta-validation class but no novel class are left out of both)
Columns: balanced accuracy per group; novel rec = recall on the novel classes of the novel tasks;
base rec = recall on the other classes of those tasks (does adding a new class hurt the rest?);
>proto / >ft / >s5k = share of novel tasks where the method beats fair_body_proto / fair_body_ft100 /
fair_scratch_5k; base>mask = share of base tasks where it beats the masked 78-way model;
ckpt = the generator step that was kept (best meta-validation accuracy).
"""
from __future__ import annotations

import json

import numpy as np

from weightspace.generalization.class_subsets.common import PRE, RES, TASK_LOG, fair_split, load_tasks, say

VS = [(">proto", "fair_body_proto"), (">ft", "fair_body_ft100"), (">s5k", "fair_scratch_5k")]
KINDS = ("within", "cross", "full", "big")


def main():
    f = fair_split()
    novel, mv = set(f["novel"]), set(f["metaval"])
    tasks = {t["tid"]: t for t in load_tasks()["tasks"]}
    group = {tid: "novel" if set(t["gids"]) & novel else ("metaval" if set(t["gids"]) & mv else "base")
             for tid, t in tasks.items()}
    latest = {}
    for line in open(TASK_LOG):
        r = json.loads(line)
        if r["family"] == "fair_baseline" or r["config"].get("holdout") == "fair":
            latest[r["method"]] = r
    table = {}
    for m, r in latest.items():
        T = r["tasks"]
        mean = lambda ids: float(np.mean([T[i]["macro"] for i in ids])) if ids else None
        nv = [i for i in T if group[i] == "novel"]
        row = dict(family=r["family"], note=r["note"], time=r["time"], ckpt=r["extra"].get("best_step"),
                   all=mean(list(T)), base=mean([i for i in T if group[i] == "base"]), novel=mean(nv),
                   n_novel_tasks=len(nv))
        for k in KINDS:
            row[f"novel/{k}"] = mean([i for i in nv if tasks[i]["kind"] == k])
        rn, rb = [], []
        for i in (nv if nv else []):
            for g, rec in zip(tasks[i]["gids"], T[i]["rec"]):
                (rn if g in novel else rb).append(rec)
        row["novel rec"] = float(np.mean(rn)) if rn else None
        row["base rec"] = float(np.mean(rb)) if rb else None
        for col, b in VS:
            if b in latest and b != m and nv:
                bt = latest[b]["tasks"]
                row[col] = float(np.mean([T[i]["macro"] > bt[i]["macro"] for i in nv if i in bt]))
        bs = [i for i in T if group[i] == "base"]
        if "fair_body_masked" in latest and m != "fair_body_masked" and bs:
            bt = latest["fair_body_masked"]["tasks"]
            row["base>mask"] = float(np.mean([T[i]["macro"] > bt[i]["macro"] for i in bs]))
        table[m] = row
    order = sorted(table, key=lambda m: (table[m]["family"] != "fair_baseline", -(table[m]["novel"] or 0)))
    hdr = ["method", "ckpt", "all", "base", "novel"] + [f"novel/{k}" for k in KINDS] + ["novel rec", "base rec"] + \
          [c for c, _ in VS] + ["base>mask"]
    fmt = lambda v: "" if v is None else (str(v) if isinstance(v, int) else f"{v:.4f}")
    out = [f"Novel classes ({len(novel)}): {', '.join(f['novel_names'])}",
           f"Meta-validation classes ({len(mv)}): {', '.join(f['metaval_names'])}",
           f"Tasks: {sum(g == 'base' for g in group.values())} base, {sum(g == 'novel' for g in group.values())} novel,"
           f" {sum(g == 'metaval' for g in group.values())} meta-validation only (not scored)", "",
           "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for m in order:
        out.append("| " + " | ".join([m] + [fmt(table[m].get(h)) for h in hdr[1:]]) + " |")
    md = "\n".join(out)
    (RES / f"{PRE}fair_summary.md").write_text(md + "\n", encoding="utf-8")
    (RES / f"{PRE}fair_summary.json").write_text(json.dumps(dict(table=table, group=group), indent=1), encoding="utf-8")
    say(md)


if __name__ == "__main__":
    main()
