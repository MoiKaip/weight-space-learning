"""Common save/report helper so every generator is judged identically.

Every call to `report` also appends one line to the study's experiments.jsonl with
the full configuration, timings and accuracy statistics, so the experiment
history (including failed attempts) is never lost.
"""
from __future__ import annotations

import datetime
import os
import json

from pathlib import Path

import torch

from weightspace import paths
from weightspace.core.mlp import OUT_DIR, RESULTS_DIR, batched_forward, eval_vectors, load_data, load_zoo


@torch.no_grad()
def diversity(V, d):
    """Functional + weight-space diversity of the first 10 models in V.

    spread_l2  - mean pairwise L2 distance between raw weight vectors
                 (two independently trained originals: ~26)
    ens10_gain - test accuracy of the 10-model ensemble (averaged probabilities)
                 minus their mean single accuracy (originals: +0.0055).
                 ~0 means the samples are effectively one network.
    """
    V = V[:10].to(d["xte"].device).float()
    single = eval_vectors(V, d["xte"], d["yte"]).mean().item()
    p = batched_forward(V, d["xte"]).softmax(-1).mean(0)
    ens = (p.argmax(-1) == d["yte"]).float().mean().item()
    return dict(spread_l2=torch.pdist(V).mean().item(), ens10_acc=ens, ens10_gain=ens - single)

# The run log. G1 writes to results/generation/families/experiments.jsonl; studies that re-use these
# scripts on another zoo (G3, G5) set WS_LOG to their own file. With WS_FAMILIES_DIR set but no WS_LOG,
# rows go next to that zoo so they can never be mixed into the G1 record by accident.
if os.environ.get("WS_LOG"):
    LOG = Path(os.environ["WS_LOG"])
elif os.environ.get("WS_FAMILIES_DIR"):
    LOG = paths.FAMILIES_DIR / "experiments.jsonl"
else:
    LOG = RESULTS_DIR / "experiments.jsonl"
LOG.parent.mkdir(parents=True, exist_ok=True)


def summarize(name, te, va, timings, extra, note="", div=None):
    z = load_zoo()
    zoo_mean = z["test_acc"].mean().item()
    t_train = float(sum(z["train_times"]) / len(z["train_times"]))
    return dict(
        time=datetime.datetime.now().isoformat(timespec="seconds"), name=name, note=note,
        n=len(te), test_mean=te.mean().item(), test_median=te.median().item(),
        test_min=te.min().item(), test_max=te.max().item(), test_std=te.std().item(),
        val_mean=va.mean().item(), best_by_val_test=te[int(va.argmax())].item(),
        frac_ge_zoo_mean=(te >= zoo_mean).float().mean().item(),
        zoo_mean=zoo_mean, zoo_train_time_per_model=t_train,
        timings=timings, config=extra.get("args", extra) if extra else {}, diversity=div or {},
        extra={k: v for k, v in (extra or {}).items() if k != "args"},
        meta=json.loads(os.environ.get("WS_EXP_META", "{}")))


def report(name: str, V: torch.Tensor, timings: dict, extra: dict | None = None,
           note: str = ""):
    """V: generated raw (de-normalized) weight vectors [N, D].

    timings must contain:
      gen_train_time  - seconds spent training the generator (excl. zoo)
      sample_time_per_model - seconds to produce one model when sampled in a batch
      sample_time_single    - seconds to produce one model alone (batch size 1)
    """
    d = load_data()
    V = V.float()
    te = eval_vectors(V.to(d["xte"].device), d["xte"], d["yte"])
    va = eval_vectors(V.to(d["xte"].device), d["xva"], d["yva"])
    torch.save(dict(V=V.cpu(), test_acc=te, val_acc=va, timings=timings,
                    extra=extra or {}), OUT_DIR / f"gen_{name}.pt")
    rec = summarize(name, te, va, timings, extra, note or os.environ.get("WS_EXP_NOTE", ""),
                    div=diversity(V, d))
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[{name}] n={len(V)}  test mean {te.mean():.4f}  median {te.median():.4f}  "
          f"max {te.max():.4f}  min {te.min():.4f}  | val mean {va.mean():.4f}  "
          f">=zoo-mean {rec['frac_ge_zoo_mean']:.2f}")
    print(f"[{name}] timings {timings}")
    return te, va


def backfill(name: str, note: str = ""):
    """Append a log entry for a gen_<name>.pt produced before logging existed."""
    g = torch.load(OUT_DIR / f"gen_{name}.pt", weights_only=False)
    rec = summarize(name, g["test_acc"], g["val_acc"], g["timings"], g["extra"], note)
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def add_diversity_to_log():
    """Fill in diversity metrics for log entries written before they existed."""
    d = load_data()
    out = []
    for l in open(LOG):
        r = json.loads(l)
        if not r.get("diversity"):
            p = OUT_DIR / f"gen_{r['name']}.pt"
            if p.exists():
                r["diversity"] = diversity(torch.load(p, weights_only=False)["V"], d)
        out.append(json.dumps(r) + "\n")
    open(LOG, "w").writelines(out)
