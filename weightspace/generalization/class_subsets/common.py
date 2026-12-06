"""X3 shared code: one bank of 103 classes pooled from the five G2 datasets.

Task = any subset S of bank classes (possibly from several datasets). A generator reads
one "class token" per class in S and outputs a 784-128-64-|S| MLP that classifies
exactly those classes.

Inputs. Every G2 zoo network was trained on its own dataset's standardization
(mu_d, sd_d). Generated / all-class / scratch networks see one shared standardization
(MU, SD over the pooled training images) because a task can mix datasets. Images live
on the GPU as uint8 (~330 MB for all splits) and are standardized per batch.

Splits are identical to G2 (mt.load): the official training set loses 10,000
images (seed 1234) to validation; the official test set is used only for reporting.

Name conflicts. MNIST digits = EMNIST-balanced digits, and EMNIST-letters 'a' covers
EMNIST-balanced 'A' and 'a'. Two classes from different datasets with the same
lower-cased name are never put in the same task (they are the same concept, so no
classifier could separate them).
"""
from __future__ import annotations

import datetime
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from weightspace import paths
from weightspace.core import datasets as mt
from weightspace.core.datasets import DATASETS, H1, H2, IN, Timer, forward, init_vectors, pack, raw_arrays, spec, unpack  # noqa: E402,F401

RES = paths.SUBSETS_RESULTS
SMOKE = paths.SMOKE   # WS_SMOKE=1: tiny step counts, separate work folder + result files
WORK = paths.SUBSETS_WORK
for _d in (RES, WORK):
    _d.mkdir(parents=True, exist_ok=True)
PRE = "smoke_" if SMOKE else ""
EXP_LOG = RES / f"{PRE}experiments.jsonl"        # per-run records (zoo fine-tunes, generator training)
TASK_LOG = RES / f"{PRE}task_results.jsonl"      # one line per method: accuracy on every benchmark task
TASKS = RES / "tasks.json"                        # held-out classes + the benchmark (written by tasks.py)
DEVICE = mt.DEVICE

DS_ORDER = ["mnist", "fmnist", "kmnist", "emnist_letters", "emnist_balanced"]
CONFLICT_DS = {"mnist", "emnist_letters", "emnist_balanced"}   # datasets whose names can name the same concept
N_ZOO = 10


def steps_of(n):
    return max(2, n // 200) if SMOKE else n


def zoo_unft(ds):
    """the G2 zoo finals (aligned to member 0), never fine-tuned"""
    return mt.zoo(ds)["finals"].float()


def zoo_ft(ds):
    """the same networks after the 1,000-step fine-tune pass (finetune_zoo.py)"""
    return torch.load(WORK / f"zoo_ft_{ds}.pt", weights_only=False)["finals"].float()


def class_table():
    """[{gid, ds, di, local, name, key}] for all 103 classes, in DS_ORDER."""
    out = []
    for di, ds in enumerate(DS_ORDER):
        for j, nm in enumerate(DATASETS[ds]["names"]):
            out.append(dict(gid=len(out), ds=ds, di=di, local=j, name=nm,
                            key=nm.lower() if ds in CONFLICT_DS else None))
    return out


CLASSES = class_table()
C = len(CLASSES)
CLS_DI = torch.tensor([c["di"] for c in CLASSES])
CLS_LOCAL = torch.tensor([c["local"] for c in CLASSES])
DS_K = [DATASETS[ds]["k"] for ds in DS_ORDER]
DS_OFF = np.cumsum([0] + DS_K)[:-1].tolist()


def _conflicts():
    M = torch.zeros(C, C, dtype=torch.bool)
    for a in CLASSES:
        for b in CLASSES:
            if a["di"] != b["di"] and a["key"] is not None and a["key"] == b["key"]:
                M[a["gid"], b["gid"]] = True
    return M


CONFLICT = _conflicts()


def compatible(gids):
    g = torch.as_tensor(list(gids))
    return not CONFLICT[g][:, g].any().item()


# ---------------------------------------------------------------------------------------
# the image bank
# ---------------------------------------------------------------------------------------
class Bank:
    """All splits of all five datasets on the GPU (uint8) with global class ids."""

    def __init__(self):
        X, G = {s: [] for s in ("tr", "va", "te")}, {s: [] for s in ("tr", "va", "te")}
        self.mu_d, self.sd_d = [], []
        s1 = s2 = n = 0.0
        for di, ds in enumerate(DS_ORDER):
            xtr, ytr, xte, yte = raw_arrays(ds)
            perm = np.random.default_rng(1234).permutation(len(xtr))
            va, tr = perm[:10000], perm[10000:]
            f = xtr[tr].astype(np.float32) / 255.
            self.mu_d.append(float(f.mean()))     # same arithmetic as mt.load -> identical zoo inputs
            self.sd_d.append(float(f.std()))
            s1 += float(f.astype(np.float64).sum()); s2 += float((f.astype(np.float64) ** 2).sum()); n += f.size
            del f
            for s, (x, y) in dict(tr=(xtr[tr], ytr[tr]), va=(xtr[va], ytr[va]), te=(xte, yte)).items():
                X[s].append(torch.from_numpy(np.array(x, copy=True)))
                G[s].append(torch.from_numpy(y + DS_OFF[di]))
        self.MU = s1 / n
        self.SD = math.sqrt(s2 / n - self.MU ** 2)
        self.X = {s: torch.cat(v).to(DEVICE) for s, v in X.items()}
        self.G = {s: torch.cat(v).to(DEVICE) for s, v in G.items()}
        self.D = {s: CLS_DI.to(DEVICE)[g] for s, g in self.G.items()}          # dataset index of each image
        self.L = {s: CLS_LOCAL.to(DEVICE)[g] for s, g in self.G.items()}       # label inside its own dataset
        self.pool, self.start, self.count = {}, {}, {}
        for s, g in self.G.items():
            self.pool[s] = torch.argsort(g, stable=True)
            cnt = torch.bincount(g, minlength=C)
            self.count[s], self.start[s] = cnt, torch.cumsum(cnt, 0) - cnt
        self._mu_d = torch.tensor(self.mu_d, device=DEVICE)
        self._sd_d = torch.tensor(self.sd_d, device=DEVICE)

    # inputs ------------------------------------------------------------------------------
    def xg(self, idx, s):
        """shared standardization (generated / all-class / scratch networks)"""
        return (self.X[s][idx].float() / 255. - self.MU) / self.SD

    def xd(self, idx, s, di=None):
        """each image standardized with its own dataset's statistics (the zoo networks' input)"""
        raw = self.X[s][idx].float() / 255.
        d = self.D[s][idx] if di is None else torch.full(idx.shape, di, device=DEVICE)
        return (raw - self._mu_d[d][..., None]) / self._sd_d[d][..., None]

    def g_to_d(self, xg, di):
        """shared-standardized images -> dataset di's standardization"""
        return (xg * self.SD + self.MU - self.mu_d[di]) / self.sd_d[di]

    # sampling ----------------------------------------------------------------------------
    def sample(self, s, gids, lab, gen=None):
        """gids [B, k] class ids per task, lab [B, N] position in the task -> image indices [B, N]"""
        g = gids.gather(1, lab)
        r = torch.rand(lab.shape, device=DEVICE, generator=gen)
        cnt = self.count[s][g]
        pos = self.start[s][g] + (r * cnt).long().clamp_max(cnt - 1)
        return self.pool[s][pos]

    def rows(self, s, gids):
        """every image of the given classes: (indices [N], position-in-task labels [N])"""
        idx, lab = [], []
        for j, g in enumerate(gids):
            a, n = int(self.start[s][g]), int(self.count[s][g])
            idx.append(self.pool[s][a:a + n])
            lab.append(torch.full((n,), j, device=DEVICE, dtype=torch.long))
        return torch.cat(idx), torch.cat(lab)

    def ds_rows(self, s, di):
        return torch.nonzero(self.D[s] == di).squeeze(1)

    def add_view(self, name, src, idx):
        """split `name` = split `src`'s images, but sampling / rows only from indices idx"""
        for t in (self.X, self.G, self.D, self.L):
            t[name] = t[src]
        g = self.G[src][idx]
        self.pool[name] = idx[torch.argsort(g, stable=True)]
        cnt = torch.bincount(g, minlength=C)
        self.count[name], self.start[name] = cnt, torch.cumsum(cnt, 0) - cnt


_BANK = None


def bank():
    global _BANK
    if _BANK is None:
        _BANK = Bank()
    return _BANK


# ---------------------------------------------------------------------------------------
# tasks
# ---------------------------------------------------------------------------------------
def sample_task(rng, k, allowed, within_p=0.3, must=()):
    """k compatible classes from `allowed` (always containing `must`).
    within: all from one dataset (if one has room); otherwise a greedy mix of datasets."""
    allowed = [g for g in allowed if g not in must]
    if not must and rng.random() < within_p:
        by = {}
        for g in allowed:
            by.setdefault(CLASSES[g]["di"], []).append(g)
        room = [v for v in by.values() if len(v) >= k]
        if room:
            v = room[rng.integers(len(room))]
            return sorted(rng.choice(v, k, replace=False).tolist())
    for _ in range(50):
        out = list(must)
        for g in rng.permutation(allowed).tolist():
            if len(out) == k:
                break
            if not out or not CONFLICT[g, out].any():
                out.append(g)
        if len(out) == k:
            return sorted(out)
    raise RuntimeError(f"could not sample a compatible task of size {k}")


def load_tasks():
    return json.loads(TASKS.read_text())


def holdout_of(name):
    """classes a generator may not train on: canonical = the 12 benchmark held-out classes;
    fair = the novel concepts + the meta-validation classes (fair_split)"""
    if name == "fair":
        f = fair_split()
        return f["novel"] + f["metaval"]
    return load_tasks()["holdout"] if name == "canonical" else []


# ---------------------------------------------------------------------------------------
# the leak-free split (29 Oct)
# ---------------------------------------------------------------------------------------
FAIR = RES / "fair_split.json"
N_SUP = 32


def _closure(gids):
    """gids + every class naming the same concept in another dataset, transitively (MNIST 7 -> balanced 7, ...)"""
    out = set(gids)
    while True:
        add = {g for g in range(C) for h in out if CONFLICT[g, h]}
        if add <= out:
            return sorted(out)
        out |= add


def fair_split():
    """novel   the 12 canonical held-out classes closed under same-concept twins (25 classes): no
               network, body or generator ever trains on them; each has only its support set
       metaval a few more concepts (closed the same way) the generator never trains on but the
               80-class body does - used only to pick the generator checkpoint
       base    everything that is not novel (the 78 classes the body is trained on)
       support 32 random training images per class (seed 4321): the only images of a novel class
               any method may use (tokens, exemplars, fine-tuning, baselines)"""
    if FAIR.exists():
        return json.loads(FAIR.read_text())
    novel = _closure(load_tasks()["holdout"])
    rng = np.random.default_rng(77)
    rest = [c for c in CLASSES if c["gid"] not in novel]
    mv = []
    for ds, n in (("fmnist", 1), ("kmnist", 2)):
        pool = [c["gid"] for c in rest if c["ds"] == ds]
        mv += rng.choice(pool, n, replace=False).tolist()
    keys = sorted({c["key"] for c in rest if c["key"] is not None})
    for key in rng.choice(keys, 2, replace=False):
        mv += _closure([next(c["gid"] for c in rest if c["key"] == key)])
    B = bank()
    g = torch.Generator(device=DEVICE).manual_seed(4321)
    sup = []
    for c in range(C):
        a, n = int(B.start["tr"][c]), int(B.count["tr"][c])
        sup.append(B.pool["tr"][a + torch.randperm(n, device=DEVICE, generator=g)[:N_SUP]].tolist())
    f = dict(novel=novel, metaval=sorted(mv), base=[g for g in range(C) if g not in novel], support=sup,
             novel_names=[f"{CLASSES[g]['ds']}:{CLASSES[g]['name']}" for g in novel],
             metaval_names=[f"{CLASSES[g]['ds']}:{CLASSES[g]['name']}" for g in sorted(mv)])
    FAIR.write_text(json.dumps(f))
    return f


def fair_bank():
    """the bank plus split 'fs': training images of every base class, but only the support set of a novel class"""
    B = bank()
    if "fs" not in B.pool:
        f = fair_split()
        keep = torch.ones(len(B.G["tr"]), dtype=torch.bool, device=DEVICE)
        for g in f["novel"]:
            keep[B.G["tr"] == g] = False
        keep[torch.tensor([i for g in f["novel"] for i in f["support"][g]], device=DEVICE)] = True
        B.add_view("fs", "tr", torch.nonzero(keep).squeeze(1))
    return B


# ---------------------------------------------------------------------------------------
# networks as vectors
# ---------------------------------------------------------------------------------------
def dim_k(k):
    return sum(int(np.prod(s)) for _, s in spec(k))


def acts(V, x, k):
    """hidden activations and logits of V [B, D] on x [N, 784] or [B, N, 784]"""
    p = unpack(V, k)
    eq = "nd,bhd->bnh" if x.dim() == 2 else "bnd,bhd->bnh"
    h1 = F.relu(torch.einsum(eq, x, p["W1"]) + p["b1"][:, None])
    h2 = F.relu(torch.einsum("bnd,bhd->bnh", h1, p["W2"]) + p["b2"][:, None])
    return h1, h2, torch.einsum("bnd,bhd->bnh", h2, p["W3"]) + p["b3"][:, None]


def train_loop(V, k, steps, lr, batch_fn, seed=0, head_only=False):
    """B networks trained as one tensor (Adam + cosine, as in G2); batch_fn(gen) -> x [B,N,784], y [B,N].
    head_only: hidden layers frozen (their gradients zeroed, so Adam never moves them)"""
    P = V.clone().float().to(DEVICE).requires_grad_(True)
    opt = torch.optim.Adam([P], lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    with Timer() as t:
        for _ in range(steps):
            x, y = batch_fn(g)
            loss = F.cross_entropy(forward(P, x, k).reshape(-1, k), y.reshape(-1)) * P.shape[0]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if head_only:
                P.grad[:, :P.shape[1] - (H2 + 1) * k] = 0
            opt.step()
            sch.step()
    return P.detach(), t.elapsed


def seg_stats():
    """mean/std of each weight tensor over every zoo network (sets the output scale of generators)"""
    f = WORK / "seg_stats.pt"
    if f.exists():
        return torch.load(f)
    acc = {n: [] for n, _ in spec(10)}
    for ds in DS_ORDER:
        p = unpack(zoo_unft(ds), DATASETS[ds]["k"])
        for n in acc:
            acc[n].append(p[n].flatten())
    st = {n: (torch.cat(v).mean().item(), torch.cat(v).std().item()) for n, v in acc.items()}
    torch.save(st, f)
    return st


# ---------------------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------------------
def _scores(pred, lab, k):
    """pred [M, N], lab [N] -> micro [M], macro (balanced accuracy) [M]"""
    ok = (pred == lab[None]).float()
    per = torch.zeros(pred.shape[0], k, device=DEVICE).index_add_(1, lab, ok)
    per = per / torch.bincount(lab, minlength=k).clamp_min(1)[None]
    return ok.mean(1), per.mean(1)


@torch.no_grad()
def eval_generated(V, gids, s="te", chunk=8192):
    """V [M, D_k] networks for task gids (shared standardization) -> dict of scores"""
    B = bank()
    k = len(gids)
    idx, lab = B.rows(s, gids)
    V = V.to(DEVICE).float()
    P = []
    for i in range(0, len(idx), chunk):
        P.append(forward(V, B.xg(idx[i:i + chunk], s), k).softmax(-1))
    return score_probs(torch.cat(P, 1), lab, k)


def score_probs(P, lab, k):
    """P [M, N, k] class probabilities of M models -> score dict (rec = per-class recall, mean over models)"""
    mi, ma = _scores(P.argmax(-1), lab, k)
    emi, ema = _scores(P.mean(0, keepdim=True).argmax(-1), lab, k)
    ok = (P.argmax(-1) == lab[None]).float().mean(0)
    rec = torch.zeros(k, device=DEVICE).index_add_(0, lab, ok) / torch.bincount(lab, minlength=k).clamp_min(1)
    return dict(micro=mi.mean().item(), macro=ma.mean().item(), macro_min=ma.min().item(), macro_max=ma.max().item(),
                ens_micro=emi.item(), ens_macro=ema.item(), n_models=P.shape[0], n_test=len(lab), rec=rec.tolist())


def log_exp(rec):
    rec = dict(time=datetime.datetime.now().isoformat(timespec="seconds"), **rec)
    with open(EXP_LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")


def log_tasks(method, family, per_task, config=None, note="", extra=None):
    """per_task: {tid: score dict}. One line per method; summary.py takes the latest line per method."""
    rec = dict(time=datetime.datetime.now().isoformat(timespec="seconds"), method=method, family=family, note=note,
               config=config or {}, extra=extra or {}, tasks=per_task)
    with open(TASK_LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    m = np.mean([v["macro"] for v in per_task.values()])
    print(f"[{method}] {len(per_task)} tasks, mean balanced acc {m:.4f}", flush=True)


def say(s):
    print(s, flush=True)
