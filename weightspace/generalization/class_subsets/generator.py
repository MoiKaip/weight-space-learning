"""Step 4: train one task-conditional generator, then score it on the benchmark.

Each training step:
  1. Curriculum: the largest allowed task size grows from --kmin (2) to --kmax (50) over the
     first --ramp fraction of training (0 = no curriculum); a step's size k is uniform in
     [kmin, current max]. --tasks tasks of that size are drawn from the training classes
     (a --within fraction from one dataset, the rest mixed; same-concept classes never together).
  2. Every class of every task gets the token of a random zoo member (10 views per class =
     data augmentation); --samples generated networks per task, each with its own z.
  3. Function-space loss on class-balanced training images of the task (min(512, 32k) per task):
       (1 - kd) * CE(true class among S)
     + kd * T^2 * KL(zoo teacher || generated), restricted to the task's classes from the image's
       own dataset (a zoo network has never seen other datasets, so it has no opinion there).
     The teacher is the 10-network ensemble of the image's dataset at T = 4, un-fine-tuned by
     default (--teacher ft for the ablation).
No weight-space targets: G1-G3 showed weight-copying objectives collapse as the number of
distinct networks grows, while function-space objectives do not.

--holdout fair (the leak-free test, fair_prep.py): trains only on base classes minus the meta-
validation classes, validates on tasks that contain a meta-validation class, and with --keep_best
scores the checkpoint with the best meta-validation accuracy (stops memorizing the training classes
from being rewarded). Benchmark fine-tuning then uses split 'fs' (a novel class only has its 32 support
images). Use with --tokens fair --kd 0 --info none so no zoo network or class name is involved.

After training: every benchmark task gets --n_eval networks (zoo view i and noise seed i for
sample i) -> balanced test accuracy (mean over samples, plus their ensemble), then the same
networks fine-tuned 100 steps on the task (method <tag>_ft100).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from weightspace.generalization.class_subsets.common import (C, CLASSES, DATASETS, DEVICE, DS_ORDER, N_ZOO, SMOKE, WORK, Timer, acts, bank, eval_generated,
                      fair_bank, fair_split, holdout_of, init_vectors, load_tasks, log_exp, log_tasks, sample_task, say, seg_stats, steps_of,
                      train_loop, unpack, zoo_ft, zoo_unft)
from weightspace.generalization.class_subsets.nets import ClassEncoder, HyperSet, HyperTF, use_base


def teacher_probs(B, src, T):
    """soft labels of every training image from its own dataset's zoo ensemble, [N_tr, 47] (zero padded)"""
    out = torch.zeros(len(B.G["tr"]), 47, device=DEVICE, dtype=torch.float16)
    for di, ds in enumerate(DS_ORDER):
        k = DATASETS[ds]["k"]
        Z = (zoo_unft if src == "unft" else zoo_ft)(ds).to(DEVICE)
        rows = B.ds_rows("tr", di)
        with torch.no_grad():
            for i in range(0, len(rows), 16384):
                r = rows[i:i + 16384]
                out[r, :k] = (acts(Z, B.xd(r, "tr", di), k)[2] / T).softmax(-1).mean(0).half()
    return out


def make_generator(a, allowed):
    """the generator described by args `a` (argparse namespace or its dict), on the GPU, untrained; also returns the tokens"""
    a = a if isinstance(a, argparse.Namespace) else argparse.Namespace(**a)
    tokens = torch.load(WORK / f"tokens_{a.tokens}.pt", weights_only=False)
    enc = ClassEncoder(tokens, a.feats.split(","), a.info, a.d, torch.tensor(allowed))
    if a.arch == "hyper":
        G = HyperSet(enc, seg_stats(), d=a.d, depth=a.depth, heads=a.heads, zdim=a.zdim)
    else:
        G = HyperTF(enc, seg_stats(), d=a.d, depth=a.depth, heads=a.heads, zdim=a.zdim, staged=a.staged)
    if getattr(a, "base", "none") != "none":
        if a.base == "random":
            bv, bk = init_vectors(1, C, 4242), C
        else:
            bf = torch.load(WORK / ("allclass.pt" if a.base == "allclass" else "body_fair.pt"), weights_only=False)
            bv, bk = bf["finals"][:1], bf.get("k", C)
        outs = [G.o1, G.o2] if a.arch == "hyper" else [G.outs[0][1], G.outs[1][1]]
        use_base(G, {n: v[0] for n, v in unpack(bv.float(), bk).items()}, outs)
        if getattr(a, "freeze_body", False):      # control: the body stays exactly the base; only output rows are generated
            for p_ in [*G.scale.base.parameters(), *(q for o in outs for q in o.parameters())]:
                p_.requires_grad_(False)
    return G.to(DEVICE), tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arch", choices=("hyper", "tf"), default="tf")
    ap.add_argument("--staged", action="store_true")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--depth", type=int, default=None, help="hyper: blocks (6); tf: blocks per stage (3)")
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--zdim", type=int, default=64)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tasks", type=int, default=8)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--kmin", type=int, default=2)
    ap.add_argument("--kmax", type=int, default=50)
    ap.add_argument("--ramp", type=float, default=0.5)
    ap.add_argument("--within", type=float, default=0.3)
    ap.add_argument("--ipc", type=int, default=32)
    ap.add_argument("--max_img", type=int, default=512)
    ap.add_argument("--kd", type=float, default=0.5)
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--E", type=int, default=8, help="exemplar images per class (staged generator)")
    ap.add_argument("--holdout", choices=("canonical", "none", "fair"), default="canonical")
    ap.add_argument("--feats", default="inp,hid,conf")
    ap.add_argument("--info", choices=("name", "id", "none"), default="name")
    ap.add_argument("--tokens", choices=("unft", "ft", "fair"), default="unft")
    ap.add_argument("--teacher", choices=("unft", "ft"), default="unft")
    ap.add_argument("--n_eval", type=int, default=5)
    ap.add_argument("--ft_eval", type=int, default=100)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--base", choices=("none", "allclass", "random", "fair"), default="none",
                    help="hidden layers = learned shared body (from the 103-way model / the 78-class body / a random init)"
                         " + generated change")
    ap.add_argument("--keep_best", action="store_true", help="score the checkpoint with the best held-out validation accuracy")
    ap.add_argument("--freeze_body", action="store_true", help="with --base: keep the body fixed, generate only the output rows")
    ap.add_argument("--no_eval", action="store_true", help="diagnostic run: validation curve only, nothing saved or logged")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    if a.depth is None:
        a.depth = 6 if a.arch == "hyper" else 3
    a.steps = steps_of(a.steps)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    Bk = fair_bank() if a.holdout == "fair" else bank()
    hold = set(holdout_of(a.holdout))
    allowed = [c["gid"] for c in CLASSES if c["gid"] not in hold]
    G, tokens = make_generator(a, allowed)
    EX = tokens["EX"].to(DEVICE)
    say(f"[{a.tag}] {a.arch}{' staged' if a.staged else ''}: {sum(p.numel() for p in G.parameters()) / 1e6:.2f}M params,"
        f" {len(allowed)} training classes, held out {sorted(hold)}")
    TP = teacher_probs(Bk, a.teacher, a.T) if a.kd else None
    CLS_DI = torch.tensor([c["di"] for c in CLASSES], device=DEVICE)
    CLS_LOC = torch.tensor([c["local"] for c in CLASSES], device=DEVICE)

    def generate(gids, nidx, z, ex_sel=None):
        ex = None
        if a.arch == "tf" and a.staged:
            sel = ex_sel if ex_sel is not None else torch.randint(0, EX.shape[1], (a.E,), device=DEVICE)
            ex = EX[gids][:, :, sel]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
            return G(gids, nidx, z, ex).float()

    # fixed validation tasks (validation images), seen and held-out classes
    # (fair: 'heldout' = the meta-validation classes; the novel classes are never looked at before the benchmark)
    vhold = fair_split()["metaval"] if a.holdout == "fair" else sorted(hold)
    novel = set(fair_split()["novel"]) if a.holdout == "fair" else set()
    vtasks = []
    vrng = np.random.default_rng(99)
    for k in (2, 5, 10, 20, 40):
        for _ in range(3):
            vtasks.append(("seen", sample_task(vrng, k, allowed)))
            if vhold:
                h = vhold
                must = [h[vrng.integers(len(h))]]
                vtasks.append(("heldout", sample_task(vrng, k, allowed, within_p=0.0, must=must)))
    log, best = [], dict(score=-1.0)

    @torch.no_grad()
    def validate(step):
        G.eval()
        res = {}
        for split, gids in vtasks:
            g = torch.tensor([gids] * 2, device=DEVICE)
            V = generate(g, torch.tensor([[0] * len(gids), [1] * len(gids)], device=DEVICE),
                         torch.randn(2, a.zdim, device=DEVICE), torch.arange(a.E, device=DEVICE))
            res.setdefault(split, []).append(eval_generated(V, gids, "va")["macro"])
        G.train()
        r = {s: float(np.mean(v)) for s, v in res.items()}
        log.append(dict(step=step, **r))
        say(f"  val step {step}: " + "  ".join(f"{s} {v:.4f}" for s, v in r.items()))
        if a.keep_best and r.get("heldout", r["seen"]) > best["score"]:
            best.update(score=r.get("heldout", r["seen"]), step=step,
                        state={n: v.detach().clone() for n, v in G.state_dict().items()})

    opt = torch.optim.AdamW([p_ for p_ in G.parameters() if p_.requires_grad], lr=a.lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    t0 = time.perf_counter()
    with Timer() as tt:
        for step in range(1, a.steps + 1):
            cur = a.kmax if a.ramp <= 0 else int(round(a.kmin + (a.kmax - a.kmin) * min(1.0, step / (a.ramp * a.steps))))
            k = int(rng.integers(a.kmin, cur + 1))
            gids = torch.tensor([sample_task(rng, k, allowed, a.within) for _ in range(a.tasks)], device=DEVICE)
            N = min(a.max_img, a.ipc * k)
            lab = (torch.arange(N, device=DEVICE) % k)[None].expand(a.tasks, N)
            idx = Bk.sample("tr", gids, lab)
            M = a.samples
            gm = gids.repeat_interleave(M, 0)
            V = generate(gm, torch.randint(0, N_ZOO, gm.shape, device=DEVICE), torch.randn(len(gm), a.zdim, device=DEVICE))
            x = Bk.xg(idx, "tr").repeat_interleave(M, 0)
            labm = lab.repeat_interleave(M, 0)
            lg = acts(V, x, k)[2]                                                     # [B*M, N, k]
            loss = F.cross_entropy(lg.reshape(-1, k), labm.reshape(-1))
            if a.kd:
                same = (CLS_DI[gm][:, None, :] == Bk.D["tr"][idx].repeat_interleave(M, 0)[..., None])   # [BM, N, k]
                t = TP[idx].repeat_interleave(M, 0).float().gather(2, CLS_LOC[gm][:, None, :].expand(-1, N, -1)) * same
                t = t / t.sum(-1, keepdim=True).clamp_min(1e-8)
                lq = (lg / a.T).masked_fill(~same, -1e4).log_softmax(-1)
                kl = (t * (t.clamp_min(1e-8).log() - lq)).sum(-1).mean() * a.T ** 2
                loss = (1 - a.kd) * loss + a.kd * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p_ for p_ in G.parameters() if p_.requires_grad], 1.0)
            opt.step()
            sch.step()
            if step % 200 == 0:
                say(f"step {step}/{a.steps} k<={cur} loss {loss.item():.4f}  t={time.perf_counter() - t0:.0f}s")
            if step % steps_of(a.val_every) == 0 or step == a.steps:
                validate(step)
    G.eval()
    if a.keep_best:
        G.load_state_dict(best["state"])
        say(f"  using the step-{best['step']} checkpoint (held-out validation {best['score']:.4f})")
    if a.no_eval:
        return
    best_step = best.get("step", a.steps)
    torch.save(dict(model=G.state_dict(), args=vars(a), log=log, best_step=best_step), WORK / f"gen_{a.tag}.pt")
    log_exp(dict(name=a.tag, family="generator", config=vars(a), train_time=tt.elapsed, val_log=log,
                 params=sum(p.numel() for p in G.parameters()), best_step=best_step))

    # ---- benchmark ----
    tasks = load_tasks()["tasks"]
    if SMOKE:
        tasks = tasks[::10]
    per, per_ft, cache = {}, {}, {}
    zgen = torch.Generator(device=DEVICE).manual_seed(1234)
    with torch.no_grad():
        g = torch.tensor([tasks[0]["gids"]] * a.n_eval, device=DEVICE)
        generate(g, torch.zeros_like(g), torch.randn(a.n_eval, a.zdim, device=DEVICE), torch.arange(a.E, device=DEVICE))
        for t in tasks:
            g = torch.tensor([t["gids"]] * a.n_eval, device=DEVICE)
            nidx = (torch.arange(a.n_eval, device=DEVICE) % N_ZOO)[:, None].expand_as(g)
            with Timer() as tg:
                V = generate(g, nidx, torch.randn(a.n_eval, a.zdim, device=DEVICE, generator=zgen),
                             torch.arange(a.E, device=DEVICE))
                torch.cuda.synchronize()
            r = eval_generated(V, t["gids"])
            r["gen_time_per_model"] = tg.elapsed / a.n_eval
            r["spread_l2"] = torch.pdist(V).mean().item() if a.n_eval > 1 else 0.0
            r["seen_by_generator"] = not (set(t["gids"]) & hold)
            r["novel"] = bool(set(t["gids"]) & novel)
            per[t["tid"]] = r
            cache[t["tid"]] = V.cpu()
    note = a.note or f"{a.arch}{' staged' if a.staged else ''}, holdout={a.holdout}, feats={a.feats}, info={a.info}"
    log_tasks(a.tag, "generator", per, config=vars(a), note=note,
              extra=dict(val_log=log, train_time=tt.elapsed, best_step=best_step))
    if a.ft_eval:
        fts = "fs" if a.holdout == "fair" else "tr"
        by = {}
        for t in tasks:
            by.setdefault(t["size"], []).append(t)
        for k, ts in by.items():
            gids = torch.tensor([t["gids"] for t in ts for _ in range(a.n_eval)], device=DEVICE)
            V0 = torch.cat([cache[t["tid"]] for t in ts])

            def fn(gn):
                lab = torch.randint(0, k, (len(gids), 128), device=DEVICE, generator=gn)
                return Bk.xg(Bk.sample(fts, gids, lab, gn), "tr"), lab
            V1, tf_ = train_loop(V0, k, steps_of(a.ft_eval), 3e-4, fn, seed=55 + k)
            for i, t in enumerate(ts):
                r = eval_generated(V1[i * a.n_eval:(i + 1) * a.n_eval], t["gids"])
                r["ft_time_per_model"] = tf_ / len(gids)
                r["seen_by_generator"] = per[t["tid"]]["seen_by_generator"]
                r["novel"] = per[t["tid"]]["novel"]
                per_ft[t["tid"]] = r
        log_tasks(f"{a.tag}_ft{a.ft_eval}", "generator+ft", per_ft, config=vars(a),
                  note=f"{note}; then {a.ft_eval} fine-tune steps (Adam 3e-4, class-balanced batch 128)")


if __name__ == "__main__":
    main()
