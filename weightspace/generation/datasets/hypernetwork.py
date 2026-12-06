"""Generator D (zoo-primed functional hypernetwork) for any dataset, same recipe as G1.

Stage 1: IMLE on the aligned zoo (each real checkpoint pulls its nearest generated sample).
Stage 2: generated classifiers are run on training images; loss = (1-kd)*CE + kd*KL to the
         zoo ensemble (T=4) + lam*IMLE prior.   D6 = lam 0, 6k steps; D10 = lam 0.1, 20k steps.
Optional --cond: one hypernetwork for several 10-class datasets, conditioned on a learned
dataset embedding (added to the seed); each step trains on one dataset in turn.
"""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from weightspace.core.datasets import (CK, DEVICE, Normalizer, Pos, Timer, acc_of, detokenize, forward, load, positions, report, zoo)
from weightspace.core.transformer import Block, FinalLayer


class Hyper(nn.Module):
    def __init__(self, k, zdim=64, d=256, depth=6, heads=8, n_cond=0):
        super().__init__()
        self.k, self.zdim = k, zdim
        n_tok = len(positions(k)[0])
        self.pos = Pos(k, d)
        self.base = nn.Parameter(torch.zeros(n_tok, d))
        self.zmlp = nn.Sequential(nn.Linear(zdim, d), nn.SiLU(), nn.Linear(d, d))
        self.ztok = nn.Linear(zdim, d)
        self.cond = nn.Embedding(n_cond, zdim) if n_cond else None
        self.blocks = nn.ModuleList([Block(d, heads, cond_dim=d) for _ in range(depth)])
        self.out = FinalLayer(d, 256, cond_dim=d)

    def forward(self, z, c=None):
        if self.cond is not None:
            z = z + self.cond(c)
        cc = self.zmlp(z)
        h = (self.pos() + self.base)[None] + self.ztok(z)[:, None]
        for b in self.blocks:
            h = b(h, cc)
        return detokenize(self.out(h, cc).float(), self.k)      # normalized weight vectors


def imle(G, X):
    with torch.no_grad():
        nn_idx = torch.cdist(X, G.detach()).argmin(1)
    return ((G[nn_idx] - X) ** 2).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, help="dataset, or comma-separated 10-class datasets with --cond")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--s1_steps", type=int, default=1500)
    ap.add_argument("--s2_steps", type=int, default=6000)
    ap.add_argument("--K", type=int, default=24)
    ap.add_argument("--R", type=int, default=16)
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--img_bs", type=int, default=256)
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--kd", type=float, default=0.7)
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr2", type=float, default=2e-4)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--n_gen", type=int, default=100)
    ap.add_argument("--cond", action="store_true")
    ap.add_argument("--note", default="")
    ap.add_argument("--seed", type=int, default=0, help="generator seed (seed-repeat runs use 1 and 2); 0 = the original runs")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    say = lambda s: print(s, flush=True)
    dss = a.ds.split(",")
    D = {ds: load(ds) for ds in dss}
    k = D[dss[0]]["k"]
    assert all(D[ds]["k"] == k for ds in dss)
    Z = {ds: zoo(ds) for ds in dss}
    # one normalizer per dataset (each zoo has its own weight statistics)
    NZ, X, TEACH = {}, {}, {}
    for ds in dss:
        V = torch.cat([Z[ds]["snapshots"].flatten(0, 1).float(), Z[ds]["finals"].float()])
        NZ[ds] = Normalizer(V, k)
        X[ds] = NZ[ds].norm(V)
        TEACH[ds] = Z[ds]["finals"].to(DEVICE).float()
        del V
    H = Hyper(k, depth=a.depth, n_cond=len(dss) if a.cond else 0).to(DEVICE)
    say(f"Hyper params {sum(p.numel() for p in H.parameters()) / 1e6:.2f}M, datasets {dss}")
    cid = lambda i, m: torch.full((m,), i, device=DEVICE, dtype=torch.long) if a.cond else None
    log, t0 = [], time.perf_counter()

    def gen(i, m):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
            return H(torch.randn(m, H.zdim, device=DEVICE), cid(i, m)).float()

    def val_check(tag):
        H.eval()
        with torch.no_grad():
            for i, ds in enumerate(dss):
                acc = acc_of(NZ[ds].denorm(gen(i, 32)), D[ds]["xva"], D[ds]["yva"], k)
                log.append(dict(stage=tag, dataset=ds, val_mean=acc.mean().item(), val_min=acc.min().item()))
                say(f"  [{tag}] {ds} val acc of 32 samples: mean {acc.mean():.4f} min {acc.min():.4f}")
        H.train()

    with Timer() as tt:
        opt = torch.optim.AdamW(H.parameters(), lr=a.lr, weight_decay=0.0)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.s1_steps * len(dss), pct_start=0.05)
        for step in range(1, a.s1_steps * len(dss) + 1):
            i = step % len(dss); ds = dss[i]
            loss = imle(gen(i, a.K), X[ds][torch.randint(0, len(X[ds]), (a.R,), device=DEVICE)])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(H.parameters(), 1.0); opt.step(); sch.step()
            if step % 500 == 0:
                say(f"s1 step {step} imle {loss.item():.4f}  t={time.perf_counter() - t0:.0f}s")
        val_check("after_stage1")
        opt = torch.optim.AdamW(H.parameters(), lr=a.lr2, weight_decay=0.0)
        total2 = a.s2_steps * len(dss)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr2, total_steps=total2, pct_start=0.05)
        for step in range(1, total2 + 1):
            i = step % len(dss); ds = dss[i]; d = D[ds]
            Gn = gen(i, a.M + (a.K // 2 if a.lam else 0))
            idx = torch.randint(0, len(d["xtr"]), (a.img_bs,), device=DEVICE)
            lg = forward(NZ[ds].denorm(Gn[:a.M]), d["xtr"][idx], k)
            ce = F.cross_entropy(lg.reshape(-1, k), d["ytr"][idx].repeat(a.M))
            if a.kd:
                with torch.no_grad():
                    tp = (forward(TEACH[ds], d["xtr"][idx], k) / a.T).softmax(-1).mean(0)
                kl = F.kl_div((lg / a.T).log_softmax(-1).reshape(-1, k), tp[None].expand_as(lg).reshape(-1, k),
                              reduction="batchmean") * a.T ** 2
                ce = (1 - a.kd) * ce + a.kd * kl
            loss = ce
            if a.lam:
                loss = loss + a.lam * imle(Gn, X[ds][torch.randint(0, len(X[ds]), (a.R,), device=DEVICE)])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(H.parameters(), 1.0); opt.step(); sch.step()
            if step % 500 == 0:
                say(f"s2 step {step} loss {loss.item():.4f}  t={time.perf_counter() - t0:.0f}s")
            if step % (1000 * len(dss)) == 0:
                val_check(f"s2_{step // len(dss)}")
    gen_time = tt.elapsed
    H.eval()
    torch.save(dict(model=H.state_dict(), norm={ds: NZ[ds].state() for ds in dss}, args=vars(a), k=k), CK / f"gen_{a.tag}.pt")
    for i, ds in enumerate(dss):
        with torch.no_grad():
            gen(i, 4)
            with Timer() as t1:
                NZ[ds].denorm(gen(i, 1))
            with Timer() as tb:
                G = torch.cat([NZ[ds].denorm(gen(i, 50)) for _ in range(a.n_gen // 50)])
        report(ds, a.tag, G, dict(gen_train_time=gen_time, sample_time_per_model=tb.elapsed / len(G), sample_time_single=t1.elapsed),
               "hypernetwork-cond" if a.cond else "hypernetwork", config=vars(a), note=a.note,
               extra=dict(log=[e for e in log if e["dataset"] == ds], datasets=dss, generator=f"gen_{a.tag}.pt"))


if __name__ == "__main__":
    main()
