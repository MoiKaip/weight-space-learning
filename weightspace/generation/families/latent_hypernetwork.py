"""New idea E4: functional hypernetwork in SANE's latent space.

SANE's transformer autoencoder (B) reconstructs the originals almost losslessly
(0.8900 vs 0.8903) and its samples are fairly diverse, but random KDE draws from
its latent space make weak classifiers (0.78). The weight-space hypernetwork (D)
is accurate but collapses to one network. This combines them:

  z ~ N(0, I) -> latent hypernetwork (transformer over the 586 token positions,
  adaLN from z) -> per-token SANE latents -> FROZEN SANE decoder -> weights

Stage 1: IMLE against the SANE encodings of every zoo checkpoint (cheap, in the
         64-d per-token latent space) - covers all 10 runs.
Stage 2: ensemble-distillation task loss through the frozen decoder, keeping the
         latent IMLE term as a prior, plus optional negative-correlation diversity.

The frozen decoder only knows how to emit realistic, zoo-like weights, which is
the hoped-for brake on collapse. Generator training time = SANE AE training
(from the B2 run) + this run.
"""
from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from weightspace.core.mlp import teacher_finals  # G3: optional fixed teacher
from weightspace.core.mlp import (CKPT_DIR, DEVICE, N_TOKENS, Normalizer, Timer, batched_forward,
                    detokenize, eval_vectors, load_data, load_zoo, seed_all, tokenize)
from weightspace.generation.families.dit_guided import task_loss
from weightspace.generation.families.hypernetwork import imle_loss
from weightspace.generation.families.sane import SANE
from weightspace.core.reporting import LOG, report
from weightspace.core.transformer import Block, FinalLayer, TokenPos


class LatentHyper(nn.Module):
    def __init__(self, dz, zdim=64, d=256, depth=4, heads=8):
        super().__init__()
        self.zdim = zdim
        self.pos = TokenPos(d)
        self.base = nn.Parameter(torch.zeros(N_TOKENS, d))
        self.zmlp = nn.Sequential(nn.Linear(zdim, d), nn.SiLU(), nn.Linear(d, d))
        self.ztok = nn.Linear(zdim, d)
        self.blocks = nn.ModuleList([Block(d, heads, cond_dim=d) for _ in range(depth)])
        self.out = FinalLayer(d, dz, cond_dim=d)

    def forward(self, z):
        c = self.zmlp(z)
        h = (self.pos() + self.base)[None] + self.ztok(z)[:, None]
        for b in self.blocks:
            h = b(h, c)
        return self.out(h, c)

    def sample(self, n):
        return self(torch.randn(n, self.zdim, device=DEVICE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sane_ckpt", default="gen_sane_r4.pt")
    ap.add_argument("--sane_run", default="sane_r4")
    ap.add_argument("--s1_steps", type=int, default=1500)
    ap.add_argument("--s2_steps", type=int, default=6000)
    ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--R", type=int, default=32)
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--img_bs", type=int, default=256)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--div_ncl", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr2", type=float, default=2e-4)
    ap.add_argument("--n_gen", type=int, default=100)
    ap.add_argument("--tag", default="x_sane_latent")
    args = ap.parse_args()
    seed_all(0)

    d = load_data()
    z = load_zoo()
    V = torch.cat([z["snapshots"].flatten(0, 1), z["finals"]])
    ck = torch.load(CKPT_DIR / args.sane_ckpt, weights_only=False)
    nz = Normalizer(V).to(DEVICE)
    X = nz.norm(V.to(DEVICE))
    ae = SANE(dz=ck["args"]["dz"]).to(DEVICE)
    ae.load_state_dict(ck["model"]); ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)
    teacher = teacher_finals(z).to(DEVICE)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ZL = torch.cat([ae.encode(tokenize(X[i:i + 64])).float() for i in range(0, len(X), 64)])
    zmu, zsd = ZL.mean(0), ZL.std(0) + 1e-6
    ZLn = ((ZL - zmu) / zsd).flatten(1)                  # normalized latents, [N, 586*dz]

    def decode(Zn):  # normalized flat latents -> raw weights (differentiable)
        Zl = Zn.view(-1, N_TOKENS, ZL.shape[-1]) * zsd + zmu
        with torch.autocast("cuda", dtype=torch.bfloat16):
            T = ae.decode(Zl)
        return nz.denorm(detokenize(T.float()))

    H = LatentHyper(ZL.shape[-1]).to(DEVICE)
    print(f"latent hypernet params {sum(p.numel() for p in H.parameters()) / 1e6:.1f}M", flush=True)
    t0, log = time.perf_counter(), []

    def val_check(tag):
        H.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            G = decode(H.sample(32).float().flatten(1))
        a = eval_vectors(G, d["xva"], d["yva"])
        H.train()
        log.append(dict(stage=tag, val_mean=a.mean().item(), val_min=a.min().item()))
        print(f"  [{tag}] val mean {a.mean():.4f} min {a.min():.4f}  t={time.perf_counter() - t0:.0f}s", flush=True)

    with Timer() as tt:
        opt = torch.optim.AdamW(H.parameters(), lr=args.lr)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=max(args.s1_steps, 1), pct_start=0.05)
        for step in range(1, args.s1_steps + 1):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                G = H.sample(args.K)
            loss = imle_loss(G.float().flatten(1), ZLn[torch.randint(0, len(ZLn), (args.R,), device=DEVICE)])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(H.parameters(), 1.0); opt.step(); sch.step()
            if step % 500 == 0:
                print(f"s1 step {step} imle {loss.item():.4f}", flush=True)
        val_check("after_stage1")

        opt = torch.optim.AdamW(H.parameters(), lr=args.lr2)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr2, total_steps=args.s2_steps, pct_start=0.05)
        n = d["xtr"].shape[0]
        for step in range(1, args.s2_steps + 1):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                Gl = H.sample(args.M).float().flatten(1)
            Vg = decode(Gl)
            idx = torch.randint(0, n, (args.img_bs,), device=DEVICE)
            loss = task_loss(Vg, d["xtr"][idx], d["ytr"][idx], teacher)
            if args.div_ncl > 0:
                lp = batched_forward(Vg, d["xtr"][idx]).log_softmax(-1)
                lbar = lp.exp().mean(0, keepdim=True).clamp_min(1e-8).log()
                loss = loss - args.div_ncl * (lp.exp() * (lp - lbar)).sum(-1).mean()
            prior = imle_loss(Gl, ZLn[torch.randint(0, len(ZLn), (args.R,), device=DEVICE)])
            loss = loss + args.lam * prior
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(H.parameters(), 1.0); opt.step(); sch.step()
            if step % 500 == 0:
                print(f"s2 step {step} loss {loss.item():.4f} imle {prior.item():.4f}  t={time.perf_counter() - t0:.0f}s", flush=True)
            if step % 1000 == 0:
                val_check(f"s2_{step}")
    H.eval()
    torch.save(dict(model=H.state_dict(), args=vars(args)), CKPT_DIR / f"gen_{args.tag}.pt")

    def sample(m):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.cat([decode(H.sample(min(50, m - i)).float().flatten(1)) for i in range(0, m, 50)])

    sample(4)
    with Timer() as t1:
        sample(1)
    with Timer() as tb:
        G = sample(args.n_gen)
    prev = [json.loads(l) for l in open(LOG) if json.loads(l)["name"] == args.sane_run]
    base = prev[0]["timings"]["gen_train_time"] if prev else 0.0
    report(args.tag, G, dict(gen_train_time=base + tt.elapsed, latent_hyper_time=tt.elapsed,
                             sample_time_per_model=tb.elapsed / args.n_gen,
                             sample_time_single=t1.elapsed),
           extra=dict(args=vars(args), log=log))


if __name__ == "__main__":
    main()
