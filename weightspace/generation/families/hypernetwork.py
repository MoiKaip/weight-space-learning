"""Architecture D: zoo-primed functional hypernetwork.

A noise-conditioned transformer hypernetwork H(z), z ~ N(0, I), emits the full
token sequence of a classifier in one forward pass (no iterative sampling).
It combines the two weight-generation families in the survey (Han et al., 2026):

  Stage 1 - generative prior (zoo): Implicit Maximum Likelihood Estimation
    (IMLE). For every aligned zoo checkpoint, the nearest of K generated samples
    is pulled toward it. This teaches H the zoo's weight-space structure and,
    unlike a GAN, provably covers every mode (all 10 runs), so samples differ.
  Stage 2 - functional / hypernetwork objective (GHN, HyperGAN style): the
    generated weights are run on real training images and the classification
    loss is back-propagated through them into H, with the IMLE term kept as a
    prior so the distribution stays diverse and on the zoo manifold.

Architecture: learned (layer, neuron, chunk) query tokens -> transformer blocks
with adaLN-Zero modulation from an MLP embedding of z -> per-token linear head.
"""
from __future__ import annotations

import argparse
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from weightspace.core.mlp import teacher_finals  # G3: optional fixed teacher
from weightspace.core.mlp import aug  # G3: optional permutation augmentation (off by default)
from weightspace.core.mlp import (CKPT_DIR, DEVICE, N_TOKENS, TOKEN_DIM, Normalizer, Timer,
                    batched_forward, detokenize, eval_vectors, load_data, load_zoo,
                    seed_all)
from weightspace.core.reporting import report
from weightspace.core.transformer import Block, FinalLayer, TokenPos


class HyperNet(nn.Module):
    def __init__(self, zdim=64, d=256, depth=6, heads=8):
        super().__init__()
        self.zdim = zdim
        self.pos = TokenPos(d)
        self.base = nn.Parameter(torch.zeros(N_TOKENS, d))
        self.zmlp = nn.Sequential(nn.Linear(zdim, d), nn.SiLU(), nn.Linear(d, d))
        # z also enters additively per token so tokens differ from the start
        self.ztok = nn.Linear(zdim, d)
        self.blocks = nn.ModuleList([Block(d, heads, cond_dim=d) for _ in range(depth)])
        self.out = FinalLayer(d, TOKEN_DIM, cond_dim=d)

    def forward(self, z):
        c = self.zmlp(z)
        h = (self.pos() + self.base)[None] + self.ztok(z)[:, None]
        for b in self.blocks:
            h = b(h, c)
        return detokenize(self.out(h, c).float())  # normalized weight vectors [B, D]

    def sample(self, n, device=DEVICE):
        return self(torch.randn(n, self.zdim, device=device))


def imle_loss(G, X):
    """G generated [K, D], X real [R, D]; each real pulls its nearest sample."""
    with torch.no_grad():
        nn_idx = torch.cdist(X, G.detach()).argmin(1)
    return ((G[nn_idx] - X) ** 2).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1_steps", type=int, default=1500)
    ap.add_argument("--s2_steps", type=int, default=3000)
    ap.add_argument("--K", type=int, default=24)        # IMLE samples per step
    ap.add_argument("--R", type=int, default=16)        # real zoo samples per step
    ap.add_argument("--M", type=int, default=8)         # models per functional step
    ap.add_argument("--img_bs", type=int, default=256)
    ap.add_argument("--lam", type=float, default=0.5)   # IMLE prior weight in stage 2
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr2", type=float, default=2e-4)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--n_gen", type=int, default=100)
    ap.add_argument("--kd", type=float, default=0.0)    # weight of ensemble distillation
    ap.add_argument("--T", type=float, default=4.0)     # distillation temperature
    ap.add_argument("--div_ncl", type=float, default=0.0)   # negative-correlation diversity weight
    ap.add_argument("--div_l2", type=float, default=0.0)    # weight-space spread hinge weight
    ap.add_argument("--views", type=int, default=0)   # >0: hyper-bagging with this many bootstrap data views
    # G5: "never the same network twice" (all off by default)
    ap.add_argument("--uniq_canon", type=float, default=0.0)  # repulsion in canonical space (scale-canon + weight matching)
    ap.add_argument("--uniq_assign", type=float, default=0.0)  # pull each seed to its own convex mix of aligned originals
    ap.add_argument("--assign_temp", type=float, default=3.0)
    ap.add_argument("--uniq_fn", type=float, default=0.0)  # seed-determined labelling of off-data inputs
    ap.add_argument("--tag", default="hyper")
    args = ap.parse_args()
    seed_all(0)

    d = load_data()
    z = load_zoo()
    V = torch.cat([z["snapshots"].flatten(0, 1), z["finals"]])
    nz = Normalizer(V).to(DEVICE)
    X = nz.norm(V.to(DEVICE))

    teacher = teacher_finals(z).to(DEVICE)
    spread_target = torch.pdist(nz.norm(teacher)).median().item()   # distance between two real runs
    print(f"spread target (median normalized distance between originals): {spread_target:.1f}")
    H = HyperNet(depth=args.depth).to(DEVICE)
    if args.views > 0:
        # Hyper-bagging: each generated model is tied to one of `views` bootstrap
        # reweightings of the training set (Poisson(1) weight per image), entered
        # through a learned view embedding added to its seed.
        H.view_emb = nn.Embedding(args.views, H.zdim).to(DEVICE)
        nn.init.normal_(H.view_emb.weight, std=1.0)
        g = torch.Generator(device=DEVICE).manual_seed(1234)
        view_w = torch.poisson(torch.ones(args.views, d["xtr"].shape[0], device=DEVICE), generator=g)

    def seeds(m):
        zz = torch.randn(m, H.zdim, device=DEVICE)
        if args.views > 0:
            c = torch.randint(0, args.views, (m,), device=DEVICE)
            return zz + H.view_emb(c), c
        return zz, None
    print(f"HyperNet params {sum(p.numel() for p in H.parameters()) / 1e6:.1f}M")
    uniq = None
    if args.uniq_canon or args.uniq_assign or args.uniq_fn:
        from weightspace.generation.families.distinctness import Uniq
        uniq = Uniq(args, z, nz, d, H.zdim)
    log = []

    def val_check(tag):
        H.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            G = nz.denorm(H(seeds(32)[0]))
        a = eval_vectors(G, d["xva"], d["yva"])
        H.train()
        log.append(dict(stage=tag, val_mean=a.mean().item(), val_min=a.min().item()))
        print(f"  [{tag}] val acc of 32 samples: mean {a.mean():.4f} min {a.min():.4f}",
              flush=True)

    t_start = time.perf_counter()
    with Timer() as tt:
        # ---------------- Stage 1: IMLE on the zoo ----------------
        opt = torch.optim.AdamW(H.parameters(), lr=args.lr, weight_decay=0.0)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=max(args.s1_steps, 1),
                                                  pct_start=0.05)
        for step in range(1, args.s1_steps + 1):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                G = H.sample(args.K)
            Xb = aug(X[torch.randint(0, len(X), (args.R,), device=DEVICE)])
            loss = imle_loss(G.float(), Xb)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(H.parameters(), 1.0)
            opt.step(); sch.step()
            if step % 500 == 0:
                print(f"s1 step {step} imle {loss.item():.4f}  t={time.perf_counter() - t_start:.0f}s", flush=True)
        val_check("after_stage1")

        # ---------------- Stage 2: functional loss + IMLE prior ----------------
        opt = torch.optim.AdamW(H.parameters(), lr=args.lr2, weight_decay=0.0)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr2, total_steps=args.s2_steps,
                                                  pct_start=0.05)
        n = d["xtr"].shape[0]
        for step in range(1, args.s2_steps + 1):
            zz, cv = seeds(args.M + args.K // 2)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                Gn = H(zz)
            Gn = Gn.float()
            idx = torch.randint(0, n, (args.img_bs,), device=DEVICE)
            logits = batched_forward(nz.denorm(Gn[:args.M]), d["xtr"][idx])
            if args.views > 0:
                w = view_w[cv[:args.M]][:, idx]                      # [M, B] bootstrap weights
                cel = F.cross_entropy(logits.reshape(-1, 10), d["ytr"][idx].repeat(args.M),
                                      reduction="none").view(args.M, -1)
                ce = (cel * w).sum() / w.sum().clamp_min(1.0)
            else:
                ce = F.cross_entropy(logits.reshape(-1, 10), d["ytr"][idx].repeat(args.M))
            if args.kd > 0:
                # teacher = the zoo ensemble (mean of the 10 originals' softened probs)
                with torch.no_grad():
                    tp = (batched_forward(teacher, d["xtr"][idx]) / args.T).softmax(-1).mean(0)
                kl = F.kl_div((logits / args.T).log_softmax(-1).reshape(-1, 10),
                              tp[None].expand_as(logits).reshape(-1, 10),
                              reduction="batchmean") * args.T ** 2
                ce = (1 - args.kd) * ce + args.kd * kl
            Xb = aug(X[torch.randint(0, len(X), (args.R,), device=DEVICE)])
            prior = imle_loss(Gn, Xb)
            loss = ce + args.lam * prior
            if uniq is not None:
                uterm, uinfo = uniq.loss(zz[:args.M], Gn[:args.M], logits)
                loss = loss + uterm
            if args.div_ncl > 0:
                # negative correlation learning: reward each model for deviating from the
                # group's mean prediction (KL(p_i || p_bar)) while CE keeps each one correct
                lp = logits.log_softmax(-1)
                lbar = lp.exp().mean(0, keepdim=True).clamp_min(1e-8).log()
                ncl = (lp.exp() * (lp - lbar)).sum(-1).mean()
                loss = loss - args.div_ncl * ncl
            if args.div_l2 > 0:
                # keep generated models (normalized space) as far apart as independent runs
                pd = torch.pdist(Gn[:args.M])
                loss = loss + args.div_l2 * F.relu(spread_target - pd).mean() / spread_target
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(H.parameters(), 1.0)
            opt.step(); sch.step()
            if step % 500 == 0:
                print(f"s2 step {step} ce {ce.item():.4f} imle {prior.item():.4f}  t={time.perf_counter() - t_start:.0f}s"
                      + (f"  uniq {uinfo}" if uniq is not None else ""), flush=True)
            if step % 1000 == 0:
                val_check(f"s2_{step}")
    gen_train_time = tt.elapsed  # includes the (small) periodic val checks
    H.eval()
    torch.save(dict(model=H.state_dict(), norm=nz.state(), args=vars(args)),
               CKPT_DIR / f"gen_{args.tag}.pt")

    def sample(nm):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.cat([nz.denorm(H(seeds(min(50, nm - i))[0]).float())
                              for i in range(0, nm, 50)])

    sample(4)  # warm-up kernels
    with Timer() as t1:
        sample(1)
    with Timer() as tb:
        Gs = sample(args.n_gen)
    extra = dict(args=vars(args), log=log)
    if uniq is not None or os.environ.get("WS_UNIQ_EVAL"):
        from weightspace.generation.families.distinctness import uniqueness
        extra["uniqueness"] = uniqueness(Gs, z)
        print("uniqueness", extra["uniqueness"], flush=True)
    report(args.tag, Gs, dict(gen_train_time=gen_train_time,
                              sample_time_per_model=tb.elapsed / args.n_gen,
                              sample_time_single=t1.elapsed),
           extra=extra)


if __name__ == "__main__":
    main()
