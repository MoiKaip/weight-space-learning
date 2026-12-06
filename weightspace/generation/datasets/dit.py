"""Generator C (weight DiT) for any dataset, plus the routes that worked in G1:

  dit            plain DDIM sampling (100 steps)
  dit_g01        task-loss guidance at scale 0.1 during the last 60% of sampling + 30 refinement steps
  dit_ft1000     plain samples + 1,000 fine-tuning steps (lr 3e-4, own minibatches per model)
  dit_g01_ft1000 / dit_g01_ft3000   guided samples + 1,000 / 3,000 fine-tuning steps
"""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F

from weightspace.core.datasets import (steps_of, CK, DEVICE, Normalizer, Pos, Timer, detokenize, forward, load, positions, report, token_mask,
                tokenize, train_batched, zoo)
from weightspace.core.transformer import DiT, Diffusion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--ddim", type=int, default=100)
    ap.add_argument("--n_gen", type=int, default=100)
    ap.add_argument("--scale", type=float, default=0.1)
    a = ap.parse_args()
    torch.manual_seed(0)
    say = lambda s: print(s, flush=True)
    d = load(a.ds)
    k = d["k"]
    z = zoo(a.ds)
    V = torch.cat([z["snapshots"].flatten(0, 1).float(), z["finals"].float()])
    nz = Normalizer(V, k)
    X = nz.norm(V)
    del V
    mask = token_mask(k).to(DEVICE)
    n_tok = len(positions(k)[0])
    net = DiT(n_tok, 256, d=a.d, depth=a.depth, heads=8, pos=Pos(k, a.d)).to(DEVICE)
    diff = Diffusion(device=DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.0)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    say(f"[{a.ds}] DiT params {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M, {len(X)} training checkpoints, {n_tok} tokens")
    t0 = time.perf_counter()
    with Timer() as tt:
        for step in range(1, a.steps + 1):
            x0 = tokenize(X[torch.randint(0, len(X), (a.bs,), device=DEVICE)], k)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                loss = diff.loss(net, x0, mask)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sch.step(); ema.update_parameters(net)
            if step % 1000 == 0:
                say(f"step {step} loss {loss.item():.4f}  t={time.perf_counter() - t0:.0f}s")
    gen_time = tt.elapsed
    net = ema.module.eval()
    torch.save(dict(model=net.state_dict(), norm=nz.state(), args=vars(a), k=k), CK / f"gen_dit_{a.ds}.pt")
    teacher = z["finals"].to(DEVICE).float()

    def task_loss(W, x, y, T=4.0, kd=0.7):
        lg = forward(W, x, k)
        ce = F.cross_entropy(lg.reshape(-1, k), y.repeat(W.shape[0]))
        with torch.no_grad():
            tp = (forward(teacher, x, k) / T).softmax(-1).mean(0)
        kl = F.kl_div((lg / T).log_softmax(-1).reshape(-1, k), tp[None].expand_as(lg).reshape(-1, k), reduction="batchmean") * T * T
        return (1 - kd) * ce + kd * kl

    def guide(x0, scale):
        x0 = x0.detach().float().requires_grad_(True)
        idx = torch.randint(0, len(d["xtr"]), (512,), device=DEVICE)
        g, = torch.autograd.grad(task_loss(nz.denorm(detokenize(x0, k)), d["xtr"][idx], d["ytr"][idx]), x0)
        g = g * mask
        g = g / (g.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-8) * mask.sum().sqrt()
        return (x0 - scale * 0.01 * g).detach()

    def sample(n, scale=0.0, start=0.6, refine=30):
        x = torch.randn(n, n_tok, 256, device=DEVICE) * mask
        ts = torch.linspace(diff.T - 1, 0, a.ddim, device=DEVICE).long()
        for i, t in enumerate(ts):
            ab = diff.ab[t]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                v = net(x, t.repeat(n)).float()
            x0 = ab.sqrt() * x - (1 - ab).sqrt() * v
            eps = (1 - ab).sqrt() * x + ab.sqrt() * v
            if scale and t < start * diff.T:
                x0 = guide(x0, scale)
            if i == len(ts) - 1:
                x = x0
                break
            an = diff.ab[ts[i + 1]]
            x = (an.sqrt() * x0 + (1 - an).sqrt() * eps) * mask
        if scale:
            for _ in range(refine):
                x = guide(x, scale)
        return nz.denorm(detokenize(x, k)).detach()

    out = {}
    for tag, scale in (("dit", 0.0), ("dit_g01", a.scale)):
        with Timer() as t1:
            sample(1, scale)
        with Timer() as tb:
            G = torch.cat([sample(50, scale) for _ in range(a.n_gen // 50)])
        tim = dict(gen_train_time=gen_time, sample_time_per_model=tb.elapsed / len(G), sample_time_single=t1.elapsed)
        report(a.ds, tag, G, tim, "dit" if not scale else "dit+guidance", config=dict(vars(a), scale=scale),
               note="weight DiT, plain DDIM" if not scale else f"weight DiT with task guidance, scale {scale}",
               extra=dict(generator=f"gen_dit_{a.ds}.pt"))
        out[tag] = (G, tim)
    for base, steps in (("dit", 1000), ("dit_g01", 1000), ("dit_g01", 3000)):
        steps_run = steps_of(steps)
        G, tim = out[base]
        V, t, _, _ = train_batched(G, d, steps_run, lr=3e-4, seed=600 + steps)
        report(a.ds, f"{base}_ft{steps}", V,
               dict(gen_train_time=gen_time, sample_time_per_model=tim["sample_time_per_model"] + t / len(G),
                    sample_time_single=tim["sample_time_single"] + t / len(G), finetune_steps=steps),
               "dit+finetune", config=dict(base=base, steps=steps, lr=3e-4),
               note=f"{base} samples + {steps} steps of batched fine-tuning (own minibatches per model)",
               extra=dict(generator=f"gen_dit_{a.ds}.pt", base=base))


if __name__ == "__main__":
    main()
