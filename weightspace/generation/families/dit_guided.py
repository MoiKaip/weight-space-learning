"""New idea E1: task-loss guided diffusion sampling.

Reuses the trained weight DiT (architecture C, checkpoint gen_dit.pt) unchanged.
During DDIM sampling, at every step the predicted clean weights x0 are decoded
into real classifiers and scored on a small batch of *training* images with the
ensemble-distillation loss (hard labels + soft predictions of the 10 originals).
The gradient of that loss w.r.t. the prediction nudges x0 before the next DDIM
update - "reward / classifier guidance" where the classifier is the generated
network itself. After the diffusion steps, a few extra guided refinements are
applied at t=0.

Cost per model = DiT sampling + guidance gradients (counted in sample time).
Generator training time = the DiT's original training time (nothing retrained).
"""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

from weightspace.core.mlp import teacher_finals  # G3: optional fixed teacher
from weightspace.core.mlp import (CKPT_DIR, DEVICE, N_TOKENS, TOKEN_DIM, TOKEN_MASK, Normalizer,
                    Timer, batched_forward, detokenize, load_data, load_zoo, seed_all,
                    tokenize)
from weightspace.core.reporting import LOG, report
from weightspace.core.transformer import DiT, Diffusion, TokenPos


def task_loss(Vraw, x, y, teacher, T=4.0, kd=0.7):
    logits = batched_forward(Vraw, x)                      # [B, N, 10]
    ce = F.cross_entropy(logits.reshape(-1, 10), y.repeat(Vraw.shape[0]))
    with torch.no_grad():
        tp = (batched_forward(teacher, x) / T).softmax(-1).mean(0)
    kl = F.kl_div((logits / T).log_softmax(-1).reshape(-1, 10),
                  tp[None].expand_as(logits).reshape(-1, 10), reduction="batchmean") * T * T
    return (1 - kd) * ce + kd * kl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ddim", type=int, default=100)
    ap.add_argument("--scale", type=float, default=0.5)   # guidance step size (normalized units)
    ap.add_argument("--start", type=float, default=0.6)   # guide only for t < start*T
    ap.add_argument("--refine", type=int, default=30)     # guided steps at t=0
    ap.add_argument("--img_bs", type=int, default=512)
    ap.add_argument("--n_gen", type=int, default=100)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--ckpt", default="gen_dit.pt")      # which trained DiT to sample from
    ap.add_argument("--base_run", default="dit")         # its log entry (for generator training time)
    ap.add_argument("--tag", default="x_dit_guided")
    args = ap.parse_args()
    seed_all(0)

    d = load_data()
    z = load_zoo()
    ck = torch.load(CKPT_DIR / args.ckpt, weights_only=False)
    nz = Normalizer(torch.zeros(2, 1)); nz.mu, nz.sd = ck["norm"]["mu"].to(DEVICE), ck["norm"]["sd"].to(DEVICE)
    a = ck["args"]
    a = dict(d=a.get("d", 256), depth=a.get("depth", 6))
    net = DiT(N_TOKENS, TOKEN_DIM, d=a["d"], depth=a["depth"], heads=8, pos=TokenPos(a["d"])).to(DEVICE)
    net.load_state_dict(ck["model"]); net.eval()
    diff = Diffusion(device=DEVICE)
    mask = TOKEN_MASK.to(DEVICE)
    teacher = teacher_finals(z).to(DEVICE)

    def guide(x0):
        """One guidance step on predicted clean tokens x0 [B, N, Td]."""
        x0 = x0.detach().float().requires_grad_(True)
        idx = torch.randint(0, d["xtr"].shape[0], (args.img_bs,), device=DEVICE)
        loss = task_loss(nz.denorm(detokenize(x0)), d["xtr"][idx], d["ytr"][idx], teacher)
        g, = torch.autograd.grad(loss, x0)
        g = g * mask
        g = g / (g.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-8) * (mask.sum().sqrt())
        return (x0 - args.scale * 0.01 * g).detach()

    def sample(n):
        x = torch.randn(n, N_TOKENS, TOKEN_DIM, device=DEVICE) * mask
        ts = torch.linspace(diff.T - 1, 0, args.ddim, device=DEVICE).long()
        for i, t in enumerate(ts):
            ab = diff.ab[t]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                v = net(x, t.repeat(n)).float()
            x0, eps = diff.split(x, ab, v)
            if t < args.start * diff.T:
                x0 = guide(x0)
            if i == len(ts) - 1:
                x = x0
                break
            an = diff.ab[ts[i + 1]]
            x = (an.sqrt() * x0 + (1 - an).sqrt() * eps) * mask
        for _ in range(args.refine):
            x = guide(x)
        return nz.denorm(detokenize(x))

    with Timer() as t1:
        sample(1)
    with Timer() as tb:
        G = torch.cat([sample(min(args.chunk, args.n_gen - i))
                       for i in range(0, args.n_gen, args.chunk)])
    prev = [json.loads(l) for l in open(LOG) if json.loads(l)["name"] == args.base_run]
    base = prev[0]["timings"]["gen_train_time"]
    report(args.tag, G, dict(gen_train_time=base, sample_time_per_model=tb.elapsed / args.n_gen,
                             sample_time_single=t1.elapsed),
           extra=dict(args=vars(args), note="reuses gen_dit.pt; gen_train_time = DiT training"))


if __name__ == "__main__":
    main()
