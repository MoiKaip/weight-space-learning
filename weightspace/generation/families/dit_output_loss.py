"""G3 idea: weight DiT trained on OUTPUTS only (functional denoising).

The plain weight DiT is trained to reproduce the zoo's weights (v-prediction MSE in
weight space). On the 200-model zoo it collapses: at high noise the best weight-space
guess is the average of many different solutions, and averaged weights do not work.

Here the same DiT, noise schedule and DDIM sampler are kept, but the denoiser is graded
only on what its clean estimate x0_hat DOES: the network x0_hat must give the same
outputs as the target network x0 it was noised from (per-sample distillation, KL of the
softmax at temperature T on a batch of training images). Weights that compute the same
function in a different way are not penalised. At high noise the best functional guess
is a network whose outputs average the possible targets' outputs, i.e. an ensemble,
which still classifies well.

    x_t = sqrt(ab_t) x0 + sqrt(1 - ab_t) eps,   x0_hat = split(x_t, v_theta(x_t, t))
    L = KL(f_x0(x) || f_x0_hat(x)) * T^2  [+ wlam * usual diffusion loss]

--wlam 0 (default) = outputs only. --ce > 0 mixes in cross-entropy on the true labels.
"""
from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from weightspace.core.mlp import aug
from weightspace.core.mlp import (CKPT_DIR, DEVICE, N_TOKENS, TOKEN_DIM, TOKEN_MASK, Normalizer,
                    Timer, batched_forward, detokenize, load_data, load_zoo, seed_all,
                    tokenize)
from weightspace.core.reporting import report
from weightspace.core.transformer import DiT, Diffusion, TokenPos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--img_bs", type=int, default=256)
    ap.add_argument("--temp", type=float, default=2.0)
    ap.add_argument("--ce", type=float, default=0.0)     # weight of label cross-entropy (0 = pure distillation)
    ap.add_argument("--wlam", type=float, default=0.0)   # weight of the usual weight-space loss (0 = outputs only)
    ap.add_argument("--finals_only", action="store_true")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--n_gen", type=int, default=100)
    ap.add_argument("--ddim", type=int, default=100)
    ap.add_argument("--tag", default="dit_out")
    args = ap.parse_args()
    seed_all(0)

    d = load_data()
    z = load_zoo()
    V = z["finals"] if args.finals_only else torch.cat([z["snapshots"].flatten(0, 1), z["finals"]])
    nz = Normalizer(V).to(DEVICE)
    X = nz.norm(V.to(DEVICE))
    mask = TOKEN_MASK.to(DEVICE)
    msum = mask.sum()

    model = DiT(N_TOKENS, TOKEN_DIM, d=args.d, depth=args.depth, heads=8,
                pos=TokenPos(args.d)).to(DEVICE)
    print(f"DiT params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M, "
          f"train samples {len(X)}, loss = outputs (T={args.temp}, ce={args.ce}) + {args.wlam} x weights", flush=True)
    diff = Diffusion(device=DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.ema))
    T = args.temp

    with Timer() as tt:
        for step in range(1, args.steps + 1):
            x0 = tokenize(aug(X[torch.randint(0, len(X), (args.bs,), device=DEVICE)]))
            t = torch.randint(0, diff.T, (args.bs,), device=DEVICE)
            eps = torch.randn_like(x0) * mask
            xt = diff.q_sample(x0, t, eps)
            a = diff.ab[t].view(-1, 1, 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(xt, t)
            out = out.float()
            x0_hat, _ = diff.split(xt, a, out)
            idx = torch.randint(0, d["xtr"].shape[0], (args.img_bs,), device=DEVICE)
            xb = d["xtr"][idx]
            logits = batched_forward(nz.denorm(detokenize(x0_hat)), xb)            # [bs, img_bs, 10]
            with torch.no_grad():
                tp = (batched_forward(nz.denorm(detokenize(x0)), xb) / T).softmax(-1)
            lout = F.kl_div((logits / T).log_softmax(-1).reshape(-1, 10), tp.reshape(-1, 10),
                            reduction="batchmean") * T * T
            loss = lout
            if args.ce > 0:
                loss = loss + args.ce * F.cross_entropy(logits.reshape(-1, 10), d["ytr"][idx].repeat(args.bs))
            if args.wlam > 0:
                tgt = {"v": diff.v_target(x0, t, eps), "eps": eps, "x0": x0}[diff.pred]
                loss = loss + args.wlam * (((out - tgt) ** 2) * mask).sum() / (msum * args.bs)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); ema.update_parameters(model)
            if step % 500 == 0:
                with torch.no_grad():
                    acc = (logits.argmax(-1) == d["ytr"][idx][None]).float().mean().item()
                    werr = (((x0_hat - x0) ** 2) * mask).sum().item() / (msum.item() * args.bs)
                print(f"step {step} out-loss {lout.item():.4f}  x0_hat train-acc {acc:.3f}  "
                      f"weight error (not trained) {werr:.3f}", flush=True)
    gen_train_time = tt.elapsed
    net = ema.module.eval()
    torch.save(dict(model=net.state_dict(), norm=nz.state(), args=vars(args)),
               CKPT_DIR / f"gen_{args.tag}.pt")

    def sample(n):
        res = []
        for i in range(0, n, 50):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                S_ = diff.sample(net, (min(50, n - i), N_TOKENS, TOKEN_DIM),
                                 steps=args.ddim, mask=mask, device=DEVICE)
            res.append(nz.denorm(detokenize(S_.float())))
        return torch.cat(res)

    with Timer() as t1:
        sample(1)
    with Timer() as tb:
        G = sample(args.n_gen)
    report(args.tag, G, dict(gen_train_time=gen_train_time,
                             sample_time_per_model=tb.elapsed / args.n_gen,
                             sample_time_single=t1.elapsed),
           extra=vars(args))


if __name__ == "__main__":
    main()
