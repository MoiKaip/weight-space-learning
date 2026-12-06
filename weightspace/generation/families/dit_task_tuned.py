"""New idea E3: functionally fine-tuned weight diffusion.

The weight DiT (C) generates diverse classifiers - as different from each other
as independently trained runs - but its samples are less accurate (0.863).
The hypernetworks are accurate but collapse to nearly one network. This tries to
get both: continue training the trained DiT with its normal diffusion loss PLUS a
task loss on its own clean-weight prediction x0_hat at low noise levels:

    x0_hat = sqrt(ab_t) x_t - sqrt(1 - ab_t) v_theta(x_t, t)        (t < t_func)
    L = L_diffusion + gamma * L_task(denorm(x0_hat))

L_task is the ensemble-distillation loss on a batch of training images. Because
the diffusion loss keeps matching the zoo distribution (all 10 runs), the model
should keep its diversity while its denoising is pulled toward weights that
classify well.

Generator training time = original DiT training + this fine-tune.
"""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

from weightspace.core.mlp import (CKPT_DIR, DEVICE, N_TOKENS, TOKEN_DIM, TOKEN_MASK, Normalizer,
                    Timer, batched_forward, detokenize, load_data, load_zoo, seed_all,
                    tokenize)
from weightspace.generation.families.dit_guided import task_loss
from weightspace.core.reporting import LOG, report
from weightspace.core.transformer import DiT, Diffusion, TokenPos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.1)
    ap.add_argument("--t_func", type=int, default=300)   # task loss only for t < t_func
    ap.add_argument("--img_bs", type=int, default=256)
    ap.add_argument("--ddim", type=int, default=100)
    ap.add_argument("--n_gen", type=int, default=100)
    ap.add_argument("--tag", default="x_dit_func")
    args = ap.parse_args()
    seed_all(0)

    d = load_data()
    z = load_zoo()
    V = torch.cat([z["snapshots"].flatten(0, 1), z["finals"]])
    ck = torch.load(CKPT_DIR / "gen_dit.pt", weights_only=False)
    nz = Normalizer(V).to(DEVICE)
    X = nz.norm(V.to(DEVICE))
    mask = TOKEN_MASK.to(DEVICE)
    teacher = z["finals"].to(DEVICE)
    a = ck["args"]
    net = DiT(N_TOKENS, TOKEN_DIM, d=a["d"], depth=a["depth"], heads=8, pos=TokenPos(a["d"])).to(DEVICE)
    net.load_state_dict(ck["model"])
    diff = Diffusion(device=DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    ema = torch.optim.swa_utils.AveragedModel(
        net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.998))
    msum = mask.sum()

    with Timer() as tt:
        for step in range(1, args.steps + 1):
            x0 = tokenize(X[torch.randint(0, len(X), (args.bs,), device=DEVICE)])
            # half the batch at random t (diffusion loss), half at low t (diff + task loss)
            t = torch.randint(0, diff.T, (args.bs,), device=DEVICE)
            t[args.bs // 2:] = torch.randint(0, args.t_func, (args.bs - args.bs // 2,), device=DEVICE)
            eps = torch.randn_like(x0) * mask
            ab = diff.ab[t].view(-1, 1, 1)
            xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = net(xt, t).float()
            tgt = ab.sqrt() * eps - (1 - ab).sqrt() * x0
            ldiff = (((v - tgt) ** 2) * mask).sum() / (msum * args.bs)
            x0_hat = (ab.sqrt() * xt - (1 - ab).sqrt() * v)[args.bs // 2:]
            idx = torch.randint(0, d["xtr"].shape[0], (args.img_bs,), device=DEVICE)
            ltask = task_loss(nz.denorm(detokenize(x0_hat)), d["xtr"][idx], d["ytr"][idx], teacher)
            loss = ldiff + args.gamma * ltask
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sch.step(); ema.update_parameters(net)
            if step % 500 == 0:
                print(f"step {step} diff {ldiff.item():.4f} task {ltask.item():.4f}", flush=True)
    net = ema.module.eval()
    torch.save(dict(model=net.state_dict(), norm=nz.state(), args=vars(args)),
               CKPT_DIR / f"gen_{args.tag}.pt")

    def sample(n):
        out = []
        for i in range(0, n, 50):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                T_ = diff.sample(net, (min(50, n - i), N_TOKENS, TOKEN_DIM),
                                 steps=args.ddim, mask=mask, device=DEVICE)
            out.append(nz.denorm(detokenize(T_.float())))
        return torch.cat(out)

    with Timer() as t1:
        sample(1)
    with Timer() as tb:
        G = sample(args.n_gen)
    base = [json.loads(l) for l in open(LOG) if json.loads(l)["name"] == "dit"][0]["timings"]["gen_train_time"]
    report(args.tag, G, dict(gen_train_time=base + tt.elapsed, finetune_time=tt.elapsed,
                             sample_time_per_model=tb.elapsed / args.n_gen,
                             sample_time_single=t1.elapsed),
           extra=dict(args=vars(args)))


if __name__ == "__main__":
    main()
