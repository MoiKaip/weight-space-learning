"""Control: is it the generator, or the distillation?

The hypernetwork is trained with (1-kd)*CE + kd*KL to the averaged predictions of the 10
originals (T=4). Here 100 ordinary networks are trained from scratch with exactly that loss
(batched, the zoo recipe otherwise: Adam 1e-3, cosine, batch 128), at 3k steps and the full
schedule. If they match the hypernetwork, the gain over the bar comes from distillation,
not from generating weights.
"""
from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from weightspace.core.datasets import DEVICE, Timer, forward, init_vectors, load, report, steps_of, zoo


def train_kd(V, d, teacher, steps, kd=0.7, T=4.0, seed=0, chunk=50):
    k, X, Y = d["k"], d["xtr"], d["ytr"]
    outs, total = [], 0.0
    for c in range(0, len(V), chunk):
        P = V[c:c + chunk].clone().to(DEVICE).requires_grad_(True)
        opt = torch.optim.Adam([P], lr=1e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        g = torch.Generator(device=DEVICE).manual_seed(seed + c)
        with Timer() as t:
            for _ in range(steps):
                idx = torch.randint(0, len(X), (P.shape[0], 128), device=DEVICE, generator=g)
                x = X[idx]
                lg = forward(P, x, k)
                with torch.no_grad():
                    tp = (forward(teacher, x.reshape(-1, x.shape[-1]), k) / T).softmax(-1).mean(0).view(*x.shape[:2], k)
                ce = F.cross_entropy(lg.reshape(-1, k), Y[idx].reshape(-1))
                kl = F.kl_div((lg / T).log_softmax(-1).reshape(-1, k), tp.reshape(-1, k), reduction="batchmean") * T * T
                loss = ((1 - kd) * ce + kd * kl) * P.shape[0]
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
        total += t.elapsed
        outs.append(P.detach().cpu())
    return torch.cat(outs), total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    a = ap.parse_args()
    d = load(a.ds)
    teacher = zoo(a.ds)["finals"].to(DEVICE).float()
    for steps in (steps_of(3000), d["steps_full"]):
        V, t = train_kd(init_vectors(100, d["k"], 800 + steps), d, teacher, steps, seed=800 + steps)
        name = f"scratch_kd_{'full' if steps == d['steps_full'] else steps}"
        report(a.ds, name, V, dict(gen_train_time=0.0, sample_time_per_model=t / 100, sample_time_single=t / 100), "baseline",
               config=dict(steps=steps, lr=1e-3, kd=0.7, T=4.0),
               note=f"control: 100 networks trained from scratch with the hypernetwork's loss (0.3 CE + 0.7 distillation from the 10 originals), {steps} steps")


if __name__ == "__main__":
    main()
