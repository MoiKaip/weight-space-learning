"""New idea E5: generate, then fine-tune all samples together for a few steps.

compare.py showed that a single generated model fine-tuned for well under a
second reaches the bar, against 9.1 s for training from scratch. The DiT's
samples are genuinely different networks (as spread out as independent runs)
but only 0.863 accurate on their own. This takes N samples from an existing
generator's saved output (OUT_DIR/gen_<base>.pt) and fine-tunes all N at once
as one [N, D] tensor: one shared image batch per step, plain cross-entropy (the
same loss the originals were trained with), Adam + cosine.

Time per model = the base generator's sampling time + (fine-tune time / N).
Generator training time = the base generator's training time.
The question is whether accuracy reaches the bar while diversity survives.
"""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

from weightspace.core.mlp import DEVICE, OUT_DIR, Timer, batched_forward, load_data, seed_all
from weightspace.core.reporting import LOG, report


def indep_forward(V, X):
    """V [B, D] weights, X [B, N, 784] a separate input batch per model -> [B, N, 10]."""
    from weightspace.core.mlp import unpack
    p = unpack(V)
    h = F.relu(torch.einsum("bnd,bhd->bnh", X, p["W1"]) + p["b1"][:, None])
    h = F.relu(torch.einsum("bnd,bhd->bnh", h, p["W2"]) + p["b2"][:, None])
    return torch.einsum("bnd,bhd->bnh", h, p["W3"]) + p["b3"][:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="dit")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--indep", action="store_true")   # each model gets its own image batch
    ap.add_argument("--tag", default="x_ft_dit")
    args = ap.parse_args()
    seed_all(0)

    d = load_data()
    if args.base == "random":
        # control: ordinary PyTorch initializations put through the same fine-tune
        from weightspace.core.mlp import MLP, eval_vectors, model_to_vec
        V0 = torch.stack([model_to_vec(MLP()) for _ in range(100)])
        g = dict(V=V0, test_acc=eval_vectors(V0.to(DEVICE), d["xte"], d["yte"]))
        base = dict(timings=dict(gen_train_time=0.0, sample_time_per_model=0.0, sample_time_single=0.0))
    else:
        g = torch.load(OUT_DIR / f"gen_{args.base}.pt", weights_only=False)
        base = [json.loads(l) for l in open(LOG) if json.loads(l)["name"] == args.base][0]
    W = g["V"].to(DEVICE).float().clone().requires_grad_(True)
    N = W.shape[0]
    opt = torch.optim.Adam([W], lr=args.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    n = d["xtr"].shape[0]
    with Timer() as tt:
        for step in range(args.steps):
            if args.indep:
                # independent batches per model, like N separate training runs
                idx = torch.randint(0, n, (N, args.bs), device=DEVICE)
                logits = indep_forward(W, d["xtr"][idx])
                loss = F.cross_entropy(logits.reshape(-1, 10), d["ytr"][idx].reshape(-1)) * N
            else:
                idx = torch.randint(0, n, (args.bs,), device=DEVICE)
                logits = batched_forward(W, d["xtr"][idx])
                # sum over models so each model gets the same per-model gradient scale
                loss = F.cross_entropy(logits.reshape(-1, 10), d["ytr"][idx].repeat(N)) * N
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
    t_ft = tt.elapsed
    bt = base["timings"]
    report(args.tag, W.detach(), dict(
        gen_train_time=bt["gen_train_time"],
        sample_time_per_model=bt["sample_time_per_model"] + t_ft / N,
        sample_time_single=bt["sample_time_single"] + t_ft,
        finetune_time_total=t_ft, finetune_steps=args.steps),
        extra=dict(args=vars(args), base_test_mean=g["test_acc"].mean().item(),
                   base_diversity=base.get("diversity")))


if __name__ == "__main__":
    main()
