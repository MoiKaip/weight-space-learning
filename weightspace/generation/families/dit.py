"""Architecture C: NNiT-style weight-space Diffusion Transformer.

Following NNiT (Kim et al., 2026) and SANE's tokenization, the aligned
(Git Re-Basin) weights are cut into neuron-chunk tokens with a (layer, neuron,
chunk) position, and a DiT with adaLN-Zero timestep conditioning denoises the
token sequence directly in weight space (no autoencoder, so no reconstruction
ceiling). Cosine schedule, v-prediction, DDIM sampling.

Training data: the aligned zoo's trajectory snapshots + final weights,
standardized per parameter tensor.
"""
from __future__ import annotations

import argparse

import torch

from weightspace.core.mlp import aug  # G3: optional permutation augmentation (off by default)
from weightspace.core.mlp import (CKPT_DIR, DEVICE, N_TOKENS, TOKEN_DIM, TOKEN_MASK, Normalizer,
                    Timer, detokenize, eval_vectors, load_data, load_zoo, seed_all,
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
    ap.add_argument("--n_gen", type=int, default=100)
    ap.add_argument("--ddim", type=int, default=100)
    ap.add_argument("--tag", default="dit")
    args = ap.parse_args()
    seed_all(0)

    z = load_zoo()
    V = torch.cat([z["snapshots"].flatten(0, 1), z["finals"]])  # [~1960, D]
    nz = Normalizer(V).to(DEVICE)
    X = nz.norm(V.to(DEVICE))
    mask = TOKEN_MASK.to(DEVICE)

    model = DiT(N_TOKENS, TOKEN_DIM, d=args.d, depth=args.depth, heads=8,
                pos=TokenPos(args.d)).to(DEVICE)
    print(f"DiT params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M, "
          f"train samples {len(X)}")
    diff = Diffusion(device=DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps,
                                                pct_start=0.05)
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))

    with Timer() as tt:
        for step in range(1, args.steps + 1):
            idx = torch.randint(0, len(X), (args.bs,), device=DEVICE)
            x0 = tokenize(aug(X[idx]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = diff.loss(model, x0, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); ema.update_parameters(model)
            if step % 1000 == 0:
                print(f"step {step} loss {loss.item():.4f}", flush=True)
    gen_train_time = tt.elapsed
    net = ema.module.eval()
    torch.save(dict(model=net.state_dict(), norm=nz.state(), args=vars(args)),
               CKPT_DIR / f"gen_{args.tag}.pt")

    def sample(n):
        out = []
        for i in range(0, n, 50):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                T = diff.sample(net, (min(50, n - i), N_TOKENS, TOKEN_DIM),
                                steps=args.ddim, mask=mask, device=DEVICE)
            out.append(nz.denorm(detokenize(T.float())))
        return torch.cat(out)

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
