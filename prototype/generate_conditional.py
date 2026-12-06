"""Step 5a (conditional): CFG generation sweep.

Samples accuracy-conditioned latents at target accuracy = max (normalized 1.0)
across several guidance weights, decodes + evaluates each batch, prints a sweep
table, and saves the best-guidance batch as results/generated_<tag>.pt (tag ends
in _cond) for the comparison script.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from autoencoder import ContrastiveAutoencoder
from conditional_diffusion import ConditionalDenoisingMLP, sample_cfg
from config import DEVICE, RESULTS_DIR
from diffusion import DDPM
from generate import _test_set, eval_weight_vector


@torch.no_grad()
def generate(diff_ckpt, n=100, target=1.0, guidances=(0.0, 1.5, 3.0, 5.0), seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    device = DEVICE
    dblob = torch.load(diff_ckpt, weights_only=False)
    tag = dblob["tag"]
    ablob = torch.load(dblob["ae_ckpt"], weights_only=False)

    ae = ContrastiveAutoencoder(input_dim=ablob["mean"].shape[1],
                                latent=ablob["latent"]).to(device)
    ae.load_state_dict(ablob["state_dict"]); ae.eval()
    w_mean = ablob["mean"].to(device); w_std = ablob["std"].to(device)

    dn = ConditionalDenoisingMLP(latent_dim=dblob["latent_dim"]).to(device)
    dn.load_state_dict(dblob["state_dict"]); dn.eval()
    ddpm = DDPM(T=dblob["T"], device=device)
    zmean = dblob["zmean"].to(device); zstd = dblob["zstd"].to(device)

    X, y = _test_set(device)
    best = None
    print(f"[cgen:{tag}] target_c={target}  guidance sweep:")
    for w in guidances:
        zn = sample_cfg(dn, ddpm, n, dblob["latent_dim"], target_c=target,
                        guidance=w, device=device)
        z = zn * zstd + zmean
        W_gen = (ae.decode(z) * w_std + w_mean).cpu()
        accs, wrongs = [], []
        for i in range(n):
            a, wm = eval_weight_vector(W_gen[i].to(device), X, y, device)
            accs.append(a); wrongs.append(wm)
        accs = np.array(accs)
        print(f"  w={w:>4}: mean={accs.mean():.4f} med={np.median(accs):.4f} "
              f"max={accs.max():.4f} >0.75:{(accs > 0.75).sum():3d} "
              f">0.80:{(accs > 0.80).sum():3d}")
        if best is None or accs.mean() > best[1]:
            best = (w, accs.mean(), W_gen, accs, np.stack(wrongs))

    w, _, W_gen, accs, wrongs = best
    out = RESULTS_DIR / f"generated_{tag}.pt"
    torch.save({"W_gen": W_gen, "acc": accs, "wrong": wrongs, "tag": tag,
                "guidance": w, "target": target, "diff_ckpt": str(diff_ckpt)}, out)
    print(f"[cgen:{tag}] best guidance w={w} (mean {accs.mean():.4f}) -> {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diff_ckpt", type=str, required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--target", type=float, default=1.0)
    ap.add_argument("--guidances", type=float, nargs="+",
                    default=[0.0, 1.5, 3.0, 5.0])
    args = ap.parse_args()
    generate(args.diff_ckpt, n=args.n, target=args.target,
             guidances=tuple(args.guidances))


if __name__ == "__main__":
    main()
