"""Step 4b: accuracy-conditioned latent DDPM with classifier-free guidance (CFG).

Same latent DDPM as diffusion.py, but the denoiser is conditioned on the target
model's test accuracy. Training uses CFG dropout: with probability p_uncond the
condition is replaced by a learned null embedding, so the one network learns both
the conditional score eps(z,t,c) and the unconditional score eps(z,t,null).

At sampling time we push toward a target accuracy with guidance weight w:
    eps = eps_uncond + w * (eps_cond - eps_uncond)

This lets us *request* high-accuracy models instead of sampling the whole
(mediocre) marginal, which is the failure mode seen in the unconditional run.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CKPT_DIR, DEVICE
from diffusion import DDPM, sinusoidal_embedding


class ConditionalDenoisingMLP(nn.Module):
    def __init__(self, latent_dim=256, t_dim=128, cond_dim=128, hidden=512):
        super().__init__()
        self.t_dim = t_dim
        self.t_proj = nn.Sequential(nn.Linear(t_dim, t_dim), nn.SiLU(),
                                    nn.Linear(t_dim, t_dim))
        # accuracy (a single scalar) -> embedding
        self.c_proj = nn.Sequential(nn.Linear(1, cond_dim), nn.SiLU(),
                                    nn.Linear(cond_dim, cond_dim))
        # learned null embedding used when the condition is dropped
        self.null = nn.Parameter(torch.zeros(cond_dim))
        self.net = nn.Sequential(
            nn.Linear(latent_dim + t_dim + cond_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, latent_dim),
        )

    def forward(self, z, t, c, drop=None):
        """z:[B,L]  t:[B] long  c:[B,1] float accuracy  drop:[B] bool (use null)."""
        te = self.t_proj(sinusoidal_embedding(t, self.t_dim))
        ce = self.c_proj(c)
        if drop is not None:
            ce = torch.where(drop[:, None], self.null[None].expand_as(ce), ce)
        return self.net(torch.cat([z, te, ce], dim=1))


@torch.no_grad()
def sample_cfg(model, ddpm, n, latent_dim, target_c, guidance=2.0, device=DEVICE):
    """Classifier-free guided sampling toward normalized target accuracy target_c."""
    model.eval()
    z = torch.randn(n, latent_dim, device=device)
    c = torch.full((n, 1), float(target_c), device=device)
    no_drop = torch.zeros(n, dtype=torch.bool, device=device)
    yes_drop = torch.ones(n, dtype=torch.bool, device=device)
    for i in reversed(range(ddpm.T)):
        t = torch.full((n,), i, device=device, dtype=torch.long)
        eps_c = model(z, t, c, no_drop)
        eps_u = model(z, t, c, yes_drop)
        eps = eps_u + guidance * (eps_c - eps_u)
        a = ddpm.alpha[i]; ab = ddpm.abar[i]; beta = ddpm.beta[i]
        mean = (z - beta / (1 - ab).sqrt() * eps) / a.sqrt()
        z = mean + (beta.sqrt() * torch.randn_like(z) if i > 0 else 0.0)
    return z


def train(ae_ckpt, T=1000, epochs=1000, batch_size=64, lr=1e-4,
          latent_noise=0.01, p_uncond=0.15, tag=None, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    device = DEVICE
    blob = torch.load(ae_ckpt, weights_only=False)
    Z = blob["Z"].float().to(device)
    acc = torch.as_tensor(np.asarray(blob["test_acc"], dtype=np.float32),
                          device=device)
    latent_dim = Z.shape[1]
    tag = (tag or blob.get("tag", "contrastive")) + "_cond"

    zmean = Z.mean(0, keepdim=True); zstd = Z.std(0, keepdim=True).clamp_min(1e-8)
    Zn = (Z - zmean) / zstd
    # normalize accuracy condition to ~[0,1] via its own range (store for sampling)
    amin, amax = float(acc.min()), float(acc.max())
    cn = (acc - amin) / (amax - amin + 1e-8)           # [N] in [0,1]
    N = Zn.shape[0]
    print(f"[cdiff:{tag}] latents {N}x{latent_dim}  acc[{amin:.3f},{amax:.3f}] "
          f"p_uncond={p_uncond}  device={device}")

    model = ConditionalDenoisingMLP(latent_dim=latent_dim).to(device)
    ddpm = DDPM(T=T, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N, device=device)
        tot = 0.0; nb = 0
        for i in range(0, N, batch_size):
            idx = perm[i:i + batch_size]
            z0 = Zn[idx]
            c = cn[idx][:, None]
            if latent_noise > 0:
                z0 = z0 + latent_noise * torch.randn_like(z0)
            drop = (torch.rand(z0.shape[0], device=device) < p_uncond)
            t = torch.randint(0, T, (z0.shape[0],), device=device)
            noise = torch.randn_like(z0)
            zt = ddpm.q_sample(z0, t, noise)
            pred = model(zt, t, c, drop)
            loss = F.mse_loss(pred, noise)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        if ep % 100 == 0 or ep == epochs - 1:
            print(f"  ep {ep:4d}  loss={tot / nb:.4f}  ({time.time() - t0:.0f}s)")

    out = CKPT_DIR / f"diffusion_{tag}.pt"
    torch.save({
        "state_dict": model.state_dict(), "T": T, "latent_dim": latent_dim,
        "zmean": zmean.cpu(), "zstd": zstd.cpu(),
        "acc_min": amin, "acc_max": amax,
        "ae_ckpt": str(ae_ckpt), "tag": tag, "conditional": True,
    }, out)
    print(f"[cdiff:{tag}] saved -> {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ae_ckpt", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--p_uncond", type=float, default=0.15)
    ap.add_argument("--tag", type=str, default=None)
    args = ap.parse_args()
    train(args.ae_ckpt, T=args.T, epochs=args.epochs, batch_size=args.batch_size,
          lr=args.lr, p_uncond=args.p_uncond, tag=args.tag)


if __name__ == "__main__":
    main()
