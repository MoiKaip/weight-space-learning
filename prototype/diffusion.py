"""Step 4: latent DDPM.

A small MLP denoising network is trained with the standard DDPM objective to model
the distribution of 256-dim latent codes produced by the autoencoder. Because the
dataset is tiny (~300 latents), Gaussian noise augmentation is applied to the
latents each step to curb overfitting/memorization.
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CKPT_DIR, DEVICE


# ---------------------------------------------------------------------------
# Timestep embedding + denoising network
# ---------------------------------------------------------------------------
def sinusoidal_embedding(t, dim):
    """DDPM sinusoidal timestep embedding. t: [B] long -> [B, dim]."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class DenoisingMLP(nn.Module):
    def __init__(self, latent_dim=256, t_dim=128, hidden=512):
        super().__init__()
        self.t_dim = t_dim
        self.t_proj = nn.Sequential(nn.Linear(t_dim, t_dim), nn.SiLU(),
                                    nn.Linear(t_dim, t_dim))
        self.net = nn.Sequential(
            nn.Linear(latent_dim + t_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, latent_dim),
        )

    def forward(self, z, t):
        te = self.t_proj(sinusoidal_embedding(t, self.t_dim))
        return self.net(torch.cat([z, te], dim=1))


# ---------------------------------------------------------------------------
# DDPM schedule
# ---------------------------------------------------------------------------
class DDPM:
    def __init__(self, T=1000, beta1=1e-4, betaT=0.02, device=DEVICE):
        self.T = T
        self.device = device
        self.beta = torch.linspace(beta1, betaT, T, device=device)
        self.alpha = 1 - self.beta
        self.abar = torch.cumprod(self.alpha, dim=0)

    def q_sample(self, z0, t, noise):
        ab = self.abar[t][:, None]
        return ab.sqrt() * z0 + (1 - ab).sqrt() * noise

    @torch.no_grad()
    def sample(self, model, n, latent_dim, scale_z=1.0):
        """Ancestral sampling. Returns z0 samples [n, latent_dim]."""
        model.eval()
        z = torch.randn(n, latent_dim, device=self.device)
        for i in reversed(range(self.T)):
            t = torch.full((n,), i, device=self.device, dtype=torch.long)
            eps = model(z, t)
            a = self.alpha[i]; ab = self.abar[i]; beta = self.beta[i]
            mean = (z - beta / (1 - ab).sqrt() * eps) / a.sqrt()
            if i > 0:
                z = mean + beta.sqrt() * torch.randn_like(z)
            else:
                z = mean
        return z * scale_z


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(ae_ckpt, T=1000, epochs=1000, batch_size=64, lr=1e-4,
          latent_noise=0.01, tag=None, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = DEVICE
    blob = torch.load(ae_ckpt, weights_only=False)
    Z = blob["Z"].float().to(device)                 # [N, latent]
    latent_dim = Z.shape[1]
    tag = tag or blob.get("tag", "contrastive")
    # standardize latents (store stats so sampling can invert)
    zmean = Z.mean(0, keepdim=True)
    zstd = Z.std(0, keepdim=True).clamp_min(1e-8)
    Zn = (Z - zmean) / zstd
    N = Zn.shape[0]
    print(f"[diff:{tag}] latents {N}x{latent_dim}  T={T}  device={device}")

    model = DenoisingMLP(latent_dim=latent_dim).to(device)
    ddpm = DDPM(T=T, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N, device=device)
        tot = 0.0; nb = 0
        for i in range(0, N, batch_size):
            z0 = Zn[perm[i:i + batch_size]]
            if latent_noise > 0:
                z0 = z0 + latent_noise * torch.randn_like(z0)
            t = torch.randint(0, T, (z0.shape[0],), device=device)
            noise = torch.randn_like(z0)
            zt = ddpm.q_sample(z0, t, noise)
            pred = model(zt, t)
            loss = F.mse_loss(pred, noise)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item(); nb += 1
        if ep % 50 == 0 or ep == epochs - 1:
            print(f"  ep {ep:4d}  loss={tot / nb:.4f}  ({time.time() - t0:.0f}s)")

    out = CKPT_DIR / f"diffusion_{tag}.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "T": T, "latent_dim": latent_dim,
        "zmean": zmean.cpu(), "zstd": zstd.cpu(),
        "ae_ckpt": str(ae_ckpt), "tag": tag,
    }, out)
    print(f"[diff:{tag}] saved -> {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ae_ckpt", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--latent_noise", type=float, default=0.01)
    ap.add_argument("--tag", type=str, default=None)
    args = ap.parse_args()
    train(args.ae_ckpt, T=args.T, epochs=args.epochs, batch_size=args.batch_size,
          lr=args.lr, latent_noise=args.latent_noise, tag=args.tag)


if __name__ == "__main__":
    main()
