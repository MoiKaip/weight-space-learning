"""Step 3: contrastive autoencoder on weight space.

The autoencoder compresses a (normalized, aligned) 111k-dim weight vector to a
256-dim latent. Training combines:

  L = alpha * L_reconstruction + (1 - alpha) * L_contrastive

L_reconstruction : MSE between decoded weights and the clean weights (the inputs
                   are noise-augmented "views", so this is a denoising objective).
L_contrastive    : SimCLR NT-Xent. Two Gaussian-noise views of the same model are
                   a positive pair; all other models in the batch are negatives.
                   Contrastive loss is computed on a projection head, not on z.

Setting alpha = 1.0 disables the contrastive term, giving the reconstruction-only
("p-diff style") baseline used in the ablation.

Architecture is deliberately sized for a 6 GB GPU: the 111k<->1024 outer layers
dominate memory (~228M params, ~3.7 GB with Adam). The spec's 4096 width would
need ~11 GB and does not fit.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CKPT_DIR, DEVICE, ZOO_ALIGNED
from model import WEIGHT_DIM


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class ContrastiveAutoencoder(nn.Module):
    def __init__(self, input_dim=WEIGHT_DIM, hidden=(1024, 512), latent=256,
                 proj_dim=128):
        super().__init__()
        self.latent_dim = latent
        h1, h2 = hidden
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h1), nn.LayerNorm(h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.LayerNorm(h2), nn.ReLU(),
            nn.Linear(h2, latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, h2), nn.LayerNorm(h2), nn.ReLU(),
            nn.Linear(h2, h1), nn.LayerNorm(h1), nn.ReLU(),
            nn.Linear(h1, input_dim),
        )
        # SimCLR projection head (used only for the contrastive loss)
        self.proj = nn.Sequential(
            nn.Linear(latent, latent), nn.ReLU(), nn.Linear(latent, proj_dim),
        )

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z


# ---------------------------------------------------------------------------
# NT-Xent contrastive loss (SimCLR)
# ---------------------------------------------------------------------------
def nt_xent(p1, p2, temperature=0.5):
    """Normalized temperature-scaled cross-entropy for a batch of positive pairs.

    p1, p2: [B, d] projections of the two views. Positives are (p1[i], p2[i]).
    """
    B = p1.shape[0]
    z = torch.cat([p1, p2], dim=0)            # [2B, d]
    z = F.normalize(z, dim=1)
    sim = (z @ z.T) / temperature             # [2B, 2B]
    # mask self-similarity
    self_mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
    sim.masked_fill_(self_mask, float("-inf"))
    # positive index: i <-> i+B (and i+B <-> i)
    targets = torch.arange(2 * B, device=z.device)
    targets = (targets + B) % (2 * B)
    return F.cross_entropy(sim, targets)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(alpha=0.5, latent=256, epochs=200, batch_size=64, lr=1e-3,
          noise_std=0.1, temperature=0.5, tag="contrastive", seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = DEVICE

    blob = torch.load(ZOO_ALIGNED, weights_only=False)
    W = blob["weights_aligned"].float()                      # [N, D]
    # Per-dimension standardization across the zoo (store for inverse later).
    mean = W.mean(0, keepdim=True)
    std = W.std(0, keepdim=True).clamp_min(1e-8)
    Wn = ((W - mean) / std).to(device)                       # normalized inputs
    N, D = Wn.shape
    print(f"[{tag}] zoo {N}x{D}  alpha={alpha}  latent={latent}  "
          f"noise_std={noise_std}  device={device}")

    model = ContrastiveAutoencoder(input_dim=D, latent=latent).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    use_contrastive = alpha < 1.0

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N, device=device)
        rec_tot = con_tot = 0.0
        nb = 0
        for i in range(0, N, batch_size):
            idx = perm[i:i + batch_size]
            x = Wn[idx]
            if x.shape[0] < 4:        # skip tiny trailing batch (NT-Xent needs negs)
                continue
            # two noise-augmented views
            x1 = x + noise_std * torch.randn_like(x)
            x2 = x + noise_std * torch.randn_like(x)
            xh1, z1 = model(x1)
            xh2, z2 = model(x2)
            # denoising reconstruction toward the CLEAN target
            rec = F.mse_loss(xh1, x) + F.mse_loss(xh2, x)
            if use_contrastive:
                con = nt_xent(model.proj(z1), model.proj(z2), temperature)
                loss = alpha * rec + (1 - alpha) * con
            else:
                con = torch.zeros((), device=device)
                loss = rec
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            rec_tot += rec.item(); con_tot += con.item(); nb += 1
        if ep % 10 == 0 or ep == epochs - 1:
            # latent collapse diagnostic: std of z across the zoo
            with torch.no_grad():
                model.eval()
                zc = model.encode(Wn)
                zstd = zc.std(0).mean().item()
            print(f"  ep {ep:3d}  rec={rec_tot / nb:.4f}  con={con_tot / nb:.4f}  "
                  f"z_std={zstd:.4f}  ({time.time() - t0:.0f}s)")

    # Extract clean latent codes for the whole zoo (input to diffusion).
    model.eval()
    with torch.no_grad():
        Z = model.encode(Wn).cpu()
        # reconstruction quality in RAW weight space (undo normalization)
        Xhat = model.decode(model.encode(Wn)).cpu()
        W_rec = Xhat * std + mean
        rec_mse_raw = (W_rec - W).pow(2).mean().item()

    out = CKPT_DIR / f"autoencoder_{tag}.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "mean": mean, "std": std,
        "latent": latent, "alpha": alpha, "tag": tag,
        "noise_std": noise_std, "temperature": temperature,
        "Z": Z,                                   # [N, latent] clean codes
        "test_acc": blob["test_acc"],
        "lr": blob["lr"], "seed": blob["seed"],
        "ref_idx": blob["ref_idx"],
        "rec_mse_raw": rec_mse_raw,
    }, out)
    print(f"[{tag}] raw-weight recon MSE = {rec_mse_raw:.6e}")
    print(f"[{tag}] latent std (mean over dims) = {Z.std(0).mean().item():.4f}")
    print(f"[{tag}] saved -> {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--latent", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--noise_std", type=float, default=0.1)
    ap.add_argument("--tag", type=str, default="contrastive")
    args = ap.parse_args()
    train(alpha=args.alpha, latent=args.latent, epochs=args.epochs,
          batch_size=args.batch_size, lr=args.lr, noise_std=args.noise_std,
          tag=args.tag)


if __name__ == "__main__":
    main()
