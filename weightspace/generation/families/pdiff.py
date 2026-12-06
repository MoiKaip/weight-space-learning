"""Architecture A: p-diff (Wang et al., 2024) - parameter autoencoder + latent
diffusion.

* Data: trajectory checkpoints saved during the last epochs of training
  (p-diff's data collection), here from all 10 aligned runs.
* Autoencoder: the flat (standardized) parameter vector is treated as a 1-D
  signal; 4 strided Conv1d layers (InstanceNorm + LeakyReLU) compress
  110,592 -> latent [8 x 432]; a mirrored ConvTranspose1d decoder reconstructs.
  Gaussian noise is added to both input parameters and latents during training
  (p-diff's key augmentation; sigma_in ~ 0.001 in raw-parameter units,
  sigma_z = 0.1).
* Latent diffusion: a DiT over the 432 latent positions (each an 8-dim token),
  v-prediction, cosine schedule, DDIM sampling (p-diff uses a 1-D conv denoiser;
  the DiT denoiser is the stronger modern choice).
"""
from __future__ import annotations

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from weightspace.core.mlp import aug  # G3: optional permutation augmentation (off by default)
from weightspace.core.mlp import CKPT_DIR, D_PARAMS, DEVICE, Normalizer, Timer, eval_vectors, \
    load_data, load_zoo, seed_all
from weightspace.core.reporting import report
from weightspace.core.transformer import DiT, Diffusion

L_PAD = 110592  # 432 * 4^4


def cblock(i, o, up=False):
    conv = (nn.ConvTranspose1d if up else nn.Conv1d)(i, o, 8, 4, 2)
    return nn.Sequential(conv, nn.InstanceNorm1d(o, affine=True), nn.LeakyReLU(0.2))


class ParamAE(nn.Module):
    def __init__(self, ch=(64, 128, 256), zc=8):
        super().__init__()
        self.enc = nn.Sequential(cblock(1, ch[0]), cblock(ch[0], ch[1]), cblock(ch[1], ch[2]),
                                 nn.Conv1d(ch[2], zc, 8, 4, 2))
        self.dec = nn.Sequential(cblock(zc, ch[2], up=True), cblock(ch[2], ch[1], up=True),
                                 cblock(ch[1], ch[0], up=True),
                                 nn.ConvTranspose1d(ch[0], 1, 8, 4, 2))

    def encode(self, x):  # [B, D] -> [B, zc, 432]
        return self.enc(F.pad(x, (0, L_PAD - D_PARAMS))[:, None])

    def decode(self, z):  # -> [B, D]
        return self.dec(z)[:, 0, :D_PARAMS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ae_steps", type=int, default=5000)
    ap.add_argument("--dm_steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--sig_in", type=float, default=0.025)  # ~0.001 raw / ~0.04 std
    ap.add_argument("--sig_z", type=float, default=0.1)
    ap.add_argument("--n_gen", type=int, default=100)
    ap.add_argument("--ddim", type=int, default=100)
    ap.add_argument("--tag", default="pdiff")
    args = ap.parse_args()
    seed_all(0)

    d = load_data()
    z = load_zoo()
    V = torch.cat([z["snapshots"].flatten(0, 1), z["finals"]])
    nz = Normalizer(V).to(DEVICE)
    X = nz.norm(V.to(DEVICE))

    ae = ParamAE().to(DEVICE)
    print(f"AE params {sum(p.numel() for p in ae.parameters()) / 1e6:.1f}M")
    with Timer() as t_ae:
        opt = torch.optim.AdamW(ae.parameters(), lr=1e-3, weight_decay=2e-6)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=args.ae_steps,
                                                  pct_start=0.05)
        for step in range(1, args.ae_steps + 1):
            x = aug(X[torch.randint(0, len(X), (args.bs,), device=DEVICE)])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zz = ae.encode(x + args.sig_in * torch.randn_like(x))
                rec = ae.decode(zz + args.sig_z * torch.randn_like(zz))
            loss = F.mse_loss(rec.float(), x)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
            if step % 1000 == 0:
                print(f"ae step {step} mse {loss.item():.4f}", flush=True)
    ae.eval()

    @torch.no_grad()
    def enc_all(Xn):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.cat([ae.encode(Xn[i:i + 64]).float() for i in range(0, len(Xn), 64)])

    @torch.no_grad()
    def dec_all(Z):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.cat([nz.denorm(ae.decode(Z[i:i + 64]).float())
                              for i in range(0, len(Z), 64)])

    Zall = enc_all(X)                         # [N, 8, 432]
    zs = Zall.std()
    Zt = (Zall / zs).transpose(1, 2).contiguous()   # tokens [N, 432, 8]
    rec_acc = eval_vectors(dec_all(Zall[-10:]), d["xte"], d["yte"])
    print(f"AE reconstruction of the 10 finals: test acc {rec_acc.mean():.4f}")

    dm = DiT(Zt.shape[1], Zt.shape[2], d=256, depth=6, heads=8).to(DEVICE)
    diff = Diffusion(device=DEVICE)
    with Timer() as t_dm:
        opt = torch.optim.AdamW(dm.parameters(), lr=3e-4)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=args.dm_steps,
                                                  pct_start=0.05)
        ema = torch.optim.swa_utils.AveragedModel(
            dm, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
        for step in range(1, args.dm_steps + 1):
            x0 = Zt[torch.randint(0, len(Zt), (64,), device=DEVICE)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = diff.loss(dm, x0)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(dm.parameters(), 1.0)
            opt.step(); sch.step(); ema.update_parameters(dm)
            if step % 1000 == 0:
                print(f"dm step {step} loss {loss.item():.4f}", flush=True)
    net = ema.module.eval()
    torch.save(dict(ae=ae.state_dict(), dm=net.state_dict(), zs=zs, norm=nz.state(),
                    args=vars(args)), CKPT_DIR / f"gen_{args.tag}.pt")

    def sample(n):
        out = []
        for i in range(0, n, 50):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zt = diff.sample(net, (min(50, n - i), Zt.shape[1], Zt.shape[2]),
                                 steps=args.ddim, device=DEVICE)
            out.append(dec_all(zt.float().transpose(1, 2) * zs))
        return torch.cat(out)

    with Timer() as t1:
        sample(1)
    with Timer() as tb:
        G = sample(args.n_gen)
    report(args.tag, G, dict(gen_train_time=t_ae.elapsed + t_dm.elapsed,
                             ae_train_time=t_ae.elapsed, dm_train_time=t_dm.elapsed,
                             sample_time_per_model=tb.elapsed / args.n_gen,
                             sample_time_single=t1.elapsed),
           extra=dict(args=vars(args), ae_recon_test=rec_acc.tolist()))


if __name__ == "__main__":
    main()
