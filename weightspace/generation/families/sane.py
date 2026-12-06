"""Architecture B: SANE-style sequential hyper-representation autoencoder with
KDE sampling and iterative subsampling (Schuerholt et al., 2022a; 2024).

* Tokens: aligned neuron-chunk tokens with 3-D (layer, neuron, chunk) positions.
* Encoder: transformer -> per-token latent (dz) bottleneck.
  Decoder: transformer from per-token latents back to weight tokens.
* Loss: masked reconstruction (with input-noise augmentation) + NT-Xent
  contrastive loss between two augmented views (noise + random token erasing),
  as in hyper-representations.
* Sampling: anchors = the top-E zoo checkpoints by *validation* accuracy.
  A KDE per token (diagonal Gaussian kernels, Scott bandwidth) is fit to the
  anchors' token embeddings; tokens are drawn independently and decoded.
  "Subsampling": draw many, keep the best by validation accuracy; then refit
  the KDE on the kept samples and repeat (SANE's iterative refinement).
"""
from __future__ import annotations

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from weightspace.core.mlp import aug  # G3: optional permutation augmentation (off by default)
from weightspace.core.mlp import (CKPT_DIR, DEVICE, N_TOKENS, TOKEN_DIM, TOKEN_MASK, Normalizer,
                    Timer, detokenize, eval_vectors, load_data, load_zoo, seed_all,
                    tokenize)
from weightspace.core.reporting import report
from weightspace.core.transformer import Block, TokenPos


class SANE(nn.Module):
    def __init__(self, d=256, depth=4, heads=8, dz=64):
        super().__init__()
        self.e_in = nn.Linear(TOKEN_DIM, d)
        self.e_pos = TokenPos(d)
        self.enc = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        self.e_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, dz))
        self.d_in = nn.Linear(dz, d)
        self.d_pos = TokenPos(d)
        self.dec = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        self.d_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, TOKEN_DIM))
        self.proj = nn.Sequential(nn.Linear(dz, 256), nn.ReLU(), nn.Linear(256, 128))

    def encode(self, T):
        h = self.e_in(T) + self.e_pos()
        for b in self.enc:
            h = b(h)
        return self.e_out(h)

    def decode(self, Z):
        h = self.d_in(Z) + self.d_pos()
        for b in self.dec:
            h = b(h)
        return self.d_out(h)


def nt_xent(a, b, tau=0.1):
    a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    z = torch.cat([a, b])
    sim = z @ z.T / tau
    sim.fill_diagonal_(-1e9)
    n = a.shape[0]
    tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(a.device)
    return F.cross_entropy(sim, tgt)


def augment(T, mask, noise=0.05, erase=0.1):
    T = T + noise * torch.randn_like(T) * mask
    keep = (torch.rand(T.shape[:2], device=T.device) > erase).float()[..., None]
    return T * keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.1)   # contrastive weight
    ap.add_argument("--dz", type=int, default=64)
    ap.add_argument("--anchors", type=int, default=30)
    ap.add_argument("--draw", type=int, default=500)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--n_gen", type=int, default=100)
    ap.add_argument("--tag", default="sane")
    args = ap.parse_args()
    seed_all(0)

    d = load_data()
    z = load_zoo()
    V = torch.cat([z["snapshots"].flatten(0, 1), z["finals"]])
    nz = Normalizer(V).to(DEVICE)
    X = nz.norm(V.to(DEVICE))
    mask = TOKEN_MASK.to(DEVICE)

    net = SANE(dz=args.dz).to(DEVICE)
    print(f"SANE params {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps,
                                              pct_start=0.05)
    with Timer() as tt:
        for step in range(1, args.steps + 1):
            T = tokenize(aug(X[torch.randint(0, len(X), (args.bs,), device=DEVICE)]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                Z1 = net.encode(augment(T, mask))
                Z2 = net.encode(augment(T, mask))
                R = net.decode(Z1 + 0.05 * torch.randn_like(Z1))   # latent noise aug
                rec = (((R.float() - T) ** 2) * mask).sum() / (mask.sum() * args.bs)
                con = nt_xent(net.proj(Z1.mean(1)).float(), net.proj(Z2.mean(1)).float())
                loss = rec + args.gamma * con
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sch.step()
            if step % 1000 == 0:
                print(f"step {step} rec {rec.item():.4f} con {con.item():.4f}", flush=True)
    gen_train_time = tt.elapsed
    net.eval()
    torch.save(dict(model=net.state_dict(), norm=nz.state(), args=vars(args)),
               CKPT_DIR / f"gen_{args.tag}.pt")

    @torch.no_grad()
    def enc(Xn):
        out = []
        for i in range(0, len(Xn), 64):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(net.encode(tokenize(Xn[i:i + 64])).float())
        return torch.cat(out)

    @torch.no_grad()
    def dec(Z):
        out = []
        for i in range(0, len(Z), 64):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(nz.denorm(detokenize(net.decode(Z[i:i + 64]).float())))
        return torch.cat(out)

    # reconstruction fidelity of the zoo finals (the AE ceiling)
    rec_acc = eval_vectors(dec(enc(X[-10:])), d["xte"], d["yte"])
    print(f"AE reconstruction of the 10 finals: test acc {rec_acc.mean():.4f} "
          f"(originals {z['test_acc'].mean():.4f})")

    # anchors = best zoo checkpoints by validation accuracy (no test leakage)
    with Timer() as t_anchor:
        va = eval_vectors(nz.denorm(X), d["xva"], d["yva"])
        A = enc(X[va.argsort(descending=True)[:args.anchors].to(DEVICE)])

    def kde_draw(A, n):
        E = A.shape[0]
        bw = A.std(0) * (E ** (-1.0 / (4 + 1)))         # Scott's rule (per dim)
        pick = torch.randint(0, E, (n, N_TOKENS), device=DEVICE)
        base = A[pick, torch.arange(N_TOKENS, device=DEVICE)[None]]
        return base + bw[None] * torch.randn_like(base)

    def generate(n_out, rounds, draw):
        anchors = A
        for r in range(rounds):
            Zs = kde_draw(anchors, draw)
            Gs = dec(Zs)
            acc = eval_vectors(Gs, d["xva"], d["yva"])
            top = acc.argsort(descending=True)[:max(n_out, args.anchors)].to(DEVICE)
            anchors = Zs[top]
        return Gs[top[:n_out]], Gs

    with Timer() as t1:
        generate(1, args.rounds, max(10, args.draw // 50))
    with Timer() as tb:
        G, G_raw_last = generate(args.n_gen, args.rounds, args.draw)
    # also: pure KDE samples with no validation selection (one round)
    with Timer() as tr:
        G_nosel = dec(kde_draw(A, args.n_gen))
    report(args.tag + "_nosel", G_nosel, dict(
        gen_train_time=gen_train_time, sample_time_per_model=tr.elapsed / args.n_gen,
        sample_time_single=tr.elapsed / args.n_gen), extra=dict(args=vars(args)))
    report(args.tag, G, dict(gen_train_time=gen_train_time + t_anchor.elapsed,
                             sample_time_per_model=tb.elapsed / args.n_gen,
                             sample_time_single=t1.elapsed),
           extra=dict(args=vars(args), ae_recon_test=rec_acc.tolist()))


if __name__ == "__main__":
    main()
