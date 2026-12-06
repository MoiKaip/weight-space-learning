"""Shared building blocks: DiT-style transformer blocks, token embeddings and a
DDPM/DDIM noise schedule. Used by the p-diff latent denoiser, SANE, the NNiT-style
weight diffusion transformer and the hypernetwork."""
from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from weightspace.core.mlp import TOK_CHUNK, TOK_LAYER, TOK_NEURON


def sinusoidal(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()], -1)


class TokenPos(nn.Module):
    """3-D (layer, neuron, chunk) positional embedding, as in SANE."""

    def __init__(self, d):
        super().__init__()
        self.layer = nn.Embedding(int(TOK_LAYER.max()) + 1, d)
        self.neuron = nn.Embedding(int(TOK_NEURON.max()) + 1, d)
        self.chunk = nn.Embedding(int(TOK_CHUNK.max()) + 1, d)
        self.register_buffer("l", TOK_LAYER.clone(), persistent=False)
        self.register_buffer("n", TOK_NEURON.clone(), persistent=False)
        self.register_buffer("c", TOK_CHUNK.clone(), persistent=False)

    def forward(self):
        return self.layer(self.l) + self.neuron(self.n) + self.chunk(self.c)


class Block(nn.Module):
    """Pre-LN transformer block. If `cond_dim` is given it is a DiT adaLN-Zero
    block (shift/scale/gate from a conditioning vector)."""

    def __init__(self, d, heads, cond_dim=None, mlp_ratio=4):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(d, elementwise_affine=cond_dim is None)
        self.n2 = nn.LayerNorm(d, elementwise_affine=cond_dim is None)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp_ratio * d), nn.GELU(),
                                 nn.Linear(mlp_ratio * d, d))
        self.ada = None
        if cond_dim is not None:
            self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 6 * d))
            nn.init.zeros_(self.ada[1].weight); nn.init.zeros_(self.ada[1].bias)

    def attn(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.proj(o.transpose(1, 2).reshape(B, N, D))

    def forward(self, x, c=None):
        if self.ada is None:
            x = x + self.attn(self.n1(x))
            return x + self.mlp(self.n2(x))
        s1, b1, g1, s2, b2, g2 = self.ada(c)[:, None].chunk(6, -1)
        x = x + g1 * self.attn(self.n1(x) * (1 + s1) + b1)
        return x + g2 * self.mlp(self.n2(x) * (1 + s2) + b2)


class FinalLayer(nn.Module):
    def __init__(self, d, out, cond_dim=None):
        super().__init__()
        self.norm = nn.LayerNorm(d, elementwise_affine=cond_dim is None)
        self.lin = nn.Linear(d, out)
        self.ada = None
        if cond_dim is not None:
            self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 2 * d))
            nn.init.zeros_(self.ada[1].weight); nn.init.zeros_(self.ada[1].bias)

    def forward(self, x, c=None):
        x = self.norm(x)
        if self.ada is not None:
            s, b = self.ada(c)[:, None].chunk(2, -1)
            x = x * (1 + s) + b
        return self.lin(x)


class DiT(nn.Module):
    """Diffusion transformer over a token sequence, conditioned on timestep
    (and optionally any extra conditioning vector)."""

    def __init__(self, n_tokens, tok_dim, d=384, depth=8, heads=6, pos=None):
        super().__init__()
        self.inp = nn.Linear(tok_dim, d)
        self.pos = pos if pos is not None else None
        if pos is None:
            self.pos_param = nn.Parameter(torch.randn(n_tokens, d) * 0.02)
        self.t_emb = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([Block(d, heads, cond_dim=d) for _ in range(depth)])
        self.out = FinalLayer(d, tok_dim, cond_dim=d)
        nn.init.zeros_(self.out.lin.weight); nn.init.zeros_(self.out.lin.bias)

    def forward(self, x, t):
        p = self.pos() if self.pos is not None else self.pos_param
        h = self.inp(x) + p
        c = self.t_emb(sinusoidal(t, 256))
        for b in self.blocks:
            h = b(h, c)
        return self.out(h, c)


# ---------------------------------------------------------------------------
# Diffusion schedule (cosine, v-prediction, DDIM sampling)
# ---------------------------------------------------------------------------
class Diffusion:
    """pred = what the denoiser outputs: 'v' (default, used in G1-G2), 'eps' (the noise),
    or 'x0' (the clean sample). G3 can switch it with the WS_DIFF_PRED variable."""

    def __init__(self, T=1000, device="cuda", pred=None):
        self.T = T
        self.pred = pred or os.environ.get("WS_DIFF_PRED", "v")
        s = 0.008
        t = torch.linspace(0, T, T + 1, dtype=torch.float64)
        ab = torch.cos(((t / T) + s) / (1 + s) * math.pi / 2) ** 2
        ab = ab / ab[0]
        self.ab = ab[1:].clamp(1e-6, 1).float().to(device)  # alpha_bar_t, t=0..T-1

    def q_sample(self, x0, t, eps):
        a = self.ab[t].view(-1, *[1] * (x0.dim() - 1))
        return a.sqrt() * x0 + (1 - a).sqrt() * eps

    def v_target(self, x0, t, eps):
        a = self.ab[t].view(-1, *[1] * (x0.dim() - 1))
        return a.sqrt() * eps - (1 - a).sqrt() * x0

    def loss(self, model, x0, mask=None):
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        eps = torch.randn_like(x0)
        if mask is not None:
            eps = eps * mask
        out = model(self.q_sample(x0, t, eps), t)
        tgt = {"v": self.v_target(x0, t, eps), "eps": eps, "x0": x0}[self.pred]
        err = (out - tgt) ** 2
        if mask is not None:
            return (err * mask).sum() / (mask.sum() * x0.shape[0])
        return err.mean()

    def split(self, x, a, out):
        """Network output at noise level a (= alpha_bar_t) -> (clean estimate x0, noise eps)."""
        if self.pred == "v":
            return a.sqrt() * x - (1 - a).sqrt() * out, (1 - a).sqrt() * x + a.sqrt() * out
        if self.pred == "eps":
            x0 = ((x - (1 - a).sqrt() * out) / a.sqrt()).clamp(-20, 20)   # unstable at t~T: clamp
            return x0, out
        return out, (x - a.sqrt() * out) / (1 - a).sqrt().clamp(min=1e-4)

    @torch.no_grad()
    def sample(self, model, shape, steps=100, mask=None, device="cuda", eta=0.0):
        x = torch.randn(shape, device=device)
        if mask is not None:
            x = x * mask
        ts = torch.linspace(self.T - 1, 0, steps, device=device).long()
        for i, t in enumerate(ts):
            a = self.ab[t]
            x0, eps = self.split(x, a, model(x, t.repeat(shape[0])))
            if i == len(ts) - 1:
                x = x0
                break
            a_next = self.ab[ts[i + 1]]
            sig = eta * ((1 - a_next) / (1 - a) * (1 - a / a_next)).clamp(min=0).sqrt()
            x = a_next.sqrt() * x0 + (1 - a_next - sig ** 2).clamp(min=0).sqrt() * eps
            if eta > 0:
                x = x + sig * torch.randn_like(x)
            if mask is not None:
                x = x * mask
        return x
