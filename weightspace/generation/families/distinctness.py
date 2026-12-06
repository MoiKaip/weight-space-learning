"""G5: "a generator that never outputs the same network twice" - losses and evaluation.

Opt-in extra losses for hypernetwork.py stage 2 (all measured on the M networks of each step):
  --uniq_canon w   canonical-space repulsion: each generated network is mapped to canonical form (exact
                   positive-scale canonicalization, then Git Re-Basin weight matching to a fixed reference, the
                   permutation found without gradient and applied with it); pairs closer than r are pushed
                   apart, r = median canonical distance between the 10 originals. Re-orderings and rescalings,
                   which fooled the G1 spread hinge (E2c), no longer count as "different".
  --uniq_assign w  assigned spots: seed z picks its own target, a convex mix of the 10 aligned originals with
                   weights softmax(temp * z[:10]); the network is pulled towards it (normalized space).
                   Different seeds must give different networks by construction.
  --uniq_fn w      function-space assignment: on 1,024 fixed off-data inputs (blends of two training images)
                   each seed must reproduce its own random labelling softmax(3 * P_k z). Unlike negative
                   correlation (E2), the gradient is non-zero even when all samples agree, and correctness on
                   real images is untouched.
uniqueness() = the G5 evaluation: canonical distances between samples and to the nearest zoo network.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from weightspace.core.alignment import apply_perm, weight_matching
from weightspace.core.mlp import DEVICE, batched_forward, pack, unpack


def scale_canon(V):
    """Differentiable exact positive-rescaling canonical form (generation/zoo_scale/make_conditions.py, float)."""
    p = unpack(V)
    s1 = torch.cat([p["W1"], p["b1"][..., None]], -1).norm(dim=-1).clamp_min(1e-8)
    W2 = p["W2"] * s1[..., None, :]
    s2 = torch.cat([W2, p["b2"][..., None]], -1).norm(dim=-1).clamp_min(1e-8)
    return pack(dict(W1=p["W1"] / s1[..., None], b1=p["b1"] / s1, W2=W2 / s2[..., None], b2=p["b2"] / s2,
                     W3=p["W3"] * s2[..., None, :], b3=p["b3"]))


def canon(V, ref):
    C = scale_canon(V.float())
    out = []
    for i in range(len(C)):
        P1, P2 = weight_matching(ref, C[i].detach().cpu())
        out.append(apply_perm(C[i:i + 1], P1.to(C.device), P2.to(C.device))[0])
    return torch.stack(out)


class Uniq:
    def __init__(self, args, z, nz, d, zdim):
        self.a, self.nz = args, nz
        F10 = z["finals"][:10].float()
        self.ref = scale_canon(F10[:1])[0].cpu()
        self.r = torch.pdist(canon(F10, self.ref)).median().item()
        print(f"uniq: canonical radius r = {self.r:.2f} (median canonical distance between the 10 originals)", flush=True)
        if args.uniq_assign:
            self.T = nz.norm(F10.to(DEVICE))
        if args.uniq_fn:
            g = torch.Generator(device=DEVICE).manual_seed(77)
            n = d["xtr"].shape[0]
            i, j = torch.randint(0, n, (2, 1024), generator=g, device=DEVICE)
            lam = torch.rand(1024, 1, generator=g, device=DEVICE) * 0.4 + 0.3
            self.xoff = lam * d["xtr"][i] + (1 - lam) * d["xtr"][j]
            self.P = torch.randn(1024, 10, zdim, generator=g, device=DEVICE) / zdim ** 0.5

    def loss(self, zz, Gn, logits):
        tot, info = 0.0, {}
        if self.a.uniq_canon:
            pd = torch.pdist(canon(self.nz.denorm(Gn), self.ref))
            tot = tot + self.a.uniq_canon * F.relu(self.r - pd).mean() / self.r
            info["canon_dist"] = round(pd.mean().item(), 2)
        if self.a.uniq_assign:
            tgt = (zz[:, :10] * self.a.assign_temp).softmax(-1) @ self.T
            la = ((Gn - tgt) ** 2).mean()
            tot = tot + self.a.uniq_assign * la
            info["assign"] = round(la.item(), 4)
        if self.a.uniq_fn:
            k = torch.randint(0, 1024, (64,), device=DEVICE)
            lg = batched_forward(self.nz.denorm(Gn), self.xoff[k])
            tgt = (torch.einsum("kcz,mz->mkc", self.P[k], zz) * 3).softmax(-1)
            lf = F.kl_div(lg.log_softmax(-1).reshape(-1, 10), tgt.reshape(-1, 10), reduction="batchmean")
            tot = tot + self.a.uniq_fn * lf
            info["fn"] = round(lf.item(), 4)
        return tot, info


@torch.no_grad()
def uniqueness(G, z, n=100):
    """G5 evaluation in canonical space: distances between samples and to the nearest zoo network."""
    F_ = z["finals"].float()
    ref = scale_canon(F_[:1])[0].cpu()
    Cz = canon(F_, ref).cpu()
    Cg = canon(G[:n].float().cpu(), ref)
    r = torch.pdist(Cz[:10]).median().item()
    pg = torch.pdist(Cg)
    nz_ = torch.cdist(Cg, Cz).min(1).values
    return dict(r=r, originals_canon_dist=torch.pdist(Cz[:10]).mean().item(), canon_dist_mean=pg.mean().item(),
                canon_dist_min=pg.min().item(), frac_pairs_within_r=(pg < r).float().mean().item(),
                nearest_zoo_mean=nz_.mean().item(), frac_within_r_of_zoo=(nz_ < r).float().mean().item(), n=len(Cg))
