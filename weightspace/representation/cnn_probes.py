"""R2: the R1 representation test repeated on convolutional networks (default: the CIFAR-10 CNN).

Stage 1 (cached): a hyperparameter-varied zoo, same distributions as representation/build_zoo.py (learning rate,
weight decay, data fraction, label noise, init scale), 200 runs x 8 checkpoints (2,500 steps).
Stage 2: the same descriptions, predictors, chance control and held-out-run split as R1:
  raw, aligned (generic Git Re-Basin), stats (per tensor), spectral (each weight reshaped [out, in*k*k]),
  learned (neuron-set encoder generalized: one token per unit = conv filter or neuron; first layer sees its
  full incoming weights, later layers statistics of incoming and outgoing weights; mean+max pooled per layer,
  so it is exactly invariant to every hidden permutation), probe (outputs on 32 validation images), random.
Output: results/representation/cnn/rep_<arch>.json (same layout as R1's rep_results.json, minus dataset-id / maps).
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import kendalltau, spearmanr

from weightspace import paths
from weightspace.core.convnets import (DEVICE, SMOKE, Spec, acc_of, align_to, load, random_permute, say)

WORK = paths.REPR_WORK            # repzoo_<arch>.pt
RES = paths.REPR_CNN_RESULTS      # rep_<arch>.json
WORK.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)

from weightspace.representation.probes import TARGETS, TK, hgb, pca_fit, r2, ridge  # noqa: E402

QS = torch.tensor([0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])


# ------------------------------------------------------------------------------------------------ stage 1
def build_zoo(spec, runs, steps, ckpts, chunk):
    d = load(spec.ds)
    xtr, ytr = d["xtr"], d["ytr"]
    ntr, BS = xtr.shape[0], 128
    rng = np.random.default_rng(5000)
    hp = dict(lr=10 ** rng.uniform(-4, -2, runs), wd=np.where(rng.random(runs) < 0.3, 0.0, 10 ** rng.uniform(-5, -1, runs)),
              frac=10 ** rng.uniform(math.log10(0.02), 0, runs), noise=np.where(rng.random(runs) < 0.3, 0.0, rng.uniform(0, 0.6, runs)),
              init=10 ** rng.uniform(math.log10(0.5), math.log10(2), runs))
    Vs = torch.zeros(runs, len(ckpts), spec.D)
    acc = {k: torch.zeros(runs, len(ckpts)) for k in ("test", "train_own")}
    tic = time.perf_counter()
    for c0 in range(0, runs, chunk):
        sl = slice(c0, min(runs, c0 + chunk)); B = sl.stop - sl.start
        T = lambda k: torch.as_tensor(hp[k][sl], dtype=torch.float32, device=DEVICE)
        lr, wd, frac, noise, scale = T("lr"), T("wd"), T("frac"), T("noise"), T("init")
        g = torch.Generator(device=DEVICE).manual_seed(7000 + c0)
        V = spec.init(B, g, scale).requires_grad_(True)
        nsub = (frac * ntr).round().clamp(min=BS).long()
        table = torch.stack([torch.randperm(ntr, generator=g, device=DEVICE) for _ in range(B)])
        ylab = ytr[None].repeat(B, 1)
        flip = torch.rand(B, ntr, generator=g, device=DEVICE) < noise[:, None]
        ylab = torch.where(flip, (ylab + torch.randint(1, 10, (B, ntr), generator=g, device=DEVICE)) % 10, ylab)
        m = torch.zeros_like(V); v = torch.zeros_like(V); ci = 0
        for st in range(1, steps + 1):
            idx = table.gather(1, (torch.rand(B, BS, generator=g, device=DEVICE) * nsub[:, None]).long())
            lg = spec.forward_each(V, xtr[idx])
            loss = F.cross_entropy(lg.reshape(-1, 10), ylab.gather(1, idx).reshape(-1), reduction="sum") / BS
            gr, = torch.autograd.grad(loss, V)
            with torch.no_grad():
                m.mul_(0.9).add_(gr, alpha=0.1); v.mul_(0.999).addcmul_(gr, gr, value=0.001)
                V.mul_(1 - lr[:, None] * wd[:, None])
                V.sub_(lr[:, None] * (m / (1 - 0.9 ** st)) / ((v / (1 - 0.999 ** st)).sqrt() + 1e-8))
            if st in ckpts:
                with torch.no_grad():
                    W = V.detach()
                    Vs[sl, ci] = W.cpu()
                    acc["test"][sl, ci] = acc_of(spec, W, d["xte"], d["yte"])
                    own = []
                    for b in range(B):
                        ii = table[b, :min(int(nsub[b]), 5000)]
                        own.append((spec.forward(W[b:b + 1], xtr[ii])[0].argmax(-1) == ylab[b, ii]).float().mean())
                    acc["train_own"][sl, ci] = torch.stack(own).cpu()
                ci += 1
                say(f"runs {sl.start}-{sl.stop - 1} step {st}: test mean {acc['test'][sl, ci - 1].mean():.4f}")
        del table, ylab, flip, m, v, V
        torch.cuda.empty_cache()
    return dict(V=Vs, ckpts=ckpts, hp={k: torch.as_tensor(a) for k, a in hp.items()}, acc=acc, train_secs=time.perf_counter() - tic)


# ------------------------------------------------------------------------------------------------ features
def stats_feats(spec, V):
    out = []
    for W, b in spec.unpack(V):
        for t in (W.flatten(1), b):
            out += [t.mean(1, keepdim=True), t.std(1, keepdim=True), t.abs().mean(1, keepdim=True),
                    torch.quantile(t, QS.to(t.device), dim=1).T, t.norm(dim=1, keepdim=True)]
    return torch.cat(out, 1)


def spectral_feats(spec, V):
    return torch.cat([torch.linalg.svdvals(W.flatten(2))[:, :32] for W, _ in spec.unpack(V)], 1)


def chunked(fn, V, n=128):
    return torch.cat([fn(V[i:i + n].to(DEVICE)).cpu() for i in range(0, V.shape[0], n)])


def _cs(t, dim):
    return torch.stack([t.mean(dim), t.std(dim), t.amax(dim), t.amin(dim), t.norm(dim=dim)], -1)


class UnitSet(nn.Module):
    """Generic neuron-set encoder (exactly invariant to permutations of every hidden layer)."""

    def __init__(self, spec, n_out, h=128, emb=128):
        super().__init__()
        self.spec = spec
        L = len(spec.layers)
        dims = []
        for l, ((w, b), (o, fan, _)) in enumerate(zip(spec.shapes, spec.seg)):
            if l == L - 1:
                continue
            din = (fan if l == 0 else 6) + 5          # incoming (full or stats + bias) + outgoing stats
            dims.append(din)
        self.enc = nn.ModuleList([nn.Sequential(nn.Linear(dd, h), nn.GELU(), nn.Linear(h, h)) for dd in dims])
        last = spec.shapes[-1][0][0] * 6
        self.mix = nn.Sequential(nn.Linear(2 * h * len(dims) + last, 256), nn.GELU(), nn.Linear(256, emb), nn.GELU())
        self.head = nn.Linear(emb, n_out)
        self.norm = None

    def tokens(self, V):
        spec = self.spec
        rows = spec.rows(V)                                            # [B, units, fan+1]
        P = spec.unpack(V)
        toks = []
        for l in range(len(rows) - 1):
            r = rows[l]
            inc = r if l == 0 else torch.cat([_cs(r[..., :-1], 2), r[..., -1:]], -1)
            Wn = P[l + 1][0]
            o = r.shape[1]
            if spec.layers[l + 1][0] == "conv":
                outw = Wn.transpose(1, 2).reshape(V.shape[0], o, -1)          # [B, o_next, o, k, k] -> per unit
            else:
                s = Wn.shape[2] // o
                outw = Wn.reshape(V.shape[0], Wn.shape[1], o, s).transpose(1, 2).reshape(V.shape[0], o, -1)
            toks.append(torch.cat([inc, _cs(outw, 2)], -1))
        last = torch.cat([_cs(rows[-1][..., :-1], 2), rows[-1][..., -1:]], -1).flatten(1)
        return toks, last

    def embed(self, V):
        toks, last = self.tokens(V)
        hs = []
        for t, enc, (m, s) in zip(toks, self.enc, self.norm[:-1]):
            h = enc((t - m) / s)
            hs += [h.mean(1), h.amax(1)]
        m, s = self.norm[-1]
        return self.mix(torch.cat(hs + [(last - m) / s], -1))

    def forward(self, V):
        return self.head(self.embed(V))


def train_learned(spec, Vtr, Ytr, steps):
    torch.manual_seed(0)
    net = UnitSet(spec, Ytr.shape[1]).to(DEVICE)
    with torch.no_grad():
        toks, last = net.tokens(Vtr[torch.randperm(len(Vtr))[:128]].to(DEVICE))
        net.norm = [(t.mean((0, 1)), t.std((0, 1)) + 1e-6) for t in toks] + [(last.mean(0), last.std(0) + 1e-6)]
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    Y = Ytr.to(DEVICE)
    for st in range(steps):
        i = torch.randint(0, len(Vtr), (32,))
        loss = F.mse_loss(net(Vtr[i].to(DEVICE)), Y[i])
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if st % 1000 == 0:
            say(f"  learned encoder step {st}: loss {loss.item():.4f}")
    return net.eval()


# ------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="cnn_c")
    a = ap.parse_args()
    spec = Spec(a.arch)
    runs, steps = (12, 60) if SMOKE else (200, 2500)
    ckpts = [10, 30, 60] if SMOKE else [25, 50, 100, 200, 400, 800, 1600, 2500]
    zf = WORK / f"repzoo_{a.arch}.pt"
    if not zf.exists():
        say(f"building the {runs}-run hyperparameter zoo for {a.arch}")
        torch.save(build_zoo(spec, runs, steps, ckpts, 6 if SMOKE else 50), zf)
    Z = torch.load(zf, weights_only=False)
    V3, acc, hp, ck = Z["V"], Z["acc"], Z["hp"], Z["ckpts"]
    R, C, D = V3.shape
    V = V3.reshape(R * C, D)
    run = torch.arange(R).repeat_interleave(C)
    rep = lambda t: t.float().repeat_interleave(C)
    Y = torch.stack([acc["test"].reshape(-1), (acc["train_own"] - acc["test"]).reshape(-1),
                     torch.log10(torch.tensor(ck, dtype=torch.float)).repeat(R),
                     rep(torch.log10(hp["lr"])), rep(torch.log10(hp["wd"] + 1e-6)), rep(torch.log10(hp["frac"])),
                     rep(hp["noise"]), rep(torch.log10(hp["init"]))], 1)
    fin = acc["test"][:, -1]
    say(f"{R} runs x {C} checkpoints; final test acc mean {fin.mean():.4f} range {fin.min():.4f}-{fin.max():.4f}")
    rng = np.random.default_rng(1)
    perm = rng.permutation(R); n_te = R // 5
    te_runs, tr_runs = np.sort(perm[:n_te]), np.sort(perm[n_te:])
    tr = torch.as_tensor(np.isin(run.numpy(), tr_runs)); te = ~tr
    iva = rng.permutation(tr_runs)[: len(tr_runs) // 5]
    inner_va = torch.as_tensor(np.isin(run[tr].numpy(), iva)); inner_tr = ~inner_va

    d = load(spec.ds)
    feats = dict(stats=chunked(lambda W: stats_feats(spec, W), V), spectral=chunked(lambda W: spectral_feats(spec, W), V),
                 probe=chunked(lambda W: torch.softmax(spec.forward(W, d["xva"][:32]), -1).reshape(W.shape[0], -1), V, 64),
                 random=torch.randn(R * C, 256, generator=torch.Generator().manual_seed(3)))
    say("aligning every network to the best final network")
    Va = align_to(spec, V3[int(fin.argmax()), -1], V)
    res = dict(arch=a.arch, dataset=spec.ds, n_runs=R, ckpts=ck, n_train_runs=len(tr_runs), n_test_runs=n_te, targets=TARGETS, reps={},
               zoo=dict(final_mean=float(fin.mean()), final_min=float(fin.min()), final_max=float(fin.max()), train_secs=Z["train_secs"]))
    Ytr, Yte = Y[tr], Y[te].numpy()

    def score(name, head, P):
        o = {t: r2(Yte[:, j], P[:, j]) for j, t in enumerate(TK)}
        o["kendall_test_acc"] = float(kendalltau(Yte[:, 0], P[:, 0])[0])
        res["reps"].setdefault(name, {})[head] = o
        say(f"  {name:9s} {head:6s} " + " ".join(f"{t}={o[t]:+.3f}" for t in TK))

    for name, X in [("raw", V), ("aligned", Va)]:
        P, _ = ridge(X[tr], Ytr, X[te], inner_tr, inner_va); score(name, "linear", P)
        proj = pca_fit(X[tr], 64); score(name, "trees", hgb(proj(X[tr]).numpy(), Ytr.numpy(), proj(X[te]).numpy()))
    for name in ("stats", "spectral", "probe", "random"):
        X = feats[name]
        P, _ = ridge(X[tr], Ytr, X[te], inner_tr, inner_va); score(name, "linear", P)
        score(name, "trees", hgb(X[tr].numpy(), Ytr.numpy(), X[te].numpy()))
    say("learned unit-set encoder")
    ym, ys = Ytr.mean(0), Ytr.std(0)
    net = train_learned(spec, V[tr], (Ytr - ym) / ys, 300 if SMOKE else 6000)
    with torch.no_grad():
        Pl = torch.cat([net(V[i:i + 64].to(DEVICE)).cpu() for i in range(0, len(V), 64)]) * ys + ym
        emb = torch.cat([net.embed(V[i:i + 64].to(DEVICE)).cpu() for i in range(0, len(V), 64)])
        x = V[te][:16]
        res["learned_invariance_max_change"] = float((net.embed(x.to(DEVICE)) - net.embed(random_permute(spec, x).to(DEVICE))).abs().max())
    score("learned", "direct", Pl[te].numpy())
    ch = []
    for s in range(2 if SMOKE else 5):
        sh = torch.as_tensor(np.random.default_rng(100 + s).permutation(len(Ytr)))
        P = hgb(feats["stats"][tr].numpy(), Ytr[sh].numpy(), feats["stats"][te].numpy(), seed=s)
        ch.append([r2(Yte[:, j], P[:, j]) for j in range(len(TK))])
    ch = np.array(ch)
    res["chance"] = {t: dict(mean=float(ch[:, j].mean()), max=float(ch[:, j].max())) for j, t in enumerate(TK)}
    # weights vs function on pairs of held-out networks
    _, pr = acc_of(spec, V[te], d["xte"], d["yte"], return_preds=True)
    g = torch.Generator().manual_seed(5)
    nte = int(te.sum()); a_ = torch.randint(0, nte, (3000,), generator=g); b_ = torch.randint(0, nte, (3000,), generator=g)
    k = a_ != b_; a_, b_ = a_[k], b_[k]
    dis = (pr[a_] != pr[b_]).float().mean(1)
    Vt, Vat, Et = V[te], Va[te], emb[te]
    res["similarity"] = dict(n_pairs=int(len(a_)), spearman_vs_disagree={
        "raw": float(spearmanr((Vt[a_] - Vt[b_]).norm(dim=1), dis)[0]), "aligned": float(spearmanr((Vat[a_] - Vat[b_]).norm(dim=1), dis)[0]),
        "learned": float(spearmanr((Et[a_] - Et[b_]).norm(dim=1), dis)[0])})
    (RES / f"rep_{a.arch}.json").write_text(__import__("json").dumps(res, indent=1), encoding="utf-8")
    say(f"saved results/representation/cnn/rep_{a.arch}.json")


if __name__ == "__main__":
    main()
