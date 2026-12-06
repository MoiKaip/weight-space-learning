"""R1 step 2: is weight space more than a list of numbers? (the proposal's primary question)

Success criterion from the proposal: a representation is useful if it beats randomness.
Every test predicts something about a network it has never seen (held-out RUNS: no checkpoint of a
test run is ever used for fitting) from one representation of its weights, and is compared with
(i) a random-feature control and (ii) the same predictor fitted to shuffled targets (chance).

Representations of each network
  raw       the 109,386 numbers as stored
  aligned   the same after Git Re-Basin weight matching to one reference network (symmetry removed)
  stats     66 permutation-invariant statistics (per tensor: mean, std, mean |w|, 7 quantiles, norm)
            - Unterthiner et al. 2020, "Predicting neural network accuracy from weights"
  spectral  74 singular values (W1 top 32, W2 top 32, W3 all 10) - invariant to permutations
  learned   a neuron-set encoder trained here: every hidden neuron is a token, pooled by mean+max, so
            it is exactly invariant to both hidden-layer permutations (DeepSets / DWSNet idea, small)
  probe     the network's softmax outputs on 32 fixed validation images (function, not weights;
            the reference a weight representation has to approach)
  random    256 Gaussian numbers per network (control: must score ~0)

Targets: test accuracy, over-fitting gap (accuracy on its own training labels - test accuracy),
training step, learning rate, weight decay, data fraction, label-noise fraction, init scale.

Also: (b) which of 5 datasets a network was trained on, from its shared 784-128-64 body
(G2 zoos); (c) do weight distances track functional differences? (Spearman over pairs);
(d) 2-D maps of each representation for the explorer.
Output: results/representation/mlp/rep_results.json
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import kendalltau, spearmanr

from weightspace import paths
from weightspace.core.zoo_utils import (DEVICE, SMOKE, WORK, apply_perm, eval_vectors, load_data, save_json, say, unpack,
                      weight_matching)

TARGETS = [("test_acc", "Test accuracy"), ("gap", "Over-fitting gap"), ("log_step", "Training step (log)"),
           ("log_lr", "Learning rate (log)"), ("log_wd", "Weight decay (log)"), ("log_frac", "Data fraction (log)"),
           ("noise", "Label noise"), ("log_init", "Init scale (log)")]
TK = [t for t, _ in TARGETS]


# ------------------------------------------------------------------------------------------------
# features
# ------------------------------------------------------------------------------------------------
QS = torch.tensor([0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])


def stats_feats(V, names=("W1", "b1", "W2", "b2", "W3", "b3")):
    p = unpack(V)
    out = []
    for k in names:
        t = p[k].reshape(V.shape[0], -1)
        out += [t.mean(1, keepdim=True), t.std(1, keepdim=True), t.abs().mean(1, keepdim=True),
                torch.quantile(t, QS.to(t.device), dim=1).T, t.norm(dim=1, keepdim=True)]
    return torch.cat(out, 1)


def spectral_feats(V, mats=(("W1", 32), ("W2", 32), ("W3", 10))):
    p = unpack(V)
    return torch.cat([torch.linalg.svdvals(p[k])[:, :n] for k, n in mats], 1)


def chunked(fn, V, n=256):
    return torch.cat([fn(V[i:i + n].to(DEVICE)).cpu() for i in range(0, V.shape[0], n)])


def align_all(V, ref):
    out = torch.empty_like(V)
    for i in range(V.shape[0]):
        P1, P2 = weight_matching(ref, V[i])
        out[i] = apply_perm(V[i:i + 1], P1, P2)[0]
    return out


# ------------------------------------------------------------------------------------------------
# learned permutation-invariant encoder
# ------------------------------------------------------------------------------------------------
def _cs(t, dim):   # column statistics of a slice: mean, std, max, min, norm
    return torch.stack([t.mean(dim), t.std(dim), t.amax(dim), t.amin(dim), t.norm(dim=dim)], -1)


def neuron_tokens(V):
    p = unpack(V)
    l1 = torch.cat([p["W1"], p["b1"][..., None], _cs(p["W2"], 1)], -1)                        # [B,128,790]
    l2 = torch.cat([_cs(p["W2"], 2), p["b2"][..., None], p["W3"].transpose(1, 2)], -1)         # [B,64,16]
    return l1, l2, p["b3"]


class NeuronSet(nn.Module):
    def __init__(self, n_out, emb=128):
        super().__init__()
        self.f1 = nn.Sequential(nn.Linear(790, 256), nn.GELU(), nn.Linear(256, 256))
        self.f2 = nn.Sequential(nn.Linear(16, 128), nn.GELU(), nn.Linear(128, 128))
        self.mix = nn.Sequential(nn.Linear(2 * 256 + 2 * 128 + 10, 256), nn.GELU(), nn.Linear(256, emb), nn.GELU())
        self.head = nn.Linear(emb, n_out)
        self.norm = None

    def embed(self, V):
        l1, l2, b3 = neuron_tokens(V)
        (m1, s1), (m2, s2) = self.norm
        h1, h2 = self.f1((l1 - m1) / s1), self.f2((l2 - m2) / s2)
        z = torch.cat([h1.mean(1), h1.amax(1), h2.mean(1), h2.amax(1), b3], -1)
        return self.mix(z)

    def forward(self, V):
        return self.head(self.embed(V))


def train_learned(Vtr, Ytr, steps, seed=0):
    torch.manual_seed(seed)
    net = NeuronSet(Ytr.shape[1]).to(DEVICE)
    with torch.no_grad():
        s = Vtr[torch.randperm(len(Vtr))[:256]].to(DEVICE)
        l1, l2, _ = neuron_tokens(s)
        net.norm = [(l1.mean((0, 1)), l1.std((0, 1)) + 1e-6), (l2.mean((0, 1)), l2.std((0, 1)) + 1e-6)]
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    Y = Ytr.to(DEVICE)
    for st in range(steps):
        i = torch.randint(0, len(Vtr), (64,))
        loss = F.mse_loss(net(Vtr[i].to(DEVICE)), Y[i])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if st % 1000 == 0:
            say(f"  learned encoder step {st}: loss {loss.item():.4f}")
    return net.eval()


# ------------------------------------------------------------------------------------------------
# predictors
# ------------------------------------------------------------------------------------------------
LAMS = 10.0 ** np.arange(-5, 3)


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def _ridge_paths(Xa, ya, Xb):
    """Kernel (dual) ridge for every lambda in LAMS at once. Xa [n,p] Xb [m,p] float32 on GPU (centred)."""
    K = (Xa @ Xa.T).double()
    Kb = (Xb @ Xa.T).double()
    ev, Q = torch.linalg.eigh(K)
    sc = ev.clamp(min=0).mean()
    Qy = Q.T @ ya.double()
    return [(Kb @ (Q @ (Qy / (ev + lam * sc)[:, None]))).float() for lam in LAMS]


def ridge(Xtr, Ytr, Xte, inner_tr, inner_va):
    """Standardize features on train, choose lambda per target on an inner run-split, refit, predict."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Z = lambda X: ((X - mu) / sd).to(DEVICE)
    ym = Ytr.mean(0)
    Za, Zb = Z(Xtr[inner_tr]), Z(Xtr[inner_va])
    P = _ridge_paths(Za, (Ytr[inner_tr] - ym).to(DEVICE), Zb)
    best = []
    for j in range(Ytr.shape[1]):
        sc = [r2(Ytr[inner_va, j], (p[:, j].cpu() + ym[j])) for p in P]
        best.append(int(np.argmax(sc)))
    del Za, Zb
    Zt, Ze = Z(Xtr), Z(Xte)
    P = _ridge_paths(Zt, (Ytr - ym).to(DEVICE), Ze)
    out = torch.stack([P[b][:, j].cpu() + ym[j] for j, b in enumerate(best)], 1)
    del Zt, Ze
    torch.cuda.empty_cache()
    return out.numpy(), [float(LAMS[b]) for b in best]


def hgb(Xtr, Ytr, Xte, seed=0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return np.stack([HistGradientBoostingRegressor(max_iter=200 if SMOKE else 400, learning_rate=0.05, random_state=seed)
                     .fit(Xtr, Ytr[:, j]).predict(Xte) for j in range(Ytr.shape[1])], 1)


def pca_fit(Xtr, k):
    mu = Xtr.mean(0)
    U, S, Vt = torch.linalg.svd((Xtr - mu).to(DEVICE), full_matrices=False)
    W = Vt[:k].T.cpu()
    return lambda X: torch.cat([(X[i:i + 512] - mu) @ W for i in range(0, X.shape[0], 512)])


def tsne(X, seed=0):
    from sklearn.manifold import TSNE
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    if X.shape[1] > 50:
        U, S, _ = torch.pca_lowrank(X, q=min(50, *X.shape), center=False)
        X = U * S
    return TSNE(2, perplexity=min(30, X.shape[0] // 4), init="pca", random_state=seed).fit_transform(X.numpy())


# ------------------------------------------------------------------------------------------------
def main():
    Z = torch.load(WORK / "repzoo.pt", weights_only=False)
    V3, acc, hp, ck = Z["V"], Z["acc"], Z["hp"], Z["ckpts"]
    R, C, D = V3.shape
    V = V3.reshape(R * C, D)
    run = torch.arange(R).repeat_interleave(C)
    cki = torch.arange(C).repeat(R)
    rep = lambda t: t.float().repeat_interleave(C)
    Y = torch.stack([acc["test"].reshape(-1), (acc["train_own"] - acc["test"]).reshape(-1),
                     torch.log10(torch.tensor(ck, dtype=torch.float)).repeat(R),
                     rep(torch.log10(hp["lr"])), rep(torch.log10(hp["wd"] + 1e-6)), rep(torch.log10(hp["frac"])),
                     rep(hp["noise"]), rep(torch.log10(hp["init"]))], 1)
    rng = np.random.default_rng(1)
    perm = rng.permutation(R)
    n_te = R // 5
    te_runs, tr_runs = np.sort(perm[:n_te]), np.sort(perm[n_te:])
    tr = torch.as_tensor(np.isin(run.numpy(), tr_runs)); te = ~tr
    itr_runs = rng.permutation(tr_runs)
    inner_va_runs = itr_runs[: len(itr_runs) // 5]
    run_tr = run[tr].numpy()
    inner_va = torch.as_tensor(np.isin(run_tr, inner_va_runs)); inner_tr = ~inner_va
    say(f"{R} runs x {C} checkpoints = {R * C} networks; {len(tr_runs)} training runs, {n_te} held-out runs")

    feats = {}
    say("features: stats, spectral")
    feats["stats"] = chunked(stats_feats, V)
    feats["spectral"] = chunked(spectral_feats, V)
    say("features: probe outputs on 32 validation images")
    d = load_data()
    xprobe = d["xva"][:32]
    from weightspace.core.mlp import batched_forward
    feats["probe"] = chunked(lambda W: torch.softmax(batched_forward(W, xprobe), -1).reshape(W.shape[0], -1), V)
    feats["random"] = torch.randn(R * C, 256, generator=torch.Generator().manual_seed(3))
    say("features: aligned (weight matching every network to the best final network)")
    fin = acc["test"][:, -1]
    ref = V3[int(fin.argmax()), -1]
    Va = align_all(V, ref)
    say("aligned done")

    res = dict(n_runs=R, ckpts=ck, n_train_runs=len(tr_runs), n_test_runs=n_te, targets=TARGETS, reps={}, lambdas={})
    Ytr, Yte = Y[tr], Y[te].numpy()

    def score(name, head, P):
        out = {}
        for j, t in enumerate(TK):
            out[t] = r2(Yte[:, j], P[:, j])
        out["kendall_test_acc"] = float(kendalltau(Yte[:, 0], P[:, 0])[0])
        res["reps"].setdefault(name, {})[head] = out
        say(f"  {name:9s} {head:6s} " + " ".join(f"{t}={out[t]:+.3f}" for t in TK))
        return P

    preds = {}
    for name, X in [("raw", V), ("aligned", Va)]:
        say(f"ridge on {name} (kernel form)")
        P, lam = ridge(X[tr], Ytr, X[te], inner_tr, inner_va)
        res["lambdas"][name] = lam
        preds[(name, "linear")] = score(name, "linear", P)
        proj = pca_fit(X[tr], 64)
        say(f"boosted trees on {name} PCA-64")
        preds[(name, "trees")] = score(name, "trees", hgb(proj(X[tr]).numpy(), Ytr.numpy(), proj(X[te]).numpy()))
    for name in ("stats", "spectral", "probe", "random"):
        X = feats[name]
        P, lam = ridge(X[tr], Ytr, X[te], inner_tr, inner_va)
        res["lambdas"][name] = lam
        preds[(name, "linear")] = score(name, "linear", P)
        preds[(name, "trees")] = score(name, "trees", hgb(X[tr].numpy(), Ytr.numpy(), X[te].numpy()))

    say("learned neuron-set encoder")
    ym, ys = Ytr.mean(0), Ytr.std(0)
    net = train_learned(V[tr], (Ytr - ym) / ys, 600 if SMOKE else 6000)
    with torch.no_grad():
        emb = torch.cat([net.embed(V[i:i + 256].to(DEVICE)).cpu() for i in range(0, len(V), 256)])
        Pl = torch.cat([net(V[i:i + 256].to(DEVICE)).cpu() for i in range(0, len(V), 256)]) * ys + ym
    preds[("learned", "direct")] = score("learned", "direct", Pl[te].numpy())
    feats["learned"] = emb
    # invariance check: permuting the hidden neurons of a network must not change its embedding
    with torch.no_grad():
        from weightspace.core.mlp import random_permute
        x = V[te][:64].to(DEVICE)
        res["learned_invariance_max_change"] = float((net.embed(x) - net.embed(random_permute(x))).abs().max())
        res["raw_change_under_permutation"] = float((x - random_permute(x)).norm(dim=1).mean())

    say("chance: stats + trees on shuffled training targets (5 shuffles)")
    ch = []
    for s in range(2 if SMOKE else 5):
        sh = torch.as_tensor(np.random.default_rng(100 + s).permutation(len(Ytr)))
        P = hgb(feats["stats"][tr].numpy(), Ytr[sh].numpy(), feats["stats"][te].numpy(), seed=s)
        ch.append([r2(Yte[:, j], P[:, j]) for j in range(len(TK))])
    ch = np.array(ch)
    res["chance"] = {t: dict(mean=float(ch[:, j].mean()), max=float(ch[:, j].max())) for j, t in enumerate(TK)}

    # scatter data for the explorer: predicted vs true test accuracy on held-out networks
    tei = torch.nonzero(te)[:, 0].numpy()
    pick = np.random.default_rng(4).choice(len(tei), min(720, len(tei)), replace=False)
    res["scatter"] = dict(true=[round(float(v), 4) for v in Yte[pick, 0]], step=[int(ck[int(cki[tei[i]])]) for i in pick],
                          pred={f"{n}|{h}": [round(float(v), 4) for v in preds[(n, h)][pick, 0]]
                                for (n, h) in preds})

    # ---- (b) which dataset? ------------------------------------------------------------------
    res["dataset_id"] = dataset_id()

    # ---- (c) weight distance vs functional difference -----------------------------------------
    say("similarity: weights vs function over pairs of held-out networks")
    Vte, Vate = V[te], Va[te]
    _, pr = eval_vectors(Vte.to(DEVICE), d["xte"], d["yte"], return_preds=True)
    pr = pr.cpu()
    acc_te = Y[te][:, 0]
    xc = d["xte"][:1000]

    def h2(W):
        p = unpack(W)
        h = torch.relu(xc @ p["W1"].transpose(1, 2) + p["b1"][:, None])
        h = torch.relu(h @ p["W2"].transpose(1, 2) + p["b2"][:, None])
        return h - h.mean(1, keepdim=True)
    H = torch.cat([h2(Vte[i:i + 64].to(DEVICE)).cpu() for i in range(0, len(Vte), 64)])   # [n,1000,64]
    fin_te = cki[te] == C - 1
    good = fin_te & (acc_te > 0.85)
    sim = {}
    for label, mask in [("all", torch.ones(len(Vte), dtype=torch.bool)), ("good_finals", good)]:
        idx = torch.nonzero(mask)[:, 0]
        if len(idx) < 4:
            continue
        g = torch.Generator().manual_seed(5)
        n_pairs = min(3000, len(idx) * (len(idx) - 1) // 2)
        a = idx[torch.randint(0, len(idx), (n_pairs,), generator=g)]
        b = idx[torch.randint(0, len(idx), (n_pairs,), generator=g)]
        k = a != b
        a, b = a[k], b[k]
        dis = (pr[a] != pr[b]).float().mean(1)
        Ha, Hb = H[a].to(DEVICE), H[b].to(DEVICE)
        cka = ((Ha.transpose(1, 2) @ Hb).norm(dim=(1, 2)) ** 2 /
               ((Ha.transpose(1, 2) @ Ha).norm(dim=(1, 2)) * (Hb.transpose(1, 2) @ Hb).norm(dim=(1, 2)) + 1e-9)).cpu()
        sd_ = lambda F_: F_ / (feats["stats"][tr].std(0) + 1e-8) if F_.shape[1] == feats["stats"].shape[1] else F_
        dists = dict(raw=(Vte[a] - Vte[b]).norm(dim=1), aligned=(Vate[a] - Vate[b]).norm(dim=1),
                     stats=(sd_(feats["stats"][te][a]) - sd_(feats["stats"][te][b])).norm(dim=1),
                     spectral=(feats["spectral"][te][a] - feats["spectral"][te][b]).norm(dim=1),
                     learned=(emb[te][a] - emb[te][b]).norm(dim=1),
                     acc_diff=(acc_te[a] - acc_te[b]).abs())
        sim[label] = dict(n_pairs=int(len(a)), mean_disagree=float(dis.mean()),
                          spearman_vs_disagree={k_: float(spearmanr(v.numpy(), dis.numpy())[0]) for k_, v in dists.items()},
                          spearman_vs_1mcka={k_: float(spearmanr(v.numpy(), (1 - cka).numpy())[0]) for k_, v in dists.items()},
                          sample=dict(raw=[round(float(x), 2) for x in dists["raw"][:400]],
                                      aligned=[round(float(x), 2) for x in dists["aligned"][:400]],
                                      learned=[round(float(x), 3) for x in dists["learned"][:400]],
                                      disagree=[round(float(x), 4) for x in dis[:400]]))
        say(f"  {label}: " + " ".join(f"{k_}={v:+.2f}" for k_, v in sim[label]["spearman_vs_disagree"].items()))
    res["similarity"] = sim

    # ---- (d) maps ---------------------------------------------------------------------------------
    say("t-SNE maps")
    sub = np.sort(np.random.default_rng(6).choice(R * C, min(1800, R * C), replace=False))
    res["maps"] = dict(color=dict(test_acc=[round(float(v), 4) for v in Y[sub, 0]], step=[int(ck[int(cki[i])]) for i in sub],
                                  log_lr=[round(float(v), 3) for v in Y[sub, 3]], noise=[round(float(v), 3) for v in Y[sub, 6]],
                                  log_frac=[round(float(v), 3) for v in Y[sub, 5]], heldout=[bool(te[i]) for i in sub]),
                       xy={})
    for name, X in [("raw", V), ("aligned", Va), ("stats", feats["stats"]), ("learned", emb), ("probe", feats["probe"])]:
        xy = tsne(X[sub].float())
        res["maps"]["xy"][name] = [[round(float(a_), 2), round(float(b_), 2)] for a_, b_ in xy]
    save_json(res, "rep_results.json")
    say("saved results/representation/mlp/rep_results.json")


def dataset_id():
    """Which of the 5 G2 datasets trained this body (W1,b1,W2,b2)? Held-out = zoo models 7-9."""
    from pathlib import Path
    say("dataset identification from the shared body (G2 zoos)")
    dss = ["mnist", "fmnist", "kmnist", "emnist_letters", "emnist_balanced"]
    body = 784 * 128 + 128 + 128 * 64 + 64
    Xs, ys, runs = [], [], []
    per = 4 if SMOKE else 20
    for i, ds in enumerate(dss):
        z = torch.load(paths.DATASETS_WORK / "ckpt" / f"zoo_{ds}.pt", map_location="cpu", weights_only=False)
        S = z["snapshots"]
        pick = torch.linspace(0, S.shape[1] - 1, per).long()
        Xs.append(S[:, pick, :body].reshape(-1, body).clone()); ys += [i] * (S.shape[0] * per)
        runs += list(np.repeat(np.arange(S.shape[0]), per))
        del z, S
    X = torch.cat(Xs); y = np.array(ys); runs = np.array(runs)
    pad = torch.zeros(X.shape[0], 64 * 10 + 10)          # stats/spectral helpers expect a full vector
    Vf = torch.cat([X, pad], 1)
    F_ = dict(raw=X, stats=chunked(lambda W: stats_feats(W, ("W1", "b1", "W2", "b2")), Vf),
              spectral=chunked(lambda W: spectral_feats(W, (("W1", 32), ("W2", 32))), Vf),
              random=torch.randn(X.shape[0], 256, generator=torch.Generator().manual_seed(7)))
    tr = runs < 7; te = ~tr
    from sklearn.linear_model import LogisticRegression
    out = dict(datasets=dss, n_train=int(tr.sum()), n_test=int(te.sum()), chance=0.2, acc={})
    for name, Fx in F_.items():
        Fx = Fx.float()
        if name == "raw":
            Pp = pca_fit(Fx[torch.as_tensor(tr)], 64)
            Fx = Pp(Fx)
        Fx = Fx.numpy()
        mu, sd = Fx[tr].mean(0), Fx[tr].std(0) + 1e-8
        clf = LogisticRegression(max_iter=3000).fit((Fx[tr] - mu) / sd, y[tr])
        out["acc"][name] = float((clf.predict((Fx[te] - mu) / sd) == y[te]).mean())
        say(f"  dataset id from {name}: {out['acc'][name]:.3f} (chance 0.200)")
    return out


if __name__ == "__main__":
    main()
