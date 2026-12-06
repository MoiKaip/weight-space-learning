"""G3, step 2: one zoo file per experimental condition (symmetry handling x zoo size).

Symmetry handling (applied to every model's final weights; each run's snapshots get the
same permutation as its final, exactly as in G1):
  raw      no symmetry handling at all
  sort     reference-free canonical order: hidden-1 units sorted by the L2 norm of their
           incoming weights + bias (largest first), then hidden-2 units likewise
  wm       Git Re-Basin weight matching of every model to model 0 (= original 0) - G1 default
  wmscale  positive-scaling canonicalisation first (every hidden unit's incoming weights +
           bias rescaled to norm 1, outgoing weights multiplied by the same factor: exact for
           ReLU), then weight matching on the canonicalised weights
Zoo size: wm10 = models 0-9 (exactly the G1 originals), wm50 = models 0-49, others 200.
Every file keeps test_acc/train_times of the ORIGINAL 10, so every run is still scored
against the same bar (0.89027).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from weightspace import paths
from weightspace.core.alignment import apply_perm, weight_matching  # noqa: E402
from weightspace.core.mlp import DEVICE, eval_vectors, load_data, pack, unpack  # noqa: E402

WORK = paths.ZOO_SCALE_WORK            # zoo200_raw.pt in, one folder per condition out
RES = paths.ZOO_SCALE_RESULTS          # conditions.json
G1_ZOO = paths.WORK_DIR / "generation" / "families" / "checkpoints" / "zoo.pt"   # the 10 G1 originals


def scale_canon(V):
    """Exact positive-rescaling canonical form for a ReLU MLP: each hidden unit's
    [incoming weights, bias] gets norm 1; its outgoing weights absorb the factor."""
    p = {k: v.clone().double() for k, v in unpack(V).items()}
    s1 = torch.cat([p["W1"], p["b1"][..., None]], -1).norm(dim=-1)          # [..., 128]
    p["W1"] = p["W1"] / s1[..., None]; p["b1"] = p["b1"] / s1
    p["W2"] = p["W2"] * s1[..., None, :]
    s2 = torch.cat([p["W2"], p["b2"][..., None]], -1).norm(dim=-1)          # [..., 64]
    p["W2"] = p["W2"] / s2[..., None]; p["b2"] = p["b2"] / s2
    p["W3"] = p["W3"] * s2[..., None, :]
    return pack({k: v.float() for k, v in p.items()})


def sort_perm(v):
    p = unpack(v[None])
    P1 = torch.cat([p["W1"][0], p["b1"][0][:, None]], 1).norm(dim=1).argsort(descending=True)
    W2 = p["W2"][0][:, P1]
    P2 = torch.cat([W2, p["b2"][0][:, None]], 1).norm(dim=1).argsort(descending=True)
    return P1, P2


def interp_stats(F_, d, pairs):
    out = []
    ts = torch.linspace(0, 1, 11)
    for a, b in pairs:
        V = torch.stack([(1 - t) * F_[a] + t * F_[b] for t in ts])
        out.append(eval_vectors(V.to(DEVICE), d["xte"], d["yte"]).tolist())
    return out


ONLY = set(sys.argv[1:])


def main():
    d = load_data()
    z = torch.load(WORK / "zoo200_raw.pt", weights_only=False)
    F0, S0 = z["finals"].float(), z["snapshots"]
    orig = torch.load(G1_ZOO, weights_only=False)
    base = dict(test_acc=orig["test_acc"], val_acc=orig["val_acc"], train_times=orig["train_times"], curves=orig["curves"],
                zoo_test_acc=z["test_acc"], original=z["original"], seeds=z["seeds"])
    pairs = [(0, i) for i in range(1, 21)]
    summary = {}

    def save(name, F_, S_, ids, sym):
        if ONLY and name not in ONLY:
            return
        cond = WORK / name
        (cond / "checkpoints").mkdir(parents=True, exist_ok=True)
        (cond / "outputs").mkdir(parents=True, exist_ok=True)
        acc_check = eval_vectors(F_.to(DEVICE), d["xte"], d["yte"])
        assert (acc_check - z["test_acc"][ids]).abs().max() < 1e-5, f"{name}: symmetry transform changed a function"
        F_, S_ = F_.clone(), S_.float().clone()     # clone: never save a view of the 200-model storage
        torch.save(dict(base, finals=F_, snapshots=S_, model_ids=ids, n_models=len(ids), symmetry=sym),
                   cond / "checkpoints" / "zoo_aligned.pt")
        dist = torch.cdist(F_[:50], F_[:50])
        iu = torch.triu_indices(min(50, len(F_)), min(50, len(F_)), 1)
        summary[name] = dict(n_models=len(ids), symmetry=sym, training_vectors=len(ids) * (S_.shape[1] + 1),
                             mean_pair_dist=dist[iu[0], iu[1]].mean().item(),
                             interp=interp_stats(F_, d, [p for p in pairs if p[1] < len(F_)]))
        print(f"{name}: {len(ids)} models, mean pairwise distance {summary[name]['mean_pair_dist']:.1f}, "
              f"midpoint acc {torch.tensor([c[5] for c in summary[name]['interp']]).mean():.4f}", flush=True)

    ids = list(range(200))
    save("raw200", F0, S0, ids, "none")
    # sort
    Fs, Ss = [], []
    for i in ids:
        P1, P2 = sort_perm(F0[i])
        Fs.append(apply_perm(F0[i][None], P1, P2)[0]); Ss.append(apply_perm(S0[i].float(), P1, P2))
    save("sort200", torch.stack(Fs), torch.stack(Ss), ids, "sort")
    # weight matching
    Fw, Sw = [F0[0]], [S0[0].float()]
    for i in ids[1:]:
        P1, P2 = weight_matching(F0[0], F0[i])
        Fw.append(apply_perm(F0[i][None], P1, P2)[0]); Sw.append(apply_perm(S0[i].float(), P1, P2))
    Fw, Sw = torch.stack(Fw), torch.stack(Sw)
    save("wm200", Fw, Sw, ids, "weight matching")
    save("wm50", Fw[:50], Sw[:50], ids[:50], "weight matching")
    save("wm10", Fw[:10], Sw[:10], ids[:10], "weight matching")
    # scale canonicalisation + weight matching
    Fc = scale_canon(F0)
    Sc = torch.stack([scale_canon(S0[i].float()) for i in ids])
    Fk, Sk = [Fc[0]], [Sc[0]]
    for i in ids[1:]:
        P1, P2 = weight_matching(Fc[0], Fc[i])
        Fk.append(apply_perm(Fc[i][None], P1, P2)[0]); Sk.append(apply_perm(Sc[i], P1, P2))
    save("wmscale200", torch.stack(Fk), torch.stack(Sk), ids, "scale canonicalisation + weight matching")
    # activation matching (Git Re-Basin's data-based variant): align hidden units by the
    # correlation of their activations on 20,000 training images instead of their weights
    from weightspace.core.mlp_kclass import activation_matching
    xa = d["xtr"][torch.randperm(len(d["xtr"]), generator=torch.Generator().manual_seed(5))[:20000].to(DEVICE)]
    Fa, Sa = [F0[0]], [S0[0].float()]
    for i in ids[1:]:
        P1, P2 = activation_matching(F0[0], F0[i], 10, xa)
        Fa.append(apply_perm(F0[i][None], P1, P2)[0]); Sa.append(apply_perm(S0[i].float(), P1, P2))
    save("am200", torch.stack(Fa), torch.stack(Sa), ids, "activation matching")
    RES.mkdir(parents=True, exist_ok=True)
    old = json.loads((RES / "conditions.json").read_text()) if (RES / "conditions.json").exists() else {}
    old.update(summary)
    (RES / "conditions.json").write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
