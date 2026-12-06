"""Step 4: judge every generator identically against the trained originals.

Success criterion ("worth it"): generated classifiers reach at least the mean
test accuracy of the 10 trained originals, while costing far less time per
model than training one.

Reported per generator:
  accuracy  - mean / median / min / max test acc; fraction >= zoo mean, >= zoo min
  time      - seconds per generated model (batched and single), generator
              training time, break-even number of models vs. training, both
              excluding and including the cost of training the zoo itself
  novelty   - is it just copying a checkpoint?  (a) distance to the nearest zoo
              checkpoint relative to the distance between two different trained
              runs; (b) max test-prediction agreement with any original, vs. the
              agreement two independently trained originals have with each other
  diversity - mean pairwise prediction agreement among the generated models
  warm-start- time to reach the zoo-mean accuracy when a generated model is
              briefly fine-tuned, vs. training from scratch
"""
from __future__ import annotations

import argparse
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from weightspace.core.mlp import (DEVICE, MLP, Normalizer, OUT_DIR, RESULTS_DIR, Timer, eval_vectors,
                    load_data, load_zoo, model_to_vec, save_json, vec_to_model)

ORDER = None  # filled from the generated-weights folder (OUT_DIR/gen_*.pt)
LABEL = {"pdiff": "A  p-diff (conv AE + latent DiT)",
         "sane_nosel": "B  SANE (KDE, no selection)",
         "sane": "B  SANE (KDE + subsampling)",
         "dit": "C  NNiT-style weight DiT",
         "hyper": "D  Zoo-primed functional hypernet"}


def agreement(P, Q):
    """P [a, N], Q [b, N] predictions -> [a, b] fraction of equal predictions."""
    return torch.stack([(P[i][None] == Q).float().mean(1) for i in range(len(P))])


def finetune_curve(v, d, lr=3e-4, epochs=2, bs=128, eval_every=25):
    """Fine-tune one model with Adam + cosine; test-acc vs pure train time."""
    m = vec_to_model(v.to(DEVICE).float())
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    n = d["xtr"].shape[0]; spe = n // bs
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * spe)
    t, step, curve = 0.0, 0, []
    curve.append((0.0, eval_vectors(model_to_vec(m)[None], d["xte"], d["yte"]).item()))
    for _ in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        for i in range(spe):
            with Timer() as tm:
                idx = perm[i * bs:(i + 1) * bs]
                loss = F.cross_entropy(m(d["xtr"][idx]), d["ytr"][idx])
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            t += tm.elapsed; step += 1
            if step % eval_every == 0:
                curve.append((t, eval_vectors(model_to_vec(m)[None], d["xte"], d["yte"]).item()))
    return curve


def first_time(curve, target):
    for t, a in curve:
        if a >= target:
            return t
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_ft", type=int, default=5)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    d = load_data()
    z = load_zoo()
    zoo_acc = z["test_acc"]
    zoo_mean, zoo_min = zoo_acc.mean().item(), zoo_acc.min().item()
    t_train = float(np.mean(z["train_times"]))
    t_zoo = float(np.sum(z["train_times"]))

    Vall = torch.cat([z["snapshots"].flatten(0, 1), z["finals"]])
    nz = Normalizer(Vall).to(DEVICE)
    ref = nz.norm(Vall.to(DEVICE))
    finals_n = nz.norm(z["finals"].to(DEVICE))
    inter_run = torch.pdist(finals_n).median().item()   # distance between two runs
    _, zoo_pred = eval_vectors(z["finals"].to(DEVICE), d["xte"], d["yte"], return_preds=True)
    A = agreement(zoo_pred, zoo_pred)
    zoo_pair_agree = A[~torch.eye(len(A), dtype=bool)].mean().item()

    # scratch time-to-target from the zoo learning curves
    scratch_ttt = [first_time([(c["time"], c["test"]) for c in cur], zoo_mean)
                   for cur in z["curves"]]
    scratch_ttt = [t if t is not None else t_train for t in scratch_ttt]

    rows, accs, ft_curves = {}, {}, {}
    names = [n for n in (args.only.split(',') if args.only else sorted(p.stem[4:] for p in OUT_DIR.glob('gen_*.pt')))]
    for name in names:
        path = OUT_DIR / f"gen_{name}.pt"
        g = torch.load(path, weights_only=False)
        V, te, tm = g["V"], g["test_acc"], g["timings"]
        accs[name] = te.numpy()
        Vn = nz.norm(V.to(DEVICE))
        dnn = torch.cat([torch.cdist(Vn[i:i + 20], ref).min(1).values
                         for i in range(0, len(Vn), 20)])
        _, gp = eval_vectors(V.to(DEVICE), d["xte"], d["yte"], return_preds=True)
        max_agree_zoo = agreement(gp, zoo_pred).max(1).values
        Ag = agreement(gp, gp)
        gen_pair_agree = Ag[~torch.eye(len(Ag), dtype=bool)].mean().item()
        t_s = tm["sample_time_per_model"]
        be = tm["gen_train_time"] / max(t_train - t_s, 1e-9)
        be_zoo = (tm["gen_train_time"] + t_zoo) / max(t_train - t_s, 1e-9)

        # warm-start: fine-tune the n_ft best-by-validation generated models
        order = g["val_acc"].argsort(descending=True)[:args.n_ft]
        ttts, ft_final = [], []
        ft_curves[name] = []
        for i in order.tolist():
            cur = finetune_curve(V[i], d)
            ft_curves[name].append(cur)
            tt = first_time(cur, zoo_mean)
            ttts.append(None if tt is None else tt + t_s)
            ft_final.append(cur[-1][1])
        reached = [t for t in ttts if t is not None]
        best_val_idx = int(g["val_acc"].argmax())
        rows[name] = dict(
            label=LABEL.get(name, name), n=len(te),
            test_mean=te.mean().item(), test_median=te.median().item(),
            test_min=te.min().item(), test_max=te.max().item(), test_std=te.std().item(),
            frac_ge_zoo_mean=(te >= zoo_mean).float().mean().item(),
            frac_ge_zoo_min=(te >= zoo_min).float().mean().item(),
            best_by_val_test=te[best_val_idx].item(),
            sec_per_model=t_s, sec_single=tm["sample_time_single"],
            speedup_vs_training=t_train / t_s,
            gen_train_time=tm["gen_train_time"],
            break_even_models=be, break_even_models_incl_zoo=be_zoo,
            nn_dist_over_inter_run=(dnn / inter_run).mean().item(),
            max_pred_agree_with_original=max_agree_zoo.mean().item(),
            gen_pairwise_agree=gen_pair_agree,
            ft_reach_frac=len(reached) / len(ttts),
            ft_time_to_zoo_mean=float(np.mean(reached)) if reached else None,
            ft_final_acc=float(np.mean(ft_final)),
        )
        r = rows[name]
        print(f"{name:11s} mean {r['test_mean']:.4f} min {r['test_min']:.4f} "
              f"max {r['test_max']:.4f} >=zoo {r['frac_ge_zoo_mean']:.2f} | "
              f"{r['sec_per_model']:.3f}s/model ({r['speedup_vs_training']:.0f}x) "
              f"BE {r['break_even_models']:.0f} | nn/inter {r['nn_dist_over_inter_run']:.2f} "
              f"agree {r['max_pred_agree_with_original']:.3f} div {r['gen_pairwise_agree']:.3f} "
              f"| ft->{r['ft_final_acc']:.4f} ttt {r['ft_time_to_zoo_mean']}", flush=True)

    summary = dict(zoo=dict(n=len(zoo_acc), test_mean=zoo_mean, test_min=zoo_min,
                            test_max=zoo_acc.max().item(), test_std=zoo_acc.std().item(),
                            train_time_per_model=t_train, train_time_total=t_zoo,
                            pairwise_pred_agree=zoo_pair_agree,
                            scratch_time_to_zoo_mean=float(np.mean(scratch_ttt)),
                            inter_run_dist=inter_run),
                   generators=rows, ft_curves=ft_curves)
    save_json(summary, RESULTS_DIR / "comparison.json")
    plot(summary, accs, zoo_acc.numpy(), names)


def plot(summary, accs, zoo_acc, names):
    rows = summary["generators"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    data = [zoo_acc] + [accs[n] for n in names]
    labels = ["trained\noriginals"] + [rows[n]["label"].split("(")[0].strip() for n in names]
    ax[0].boxplot(data, showfliers=True)
    ax[0].set_xticks(range(1, len(labels) + 1), labels, rotation=20, ha="right", fontsize=8)
    ax[0].axhline(summary["zoo"]["test_mean"], color="k", ls="--", lw=1, label="zoo mean")
    ax[0].set_ylabel("test accuracy"); ax[0].set_title("Generated vs trained classifiers")
    ax[0].legend()
    lo = min(np.percentile(a, 5) for a in data)
    ax[0].set_ylim(max(0.0, lo - 0.02), 0.905)

    t_train = summary["zoo"]["train_time_per_model"]
    ax[1].scatter([t_train], [summary["zoo"]["test_mean"]], s=80, c="k", marker="s",
                  label="train from scratch")
    for n in names:
        r = rows[n]
        ax[1].scatter([r["sec_per_model"]], [r["test_mean"]], s=60, label=r["label"])
    ax[1].set_xscale("log"); ax[1].set_xlabel("seconds per model (log)")
    ax[1].set_ylabel("mean test accuracy"); ax[1].set_title("Cost vs quality")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "comparison.png", dpi=130)


if __name__ == "__main__":
    main()
