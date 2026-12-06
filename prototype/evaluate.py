"""Step 5b: evaluation and figures.

Metrics:
  1. Accuracy distribution: zoo vs generated vs random-init.
  2. Novelty (anti-memorization): IoU of wrong-prediction sets between each
     generated model and every zoo model; report max similarity per generated
     model and plot accuracy vs max-similarity.
  3. Latent-space structure: UMAP of the autoencoder latents colored by accuracy,
     with generated latents overlaid.
  4. Ablation: contrastive vs reconstruction-only (pass two tags).
  5. Latent-space interpolation between two good zoo models.

Run after generate.py has produced results/generated_<tag>.pt for each tag.
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from autoencoder import ContrastiveAutoencoder
from config import CKPT_DIR, DEVICE, RESULTS_DIR, ZOO_ALIGNED
from generate import _test_set, eval_weight_vector
from model import SmallMLP, flatten_model


def iou_wrong(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return inter / union if union > 0 else 0.0


def zoo_wrong_masks(W, X, y, device):
    accs, wrongs = [], []
    for i in range(W.shape[0]):
        a, w = eval_weight_vector(W[i].to(device), X, y, device)
        accs.append(a); wrongs.append(w)
    return np.array(accs), np.stack(wrongs)


def random_init_accs(k, X, y, device, seed=123):
    torch.manual_seed(seed)
    accs = []
    for _ in range(k):
        a, _ = eval_weight_vector(flatten_model(SmallMLP()).to(device), X, y, device)
        accs.append(a)
    return np.array(accs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["contrastive"],
                    help="tags to evaluate/compare, e.g. contrastive recononly")
    args = ap.parse_args()
    device = DEVICE
    X, y = _test_set(device)

    blob = torch.load(ZOO_ALIGNED, weights_only=False)
    W_zoo_aligned = blob["weights_aligned"].float()
    W_zoo_raw = blob["weights"].float()
    zoo_acc = np.asarray(blob["test_acc"], dtype=float)
    print("Computing zoo wrong-prediction masks...")
    _, zoo_wrong = zoo_wrong_masks(W_zoo_raw, X, y, device)

    rand_acc = random_init_accs(50, X, y, device)
    print(f"random-init acc: mean={rand_acc.mean():.4f}")

    summary = {}
    # ---- per-tag: accuracy dist + novelty ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for tag in args.tags:
        g = torch.load(RESULTS_DIR / f"generated_{tag}.pt", weights_only=False)
        gacc = np.asarray(g["acc"]); gwrong = g["wrong"]
        # novelty: max IoU to any zoo model
        max_sim = np.array([max(iou_wrong(gwrong[i], zoo_wrong[j])
                                for j in range(zoo_wrong.shape[0]))
                            for i in range(gwrong.shape[0])])
        summary[tag] = dict(gen_acc_mean=float(gacc.mean()),
                            gen_acc_max=float(gacc.max()),
                            gen_acc_std=float(gacc.std()),
                            mean_max_sim=float(max_sim.mean()))
        axes[0].hist(gacc, bins=20, alpha=0.5, label=f"generated ({tag})")
        axes[1].scatter(max_sim, gacc, alpha=0.6, label=tag, s=20)

    axes[0].hist(zoo_acc, bins=20, alpha=0.5, label="zoo", color="gray")
    axes[0].axvline(rand_acc.mean(), color="red", ls="--",
                    label=f"random init ({rand_acc.mean():.2f})")
    axes[0].set_xlabel("test accuracy"); axes[0].set_ylabel("count")
    axes[0].set_title("Accuracy distribution"); axes[0].legend()
    axes[1].set_xlabel("max IoU-of-wrong to zoo (similarity)")
    axes[1].set_ylabel("test accuracy")
    axes[1].set_title("Novelty vs accuracy (upper-left = good)")
    axes[1].legend()
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "accuracy_and_novelty.png", dpi=130)
    print(f"saved -> {RESULTS_DIR / 'accuracy_and_novelty.png'}")

    # ---- UMAP of latent space (first tag's autoencoder) ----
    try:
        import umap
        tag0 = args.tags[0]
        ablob = torch.load(CKPT_DIR / f"autoencoder_{tag0}.pt", weights_only=False)
        Z = ablob["Z"].numpy()
        ae = ContrastiveAutoencoder(input_dim=ablob["mean"].shape[1],
                                    latent=ablob["latent"]).to(device)
        ae.load_state_dict(ablob["state_dict"]); ae.eval()
        g = torch.load(RESULTS_DIR / f"generated_{tag0}.pt", weights_only=False)
        with torch.no_grad():
            Wn = ((g["W_gen"].to(device) - ablob["mean"].to(device))
                  / ablob["std"].to(device))
            Zg = ae.encode(Wn).cpu().numpy()
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0)
        allz = reducer.fit_transform(np.concatenate([Z, Zg], 0))
        zp, gp = allz[:len(Z)], allz[len(Z):]
        plt.figure(figsize=(7, 6))
        sc = plt.scatter(zp[:, 0], zp[:, 1], c=zoo_acc, cmap="viridis",
                         s=25, label="zoo")
        plt.colorbar(sc, label="zoo test accuracy")
        plt.scatter(gp[:, 0], gp[:, 1], c="red", marker="x", s=40,
                    label="generated")
        plt.title(f"UMAP of latent space ({tag0})"); plt.legend()
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / f"umap_{tag0}.png", dpi=130)
        print(f"saved -> {RESULTS_DIR / f'umap_{tag0}.png'}")
    except Exception as e:
        print("UMAP step skipped:", e)

    # ---- interpolation (first tag) ----
    try:
        tag0 = args.tags[0]
        ablob = torch.load(CKPT_DIR / f"autoencoder_{tag0}.pt", weights_only=False)
        ae = ContrastiveAutoencoder(input_dim=ablob["mean"].shape[1],
                                    latent=ablob["latent"]).to(device)
        ae.load_state_dict(ablob["state_dict"]); ae.eval()
        mean = ablob["mean"].to(device); std = ablob["std"].to(device)
        top2 = np.argsort(zoo_acc)[-2:]
        with torch.no_grad():
            # mean/std are [1, D], so subtracting a [D] vector already yields [1, D]
            wa = (W_zoo_aligned[top2[0]].to(device) - mean) / std
            wb = (W_zoo_aligned[top2[1]].to(device) - mean) / std
            za = ae.encode(wa); zb = ae.encode(wb)
            lams = np.linspace(0, 1, 11)
            iacc = []
            for lam in lams:
                z = (1 - lam) * za + lam * zb
                w = (ae.decode(z) * std + mean)[0]
                a, _ = eval_weight_vector(w, X, y, device)
                iacc.append(a)
        plt.figure(figsize=(7, 5))
        plt.plot(lams, iacc, "o-")
        plt.axhline(zoo_acc[top2].mean(), color="gray", ls="--",
                    label="endpoint mean acc")
        plt.xlabel("interpolation λ (z_A → z_B)"); plt.ylabel("test accuracy")
        plt.title(f"Latent interpolation between two good models ({tag0})")
        plt.legend(); plt.tight_layout()
        plt.savefig(RESULTS_DIR / f"interpolation_{tag0}.png", dpi=130)
        print(f"saved -> {RESULTS_DIR / f'interpolation_{tag0}.png'}")
        summary[args.tags[0]]["interp_min_acc"] = float(min(iacc))
    except Exception as e:
        print("Interpolation step skipped:", e)

    # ---- summary table ----
    print("\n================ SUMMARY ================")
    print(f"zoo:         acc mean={zoo_acc.mean():.4f} max={zoo_acc.max():.4f}")
    print(f"random init: acc mean={rand_acc.mean():.4f}")
    for tag, s in summary.items():
        print(f"[{tag}] gen acc mean={s['gen_acc_mean']:.4f} "
              f"max={s['gen_acc_max']:.4f} std={s['gen_acc_std']:.4f} | "
              f"mean max-sim(novelty)={s['mean_max_sim']:.4f}"
              + (f" | interp min acc={s.get('interp_min_acc', float('nan')):.4f}"
                 if 'interp_min_acc' in s else ""))
    import json
    (RESULTS_DIR / "summary.json").write_text(json.dumps(
        {"zoo_acc_mean": float(zoo_acc.mean()),
         "zoo_acc_max": float(zoo_acc.max()),
         "random_acc_mean": float(rand_acc.mean()),
         "tags": summary}, indent=2))
    print(f"\nsaved -> {RESULTS_DIR / 'summary.json'}")


if __name__ == "__main__":
    main()
