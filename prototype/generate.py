"""Step 5a: generation pipeline.

Sample latents from the trained diffusion model, decode them through the
autoencoder, undo the weight normalization, rebuild SmallMLPs, and evaluate each
generated model on the FashionMNIST test set. Also records each generated model's
per-example wrong-prediction mask (for the IoU novelty metric in evaluate.py).
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from autoencoder import ContrastiveAutoencoder
from config import DEVICE, RESULTS_DIR
from diffusion import DDPM, DenoisingMLP
from model import model_from_vector


@torch.no_grad()
def _test_set(device):
    from torchvision import datasets, transforms
    from config import RAW_DIR
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize((0.2860,), (0.3530,))])
    ds = datasets.FashionMNIST(str(RAW_DIR), train=False, download=True, transform=tf)
    X = torch.stack([ds[i][0] for i in range(len(ds))]).reshape(len(ds), -1).to(device)
    y = torch.tensor([ds[i][1] for i in range(len(ds))], dtype=torch.long).to(device)
    return X, y


@torch.no_grad()
def eval_weight_vector(vec, X, y, device, batch=4096):
    """Return (accuracy, wrong_mask bool[len(y)]) for a flat weight vector."""
    model = model_from_vector(vec, device=device).eval()
    preds = []
    for i in range(0, X.shape[0], batch):
        preds.append(model(X[i:i + batch]).argmax(1))
    preds = torch.cat(preds)
    wrong = (preds != y)
    return (~wrong).float().mean().item(), wrong.cpu().numpy()


@torch.no_grad()
def generate(diff_ckpt, n=100, seed=0, scale=1.0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = DEVICE
    dblob = torch.load(diff_ckpt, weights_only=False)
    tag = dblob["tag"]
    ablob = torch.load(dblob["ae_ckpt"], weights_only=False)

    # rebuild autoencoder
    ae = ContrastiveAutoencoder(input_dim=ablob["mean"].shape[1],
                                latent=ablob["latent"]).to(device)
    ae.load_state_dict(ablob["state_dict"]); ae.eval()
    w_mean = ablob["mean"].to(device); w_std = ablob["std"].to(device)

    # rebuild diffusion
    dn = DenoisingMLP(latent_dim=dblob["latent_dim"]).to(device)
    dn.load_state_dict(dblob["state_dict"]); dn.eval()
    ddpm = DDPM(T=dblob["T"], device=device)
    zmean = dblob["zmean"].to(device); zstd = dblob["zstd"].to(device)

    # sample latents -> un-standardize -> decode -> un-normalize weights
    zn = ddpm.sample(dn, n, dblob["latent_dim"])
    z = zn * zstd + zmean
    x = ae.decode(z)
    W_gen = (x * w_std + w_mean).cpu()                 # [n, D] raw weight vectors

    X, y = _test_set(device)
    accs, wrongs = [], []
    for i in range(n):
        a, wmask = eval_weight_vector(W_gen[i].to(device), X, y, device)
        accs.append(a); wrongs.append(wmask)
    accs = np.array(accs)
    print(f"[gen:{tag}] {n} models  acc mean={accs.mean():.4f} "
          f"max={accs.max():.4f} min={accs.min():.4f}")

    out = RESULTS_DIR / f"generated_{tag}.pt"
    torch.save({
        "W_gen": W_gen, "acc": accs, "wrong": np.stack(wrongs),
        "tag": tag, "diff_ckpt": str(diff_ckpt),
    }, out)
    print(f"[gen:{tag}] saved -> {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diff_ckpt", type=str, required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    generate(args.diff_ckpt, n=args.n, seed=args.seed)


if __name__ == "__main__":
    main()
