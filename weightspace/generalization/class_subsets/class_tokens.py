"""Step 2: class tokens - what a trained network "does" for each class, per zoo member.

For every zoo network n of dataset d and every class c of d, take the training images of c
that n predicts as c with probability >= THR (0.98; if fewer than MIN_N qualify, the MIN_N
most confident). From those images (at most CAP_N) record:

  input-space features (shared standardization, comparable across datasets)
    proto   mean image                                            784
    spread  per-pixel std                                         784
    sal     mean gradient of log p(c) w.r.t. the image: the        784
            input pattern that turns this class "on" in n
  hidden features (n's own neuron order; zoo members of one dataset are aligned to member 0)
    h1, h2  mean hidden activations                               128, 64
    w3, b3  n's output weights for c                              64, 1
    contrib w3 * h2 - which layer-2 neurons drive the class        64
  confidence
    conf    [fraction of c's images that clear THR, mean p(c) on them]   2

Shapes: feat[name] = [103 classes, 10 networks, dim]. Also stored: EX exemplar images per
class (32 training images the zoo ensemble is >= THR confident about, shared
standardization, fp16) - the HyperTransformer-style "support set" the staged generator
pushes through the layers it has just generated.

Run for the un-fine-tuned zoo (tokens_unft.pt, what generators train on) and the
fine-tuned zoo (tokens_ft.pt, for the ablation).
"""
from __future__ import annotations

import torch

from weightspace.generalization.class_subsets.common import (C, CLASSES, DATASETS, DEVICE, DS_OFF, DS_ORDER, N_ZOO, WORK, acts, bank, say, unpack, zoo_ft,
                      zoo_unft)

THR, MIN_N, CAP_N, N_EX = 0.98, 32, 1000, 32


def class_feats(B, V, di, k, rows_by_class, P):
    """V [1, D] one network; P [N_ds, k] its probabilities on the dataset's training rows."""
    out = {n: [] for n in ("proto", "spread", "sal", "h1", "h2", "w3", "b3", "contrib", "conf")}
    p = unpack(V, k)
    for c in range(k):
        r, pc = rows_by_class[c]
        prob = P[pc, c]
        sel = torch.nonzero(prob >= THR).squeeze(1)
        frac = len(sel) / max(1, len(r))
        if len(sel) < MIN_N:
            sel = prob.topk(min(MIN_N, len(prob))).indices
        if len(sel) > CAP_N:
            sel = sel[torch.randperm(len(sel), device=DEVICE, generator=torch.Generator(device=DEVICE).manual_seed(c))[:CAP_N]]
        idx = r[sel]
        xg = B.xg(idx, "tr")
        xd = B.g_to_d(xg, di).requires_grad_(True)
        h1, h2, lg = acts(V, xd, k)
        lp = lg.log_softmax(-1)[0, :, c]
        g, = torch.autograd.grad(lp.sum(), xd)
        g = g * (B.SD / B.sd_d[di])                    # d log p / d (shared-standardized image)
        out["proto"].append(xg.mean(0)); out["spread"].append(xg.std(0)); out["sal"].append(g.mean(0))
        out["h1"].append(h1[0].mean(0).detach()); out["h2"].append(h2[0].mean(0).detach())
        out["w3"].append(p["W3"][0, c]); out["b3"].append(p["b3"][0, c:c + 1])
        out["contrib"].append(p["W3"][0, c] * h2[0].mean(0).detach())
        out["conf"].append(torch.tensor([frac, prob[sel].mean().item()], device=DEVICE))
    return {n: torch.stack(v) for n, v in out.items()}


def build(src):
    B = bank()
    feat = {}
    EX = torch.zeros(C, N_EX, 784, dtype=torch.float16)
    for di, ds in enumerate(DS_ORDER):
        k = DATASETS[ds]["k"]
        Z = (zoo_unft if src == "unft" else zoo_ft)(ds).to(DEVICE)
        rows = B.ds_rows("tr", di)
        lab = B.L["tr"][rows]
        rows_by_class = [(rows[lab == c], torch.nonzero(lab == c).squeeze(1)) for c in range(k)]
        x = B.xd(rows, "tr", di)
        per, Pens = [], 0
        for n in range(N_ZOO):
            with torch.no_grad():
                P = torch.cat([acts(Z[n:n + 1], x[i:i + 20000], k)[2][0].softmax(-1) for i in range(0, len(x), 20000)])
            Pens = Pens + P / N_ZOO
            per.append(class_feats(B, Z[n:n + 1], di, k, rows_by_class, P))
        for name in per[0]:
            v = torch.stack([f[name] for f in per], 1)          # [k, N_ZOO, dim]
            feat.setdefault(name, torch.zeros(C, N_ZOO, v.shape[-1]))
            feat[name][DS_OFF[di]:DS_OFF[di] + k] = v.detach().cpu()
        g = torch.Generator(device=DEVICE).manual_seed(di)
        for c in range(k):
            r, pc = rows_by_class[c]
            prob = Pens[pc, c]
            sel = torch.nonzero(prob >= THR).squeeze(1)
            sel = sel[torch.randperm(len(sel), device=DEVICE, generator=g)[:N_EX]] if len(sel) >= N_EX else prob.topk(N_EX).indices
            EX[DS_OFF[di] + c] = B.xg(r[sel], "tr").half().cpu()
        del x
        conf = feat["conf"][DS_OFF[di]:DS_OFF[di] + k, :, 0]
        say(f"[{src}/{ds}] fraction of class images at p>={THR}: mean {conf.mean():.3f}, min {conf.min():.3f}")
    torch.save(dict(feat=feat, EX=EX, classes=CLASSES, thr=THR, min_n=MIN_N, cap_n=CAP_N, src=src), WORK / f"tokens_{src}.pt")
    say(f"saved tokens_{src}.pt: " + ", ".join(f"{n}{tuple(v.shape)}" for n, v in feat.items()))


def main():
    for src in ("unft", "ft"):
        build(src)


if __name__ == "__main__":
    main()
