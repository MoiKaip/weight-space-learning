"""Cross-dataset head starts: is a generator trained on dataset S useful for dataset T?

For every target T and every 10-class source S != T, take S's generated classifiers
(hypernetwork D6 and plain DiT samples), keep their hidden layers (and the output layer
when T also has 10 classes; otherwise a fresh random output layer), then fine-tune on T
for 1,000 steps exactly like the in-dataset generate-then-fine-tune route.
Compare with T's random_ft_1000 (random start) and dit_ft1000 (T's own generator).
"""
from __future__ import annotations

import argparse

import torch

from weightspace.core.datasets import steps_of, DATASETS, GEN, init_vectors, load, pack, report, train_batched, unpack

SOURCES = ["mnist", "fmnist", "kmnist"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default=",".join(DATASETS))
    ap.add_argument("--steps", type=int, default=1000)
    a = ap.parse_args()
    for T in a.targets.split(","):
        d = load(T)
        k = d["k"]
        for S in SOURCES:
            if S == T:
                continue
            for g in ("hyper_d6", "dit"):
                f = GEN / S / f"{g}.pt"
                if not f.exists():
                    print(f"skip {S}/{g}: not generated yet", flush=True)
                    continue
                V = torch.load(f, weights_only=False)["V"][:100].float()
                p = unpack(V, 10)
                if k != 10:
                    h = unpack(init_vectors(len(V), k, 900), k)
                    p["W3"], p["b3"] = h["W3"], h["b3"]
                V0 = pack(p)
                Vt, t, _, _ = train_batched(V0, d, steps_of(a.steps), lr=3e-4, seed=700)
                report(T, f"xfer_{S}_{g}_ft{a.steps}", Vt,
                       dict(gen_train_time=0.0, sample_time_per_model=t / len(V), sample_time_single=t / len(V), finetune_steps=a.steps),
                       "transfer", config=dict(source=S, generator=g, steps=a.steps, head="kept" if k == 10 else "re-initialized"),
                       note=f"{S} {g} samples as the starting point for {T}, + {a.steps} fine-tuning steps")


if __name__ == "__main__":
    main()
