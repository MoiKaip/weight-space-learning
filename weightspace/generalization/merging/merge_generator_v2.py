"""Merge v2, step 2: a merge generator trained on two dataset combinations, tested on the
held-out third (plus the two training combos, on unseen parents).

Same MergeNet as v1. Loss: 20-way cross-entropy on the combo's union images + distillation
from the merge's own two parents (each on its own images). Each step uses one randomly
chosen training combo. --residual 1 corrects the naive merge; 0 writes the network from
nothing (v1 showed this collapses to one network when there is only one combo).
"""
from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn.functional as F

from weightspace.generalization.merging.merge_generator import MergeNet
from weightspace.generalization.merging.pairings import COMBOS, combo_split, data, evaluate_combo, pools, test_pairs
from weightspace.core.mlp_kclass import (CKPT, DEVICE, RES, Normalizer, Timer, detokenize, forward, naive_merge, token_mask, tokenize,
                     train_batched)

LOG2 = RES / "experiments_v2.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--holdout", type=int, required=True, help="index into COMBOS never used for training")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--img_bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--w_kd", type=float, default=1.0)
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--residual", type=int, default=1)
    a = ap.parse_args()
    torch.manual_seed(0)
    say = lambda s: print(s, flush=True)
    d = data()
    P, C = pools()
    Pd = {k: v.to(DEVICE) for k, v in P.items()}
    nzP = {k: Normalizer(v, 10) for k, v in P.items()}
    nzO = Normalizer(C, 20)
    m10, m20 = token_mask(10).to(DEVICE), token_mask(20).to(DEVICE)
    train_combos = [c for i, c in enumerate(COMBOS) if i != a.holdout]
    net = MergeNet().to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.0)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    say(f"train combos {train_combos}, held out {COMBOS[a.holdout]}, residual {a.residual}")

    def merge(c, Ai, Bj):
        TA = tokenize(nzP[c[0]].norm(Ai), 10) * m10
        TB = tokenize(nzP[c[1]].norm(Bj), 10) * m10
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
            out = net(TA, TB).float()
        if a.residual:
            out = out + tokenize(nzO.norm(naive_merge(Ai, Bj)), 20)
        return nzO.denorm(detokenize(out * m20, 20))

    @torch.no_grad()
    def make(c, pairs):
        net.eval()
        pr = torch.as_tensor(pairs)
        out = torch.cat([merge(c, Pd[c[0]][pr[i:i + 32, 0]], Pd[c[1]][pr[i:i + 32, 1]]) for i in range(0, len(pr), 32)])
        net.train()
        return out

    t0, log = time.perf_counter(), []
    with Timer() as tt:
        for step in range(1, a.steps + 1):
            c = train_combos[torch.randint(0, len(train_combos), (1,)).item()]
            i = torch.randint(0, 80, (a.M,), device=DEVICE)
            j = torch.randint(0, 80, (a.M,), device=DEVICE)
            Ai, Bj = Pd[c[0]][i], Pd[c[1]][j]
            W = merge(c, Ai, Bj)
            xa_i = torch.randint(0, len(d[c[0]]["xtr"]), (a.img_bs,), device=DEVICE)
            xb_i = torch.randint(0, len(d[c[1]]["xtr"]), (a.img_bs,), device=DEVICE)
            xa, xb = d[c[0]]["xtr"][xa_i], d[c[1]]["xtr"][xb_i]
            x = torch.cat([xa, xb])
            y = torch.cat([d[c[0]]["ytr"][xa_i], d[c[1]]["ytr"][xb_i] + 10])
            lg = forward(W, x, 20)
            ce = F.cross_entropy(lg.reshape(-1, 20), y.repeat(a.M))
            with torch.no_grad():
                tA, tB = forward(Ai, xa, 10) / a.T, forward(Bj, xb, 10) / a.T
            kl = lambda s, t: F.kl_div(F.log_softmax(s / a.T, -1), F.log_softmax(t, -1), log_target=True, reduction="batchmean") * a.T ** 2
            kd = (kl(lg[:, :a.img_bs, :10].reshape(-1, 10), tA.reshape(-1, 10)) + kl(lg[:, a.img_bs:, 10:].reshape(-1, 10), tB.reshape(-1, 10))) / 2
            loss = ce + a.w_kd * kd
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
            if step % 500 == 0:
                say(f"step {step} {'+'.join(c)} ce {ce.item():.4f} kd {kd.item():.4f}  ({time.perf_counter() - t0:.0f}s)")
            if step % 2000 == 0 or step == a.steps:
                for ci, cc in enumerate(COMBOS):
                    xv, yv, _ = combo_split(cc, "va")
                    Vv = make(cc, test_pairs(ci)[:8])
                    acc = (forward(Vv, xv, 20).argmax(-1) == yv[None]).float().mean(1)
                    log.append(dict(step=step, combo="+".join(cc), val_mean=acc.mean().item(), held_out=ci == a.holdout))
                    say(f"  [step {step}] {'+'.join(cc)}{' (held out)' if ci == a.holdout else ''} VAL {acc.mean():.4f}")
    gen_time = tt.elapsed
    torch.save(dict(model=net.state_dict(), args=vars(a)), CKPT / f"gen2_{a.tag}.pt")
    for ci, c in enumerate(COMBOS):
        te = test_pairs(ci)
        make(c, te[:4])
        with Timer() as tb:
            G = make(c, te)
        base = dict(name=a.tag, kind="generator", held_out=ci == a.holdout, holdout=a.holdout, residual=a.residual,
                    config=vars(a), gen_train_time=gen_time, time_per_model=tb.elapsed / len(te))
        rec = dict(base, **evaluate_combo(G.cpu(), te, c, P), log=log)
        with open(LOG2, "a") as f:
            f.write(json.dumps(rec) + "\n")
        say("LOGGED " + json.dumps({k: v for k, v in rec.items() if not isinstance(v, (list, dict))}))
        x, y, _ = combo_split(c, "tr")
        V, t = train_batched(G.cpu(), x, y, 20, 100, seed=81)
        rec = dict(base, name=f"{a.tag}_ft_100", kind="generator+ft", steps=100, time_per_model=tb.elapsed / len(te) + t / len(te),
                   **evaluate_combo(V, te, c, P))
        with open(LOG2, "a") as f:
            f.write(json.dumps(rec) + "\n")
        say("LOGGED " + json.dumps({k: v for k, v in rec.items() if not isinstance(v, (list, dict))}))


if __name__ == "__main__":
    main()
