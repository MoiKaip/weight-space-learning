"""Step 3: a merge generator. Given two parents' weights, write one merged network.

Input sequence:  A's 586 neuron tokens  +  B's 586 tokens  +  596 learned output slots
                 (each token: 256 weight values -> width d, plus (layer, neuron, chunk)
                 position and a role embedding: parent A / parent B / output)
Network:         `depth` pre-LN transformer blocks over all 1,768 tokens, so every output
                 neuron can read any neuron of either parent.
Output:          the output slots -> 256 values each -> the merged 784-128-64-20 network.
                 With --residual (default) the network predicts a correction to the naive
                 merge, so it starts exactly at 'average the hidden layers, stack the heads'.

Training objectives (mixable):
  --w_reg   match the trained merge C_ij of the same parents (standardized-weight MSE)
  --w_ce    20-way cross-entropy of the generated merge on union training images
  --w_kd    distillation: on digits the merge must reproduce ITS OWN parent A's
            probabilities, on clothing its own parent B's (this is what should make it
            depend on the parents instead of collapsing to one network)
Evaluated on 64 pairs of parents it never saw (meval.evaluate), then fine-tuned briefly.
"""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from weightspace.core.mlp_kclass import (CKPT, DEVICE, Block, Normalizer, Timer, detokenize, forward, load_data, log_result,
                     naive_merge, positions, token_mask, tokenize, train_batched)
from weightspace.generalization.merging.evaluate import evaluate


class MergeNet(nn.Module):
    def __init__(self, d=256, depth=6, heads=8):
        super().__init__()
        self.inp = nn.Linear(256, d)
        self.layer, self.neuron, self.chunk, self.role = (nn.Embedding(3, d), nn.Embedding(128, d),
                                                          nn.Embedding(4, d), nn.Embedding(3, d))
        self.base = nn.Parameter(torch.zeros(596, d))
        for k, nm in ((10, "p10"), (20, "p20")):
            for t, a in zip(positions(k), ("l", "n", "c")):
                self.register_buffer(f"{nm}{a}", t, persistent=False)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 256)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def pos(self, nm):
        return self.layer(getattr(self, nm + "l")) + self.neuron(getattr(self, nm + "n")) + self.chunk(getattr(self, nm + "c"))

    def forward(self, TA, TB):
        M = TA.shape[0]
        r = self.role.weight
        hA = self.inp(TA) + self.pos("p10") + r[0]
        hB = self.inp(TB) + self.pos("p10") + r[1]
        hO = (self.base + self.pos("p20") + r[2])[None].expand(M, -1, -1)
        h = torch.cat([hA, hB, hO], 1)
        for b in self.blocks:
            h = b(h)
        return self.head(self.norm(h[:, -596:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--M", type=int, default=8)          # merges per step
    ap.add_argument("--img_bs", type=int, default=256)   # images per domain per step
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--w_reg", type=float, default=0.0)
    ap.add_argument("--w_ce", type=float, default=1.0)
    ap.add_argument("--w_kd", type=float, default=1.0)
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--residual", type=int, default=1)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    torch.manual_seed(0)
    say = lambda s: print(s, flush=True)

    d = load_data()
    mn, fm, un = d["mn"], d["fm"], d["un"]
    z = torch.load(CKPT / "zoo.pt", weights_only=False)
    pz = torch.load(CKPT / "pairs.pt", weights_only=False)
    A, B = z["A"].to(DEVICE), z["B"].to(DEVICE)
    tr, te = pz["train_pairs"].to(DEVICE), pz["test_pairs"]
    Ctr = pz["Cij"][:512].to(DEVICE)
    nzA, nzB, nzC = Normalizer(z["A"], 10), Normalizer(z["B"], 10), Normalizer(pz["Cij"][:512], 20)
    m10, m20 = token_mask(10).to(DEVICE), token_mask(20).to(DEVICE)

    net = MergeNet(a.d, a.depth).to(DEVICE)
    say(f"MergeNet params {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.0)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)

    def merge(Ai, Bj):
        """parent weight rows -> merged raw weights (differentiable) and normalized tokens."""
        TA = tokenize(nzA.norm(Ai), 10) * m10
        TB = tokenize(nzB.norm(Bj), 10) * m10
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
            out = net(TA, TB).float()
        if a.residual:
            out = out + tokenize(nzC.norm(naive_merge(Ai, Bj)), 20)
        out = out * m20
        return nzC.denorm(detokenize(out, 20)), out

    @torch.no_grad()
    def make(pairs, bs=32):
        net.eval()
        out = torch.cat([merge(A[pairs[i:i + bs, 0].to(DEVICE)], B[pairs[i:i + bs, 1].to(DEVICE)])[0]
                         for i in range(0, len(pairs), bs)])
        net.train()
        return out

    log, t0 = [], time.perf_counter()
    with Timer() as tt:
        for step in range(1, a.steps + 1):
            pi = torch.randint(0, len(tr), (a.M,), device=DEVICE)
            Ai, Bj = A[tr[pi, 0]], B[tr[pi, 1]]
            W, tok = merge(Ai, Bj)
            loss, parts = 0.0, {}
            if a.w_reg:
                tgt = tokenize(nzC.norm(Ctr[pi]), 20) * m20
                parts["reg"] = ((tok - tgt) ** 2).sum() / (m20.sum() * a.M)
                loss = loss + a.w_reg * parts["reg"]
            if a.w_ce or a.w_kd:
                im = torch.randint(0, len(mn["xtr"]), (a.img_bs,), device=DEVICE)
                ifm = torch.randint(0, len(fm["xtr"]), (a.img_bs,), device=DEVICE)
                x = torch.cat([mn["xtr"][im], fm["xtr"][ifm]])
                y = torch.cat([mn["ytr"][im], fm["ytr"][ifm] + 10])
                lg = forward(W, x, 20)                                   # [M, 2*img_bs, 20]
                if a.w_ce:
                    parts["ce"] = F.cross_entropy(lg.reshape(-1, 20), y.repeat(a.M))
                    loss = loss + a.w_ce * parts["ce"]
                if a.w_kd:
                    with torch.no_grad():
                        tA = forward(Ai, x[:a.img_bs], 10) / a.T
                        tB = forward(Bj, x[a.img_bs:], 10) / a.T
                    kl = lambda s, t: F.kl_div(F.log_softmax(s / a.T, -1), F.log_softmax(t, -1), log_target=True,
                                               reduction="batchmean") * a.T ** 2
                    parts["kd"] = (kl(lg[:, :a.img_bs, :10].reshape(-1, 10), tA.reshape(-1, 10)) +
                                   kl(lg[:, a.img_bs:, 10:].reshape(-1, 10), tB.reshape(-1, 10))) / 2
                    loss = loss + a.w_kd * parts["kd"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sch.step()
            if step % 250 == 0 or step == 20:
                say(f"step {step} " + " ".join(f"{k} {v.item():.4f}" for k, v in parts.items()) +
                    f"  ({time.perf_counter() - t0:.0f}s)")
            if step % 1000 == 0 or step == a.steps:
                Vte = make(te[:16])
                acc = ((torch.stack([forward(Vte[i:i + 1], un["xva"], 20)[0].argmax(-1) for i in range(16)]) == un["yva"]).float().mean(1))
                log.append(dict(step=step, val_mean=acc.mean().item(), val_min=acc.min().item()))
                say(f"  [step {step}] union VAL acc of 16 test-pair merges: mean {acc.mean():.4f} min {acc.min():.4f}")
    gen_time = tt.elapsed
    torch.save(dict(model=net.state_dict(), args=vars(a)), CKPT / f"gen_{a.tag}.pt")

    make(te[:4])                                                        # warm-up
    with Timer() as t1:
        make(te[:1])
    with Timer() as tb:
        G = make(te)
    G = G.cpu()
    te_l = te.tolist()
    rec = dict(name=a.tag, kind="generator", note=a.note, config=vars(a), log=log, gen_train_time=gen_time,
               time_per_model=tb.elapsed / len(te), time_single=t1.elapsed)
    log_result(dict(rec, **evaluate(G, te_l, z["A"], z["B"])))
    torch.save(dict(V=G, pairs=te), CKPT / f"merges_{a.tag}.pt")
    for steps in (100, 300, 1000):
        V, t = train_batched(G, un["xtr"], un["ytr"], 20, steps, seed=50 + steps)
        log_result(dict(name=f"{a.tag}_ft_{steps}", kind="generator+ft", note=f"{a.tag} merges + {steps} steps of joint training",
                        steps=steps, base=a.tag, time_per_model=tb.elapsed / len(te) + t / len(te), **evaluate(V, te_l, z["A"], z["B"])))


if __name__ == "__main__":
    main()
