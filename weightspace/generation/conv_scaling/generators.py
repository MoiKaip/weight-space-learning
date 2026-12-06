"""G4 step 2 (per architecture): the two generator recipes that worked on the MLP, on any architecture.

--mode hyper   zoo-primed functional hypernetwork (G1 D6 / G2 hyper_12k): stage 1 IMLE on the
               aligned zoo (finals + snapshots), stage 2 = (1-kd) CE + kd KL to the 10 originals' ensemble (T=4)
--mode ditout  output-loss weight DiT (from G3): DiT over unit tokens, trained only on what its clean
               estimate DOES (KL to the target network's softmax, T=2) + ce * label CE; DDIM sampling
--ft N         afterwards, fine-tune the 100 samples for N batched steps (lr 3e-4) and log that too,
               against random weights fine-tuned the same N steps (the "generated start vs random start" test)
Tokens: every unit (neuron or conv filter) = incoming weights + bias in 256-wide chunks, with learned
(layer, unit, chunk) position embeddings.
"""
from __future__ import annotations

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from weightspace.core.convnets import (DEVICE, SMOKE, TOKEN_DIM, WORK, Normalizer, Spec, Timer, bar_of, load, report, say, train_batched)
from weightspace.core.transformer import Block, DiT, Diffusion, FinalLayer  # noqa: E402  (path set by p6common)


class Pos(nn.Module):
    def __init__(self, spec, d):
        super().__init__()
        self.l = nn.Embedding(int(spec.tok_layer.max()) + 1, d)
        self.u = nn.Embedding(int(spec.tok_unit.max()) + 1, d)
        self.c = nn.Embedding(int(spec.tok_chunk.max()) + 1, d)
        for n, t in (("tl", spec.tok_layer), ("tu", spec.tok_unit), ("tc", spec.tok_chunk)):
            self.register_buffer(n, t.clone(), persistent=False)

    def forward(self):
        return self.l(self.tl) + self.u(self.tu) + self.c(self.tc)


class Hyper(nn.Module):
    def __init__(self, spec, zdim=64, d=256, depth=6, heads=8):
        super().__init__()
        self.spec, self.zdim = spec, zdim
        self.pos = Pos(spec, d)
        self.base = nn.Parameter(torch.zeros(spec.n_tokens, d))
        self.zmlp = nn.Sequential(nn.Linear(zdim, d), nn.SiLU(), nn.Linear(d, d))
        self.ztok = nn.Linear(zdim, d)
        self.blocks = nn.ModuleList([Block(d, heads, cond_dim=d) for _ in range(depth)])
        self.out = FinalLayer(d, TOKEN_DIM, cond_dim=d)

    def forward(self, z):
        c = self.zmlp(z)
        h = (self.pos() + self.base)[None] + self.ztok(z)[:, None]
        for b in self.blocks:
            h = b(h, c)
        return self.spec.detokenize(self.out(h, c).float())


def imle(G, X):
    with torch.no_grad():
        i = torch.cdist(X, G.detach()).argmin(1)
    return ((G[i] - X) ** 2).mean()


def kd_loss(lg, tp, T):
    return F.kl_div((lg / T).log_softmax(-1).reshape(-1, 10), tp.reshape(-1, 10), reduction="batchmean") * T * T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--mode", choices=["hyper", "ditout"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--steps", type=int, default=12000)      # hyper: stage-2 steps; ditout: training steps
    ap.add_argument("--s1_steps", type=int, default=1500)
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--bs", type=int, default=16)            # ditout: networks per step
    ap.add_argument("--img_bs", type=int, default=256)
    ap.add_argument("--kd", type=float, default=0.7)
    ap.add_argument("--ce", type=float, default=0.3)         # ditout: weight of label CE
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr2", type=float, default=2e-4)
    ap.add_argument("--ddim", type=int, default=50)
    ap.add_argument("--ft", type=int, default=0)
    ap.add_argument("--n_gen", type=int, default=100)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    torch.manual_seed(0)
    if SMOKE:
        a.steps, a.s1_steps, a.n_gen, a.ddim = 60, 30, 20, 5
    spec = Spec(a.arch)
    d = load(spec.ds)
    z = torch.load(WORK / f"zoo_{a.arch}.pt", weights_only=False)
    bar = bar_of(spec)
    V = torch.cat([z["snapshots_aligned"].flatten(0, 1), z["finals_aligned"]]).float()
    nz = Normalizer(spec, V)
    X = nz.norm(V)
    teacher = z["finals"].to(DEVICE).float()
    n = d["xtr"].shape[0]
    log = []

    def teach(xb, T):
        with torch.no_grad():
            return (spec.forward(teacher, xb) / T).softmax(-1).mean(0)

    if a.mode == "hyper":
        H = Hyper(spec).to(DEVICE)
        say(f"{a.arch} hypernetwork {sum(p.numel() for p in H.parameters()) / 1e6:.2f}M params, {spec.n_tokens} tokens, bar {bar:.4f}")
        gen = lambda m: H(torch.randn(m, H.zdim, device=DEVICE))
        with Timer() as tt:
            opt = torch.optim.AdamW(H.parameters(), lr=a.lr, weight_decay=0.0)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.s1_steps, pct_start=0.05)
            for st in range(1, a.s1_steps + 1):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    G = gen(24)
                loss = imle(G.float(), X[torch.randint(0, len(X), (16,), device=DEVICE)])
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(H.parameters(), 1.0); opt.step(); sch.step()
                if st % 500 == 0:
                    say(f"s1 {st} imle {loss.item():.4f}")
            opt = torch.optim.AdamW(H.parameters(), lr=a.lr2, weight_decay=0.0)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr2, total_steps=a.steps, pct_start=0.05)
            for st in range(1, a.steps + 1):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    Gn = gen(a.M)
                idx = torch.randint(0, n, (a.img_bs,), device=DEVICE)
                xb = d["xtr"][idx]
                lg = spec.forward(nz.denorm(Gn.float()), xb)
                loss = (1 - a.kd) * F.cross_entropy(lg.reshape(-1, 10), d["ytr"][idx].repeat(a.M))
                if a.kd:
                    loss = loss + a.kd * kd_loss(lg, teach(xb, 4.0)[None].expand_as(lg), 4.0)
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(H.parameters(), 1.0); opt.step(); sch.step()
                if st % 500 == 0:
                    acc = (lg.argmax(-1) == d["ytr"][idx][None]).float().mean().item()
                    say(f"s2 {st} loss {loss.item():.4f} batch acc {acc:.3f}")
                    log.append(dict(step=st, loss=loss.item(), batch_acc=acc))
        H.eval()

        def sample(m):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                return torch.cat([nz.denorm(gen(min(25, m - i)).float()) for i in range(0, m, 25)])
        torch.save(dict(model=H.state_dict(), norm=nz.state(), args=vars(a)), WORK / f"genmodel_{a.arch}_{a.tag}.pt")
    else:
        mask = spec.mask.to(DEVICE); msum = mask.sum()
        net = DiT(spec.n_tokens, TOKEN_DIM, d=256, depth=6, heads=8, pos=Pos(spec, 256)).to(DEVICE)
        diff = Diffusion(device=DEVICE, pred="v")
        say(f"{a.arch} output-loss DiT {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M params, {len(X)} training networks, bar {bar:.4f}")
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.0)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
        ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
        T = 2.0
        with Timer() as tt:
            for st in range(1, a.steps + 1):
                x0 = spec.tokenize(X[torch.randint(0, len(X), (a.bs,), device=DEVICE)])
                t = torch.randint(0, diff.T, (a.bs,), device=DEVICE)
                eps = torch.randn_like(x0) * mask
                xt = diff.q_sample(x0, t, eps)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = net(xt, t)
                x0h, _ = diff.split(xt, diff.ab[t].view(-1, 1, 1), out.float())
                idx = torch.randint(0, n, (a.img_bs,), device=DEVICE)
                xb = d["xtr"][idx]
                lg = spec.forward(nz.denorm(spec.detokenize(x0h * mask)), xb)
                with torch.no_grad():
                    tp = (spec.forward(nz.denorm(spec.detokenize(x0)), xb) / T).softmax(-1)
                loss = kd_loss(lg, tp, T) + a.ce * F.cross_entropy(lg.reshape(-1, 10), d["ytr"][idx].repeat(a.bs))
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step(); sch.step(); ema.update_parameters(net)
                if st % 500 == 0:
                    acc = (lg.argmax(-1) == d["ytr"][idx][None]).float().mean().item()
                    say(f"step {st} loss {loss.item():.4f} x0_hat batch acc {acc:.3f}")
                    log.append(dict(step=st, loss=loss.item(), batch_acc=acc))
        net = ema.module.eval()

        def sample(m):
            res = []
            for i in range(0, m, 25):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    S_ = diff.sample(net, (min(25, m - i), spec.n_tokens, TOKEN_DIM), steps=a.ddim, mask=mask, device=DEVICE)
                res.append(nz.denorm(spec.detokenize(S_.float())))
            return torch.cat(res)
        torch.save(dict(model=net.state_dict(), norm=nz.state(), args=vars(a)), WORK / f"genmodel_{a.arch}_{a.tag}.pt")

    sample(2)
    with Timer() as t1:
        sample(1)
    with Timer() as tb:
        G = sample(a.n_gen)
    fam = "hypernetwork" if a.mode == "hyper" else "dit-out"
    report(spec, a.tag, G, dict(gen_train_time=tt.elapsed, sample_time_per_model=tb.elapsed / len(G), sample_time_single=t1.elapsed),
           fam, bar, note=a.note, extra=dict(args=vars(a), log=log))
    if a.ft:
        for name, V0, seed in [(f"{a.tag}_ft{a.ft}", G, 700), (f"random_ft{a.ft}", spec.init(len(G), torch.Generator(device=DEVICE).manual_seed(800)).cpu(), 800)]:
            if name.startswith("random") and a.mode != "hyper":
                continue                         # the random-start baseline is logged once, with the hypernetwork
            Vs = []
            with Timer() as tf:
                for c in range(0, len(V0), 25):
                    Vf, _ = train_batched(spec, V0[c:c + 25].to(DEVICE), d, a.ft, lr=3e-4, seed=seed + c)
                    Vs.append(Vf.cpu())
            report(spec, name, torch.cat(Vs), dict(gen_train_time=tt.elapsed if name != f"random_ft{a.ft}" else 0.0,
                                                   sample_time_per_model=tf.elapsed / len(V0) + (tb.elapsed / len(G) if not name.startswith("random") else 0),
                                                   sample_time_single=None),
                   fam + "+ft" if not name.startswith("random") else "baseline", bar,
                   note=f"{a.ft} batched fine-tuning steps (lr 3e-4) from " + ("the generated samples" if not name.startswith("random") else "random weights"))


if __name__ == "__main__":
    main()
