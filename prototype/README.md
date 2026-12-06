# P0: the prototype pipeline

The project's first attempt at generating network weights, kept for completeness. It was
replaced by the generator-families study (G1), which uses a fixed-recipe zoo and a fairer
baseline. The results are in [`results/prototype/`](../results/prototype/), summarised in
[docs/studies.md](../docs/studies.md#p0-the-first-pipeline).

## Pipeline

1. **Zoo** (`zoo_generation.py`): 300 Fashion-MNIST MLPs (784-128-64-32-10, 111,146 parameters)
   with varied learning rate, epochs and data fraction (test accuracy 0.32–0.89, mean 0.806).
2. **Alignment** (`alignment.py`): Git Re-Basin weight matching of every network to one reference.
3. **Autoencoder** (`autoencoder.py`): a denoising autoencoder from the flattened weights to a
   256-d latent, trained with reconstruction plus an NT-Xent contrastive term (`--alpha 0.5`), and
   a reconstruction-only ablation (`--alpha 1.0`, as in p-diff).
4. **Latent diffusion** (`diffusion.py`): a DDPM in the latent space.
5. **Generation and evaluation** (`generate.py`, `evaluate.py`): 100 networks per variant. Each
   is scored on test accuracy and on novelty (how much its mistakes overlap with the nearest zoo
   network's).
6. **Conditional extension** (`conditional_diffusion.py`, `generate_conditional.py`,
   `compare_conditional.py`): the diffusion model is conditioned on the target accuracy and
   sampled with classifier-free guidance.

`config.py` holds the paths, the architecture and the device; `model.py` the networks.

## Running

The scripts use flat imports and run from this folder. `scripts/P0_prototype.sh` runs the whole
pipeline in order with the recorded settings:

```bash
bash scripts/P0_prototype.sh
```

or step by step:

```bash
cd prototype
python zoo_generation.py
python alignment.py
python autoencoder.py --alpha 0.5 --tag contrastive --epochs 200
python diffusion.py --ae_ckpt ../work/prototype/checkpoints/autoencoder_contrastive.pt --epochs 1000
python generate.py --diff_ckpt ../work/prototype/checkpoints/diffusion_contrastive.pt --n 100
python evaluate.py --tags contrastive
```

Paths follow the main package: data from `WS_DATA` (default `data/`), zoos and checkpoints in
`WS_WORK/prototype` (default `work/prototype/`), and figures and summaries in
`WS_RESULTS/prototype` (default `results_repro/prototype/`).

## What it showed

* Generated networks work (mean 0.47–0.51 against 0.10 for random weights, best 0.84) and are not
  copies of the zoo, but they stay far below it.
* Unconditionally, the contrastive latent is no better than reconstruction-only (0.469 vs 0.480).
  With accuracy guidance it is the best variant (mean 0.509, best 0.837).
* The ceiling is the autoencoder's reconstruction fidelity. Together with the zoo's very uneven
  quality, this is why G1 switched to a zoo of identically trained networks and compared every
  generator with networks trained the normal way.
