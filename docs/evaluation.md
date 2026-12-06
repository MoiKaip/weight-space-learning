# Evaluation protocol and terms

Every generation study is scored the same way, so numbers can be compared across studies.

## Data splits

* **Train / validation / test.** Each dataset's official training set is split once, with a
  fixed seed, into training and validation parts (Fashion-MNIST: 50,000 / 10,000). The official
  test set (10,000 images for Fashion-MNIST) is used only for the final scores.
* Generators may use training and validation data, never test data. Inputs are standardised with
  the training split's mean and standard deviation.

## Target networks

| Name | Architecture | Parameters | Used in |
|---|---|---|---|
| MLP | 784-128-64-10 (ReLU) | 109,386 | G1, G3, G5, R1, C1 |
| k-class MLP | 784-128-64-k | depends on k | G2 (k = 10, 26, 47), X1 (k = 20), X3 (k = subset size) |
| Fashion-MNIST CNN | 2 conv + 2 fc | 105,866 | G4 |
| CIFAR-10 CNN | 3 conv + 2 fc | 122,570 | G4, R2 |
| CIFAR-10 MLP | 3072-128-64-10 | 402,250 | G4 |
| Prototype MLP | 784-128-64-32-10 | 111,146 | P0 |

## The originals and the bar

For each dataset and architecture, 10 networks are trained the normal way with one fixed recipe
(Fashion-MNIST MLP: Adam, learning rate 1e-3 with cosine decay, batch 128, 20 epochs; seeds 0–9).
These are **the originals**, and the training data of most generators.

**The bar** is the originals' mean test accuracy: 0.89027 for the Fashion-MNIST MLP. Every other
dataset and architecture has its own bar, computed the same way. A generator "beats the bar"
when the mean test accuracy of its samples is above it.

## Scoring a generator

Each run generates 100 networks (64 merged networks in X1, one per test pair) and records:

| Field | Meaning |
|---|---|
| `test_mean`, `test_min`, `test_max`, `test_std` | test accuracy over the generated networks |
| `val_mean` | validation accuracy (what a user could select on) |
| `best_by_val_test` | test accuracy of the sample with the best validation accuracy |
| `frac_ge_zoo_mean` / `frac_ge_bar` | fraction of samples at or above the bar |
| `diversity.spread_l2` | mean pairwise L2 distance between the first 10 samples' weight vectors (two aligned originals: about 26) |
| `diversity.ens10_acc` | test accuracy of an ensemble of the first 10 samples (averaged probabilities) |
| `diversity.ens10_gain` | ensemble accuracy minus the samples' mean single accuracy. The 10 originals: +0.55 points. About 0 means the samples compute the same function |
| `timings.gen_train_time` | seconds spent training the generator (zoo training not included) |
| `timings.sample_time_per_model` | seconds per network when sampling a batch, including any fine-tuning |
| `timings.sample_time_single` | seconds for one network on its own |
| `config`, `note`, `meta` | full settings, a one-line description written at launch, and study metadata (zoo condition, variant, family) |

## The fair baseline

Speed claims are measured against training many networks together. On this GPU, one network
trained alone takes 12.7 s, but 100 networks trained together in one batched job take 0.64 s
each. A generator that needs 0.1 s per network is therefore about 6× faster than training, not
about 130× faster. G1 includes this baseline (`x_batched_scratch*`), and every later study has
its own scratch baselines at matched step counts.

## Controls

* **Distillation control** (G2, G4). The hypernetwork learns partly by imitating the originals'
  averaged outputs (knowledge distillation). The control trains networks from scratch with the
  same teacher and the same distillation weight. It tests whether the generator adds anything
  beyond its training signal. It was not compute-matched: the 12k-step hypernetwork saw 12,000 ×
  256 images, the control the zoo's full schedule × 128 (7,800 steps for the 10-class datasets,
  16,000–18,000 for EMNIST). A compute-matched control was not run.
* **Random start + fine-tune.** Anything that fine-tunes generated networks is compared with
  the same fine-tuning from a random initialisation.
* **Chance** (R1, R2). Every predictor is also fitted to shuffled targets, and the best R² it
  reaches is the chance level. A random-feature representation is a second control.

## Statistics (S1)

* 95% bootstrap intervals over test images (2,000 resamples) for each method's mean accuracy and
  for its paired difference to the originals.
* One-sided bootstrap p-value for "the method is no better than the originals".
* McNemar's exact test per (generated, original) network pair. The record gives the share of
  pairs where the generated network is significantly better and the share where it is
  significantly worse.

## Weight-space symmetry

Permuting a layer's hidden units (and the next layer's inputs to match) changes the weight vector
but not the function. Two independently trained networks can look far apart in weight space while
behaving almost identically. The studies handle this in several ways:

| Method | Where | What it does |
|---|---|---|
| Weight matching (Git Re-Basin) | G1–G3, R1, C1 | permute each network's units to best match a reference network's weights (linear assignment, layer by layer) |
| Activation matching | G3 `am200` | match units by their activations on data instead of by weights |
| Sorting | G3 `sort200` | a reference-free canonical order: units sorted by weight norm |
| Scale canonicalisation | G3 `wmscale200`, G5 | ReLU units can also trade scale between layers; fix it, then weight-match |
| Permutation augmentation | G3 `raw200` + `WS_PERM_AUG` | train on random re-orderings instead of aligning |
| Invariant encoder | R1, R2 | a learned encoder that treats each layer's neurons as an unordered set |

## Glossary

| Term | Meaning |
|---|---|
| zoo | a collection of trained networks used as training data |
| snapshot | weights saved during the last epochs of training; extra generator training data at no training cost |
| condition | one G3 zoo variant: a zoo size combined with a symmetry handling |
| p-diff | autoencoder on weights plus diffusion in its latent space (Wang et al., 2024) |
| SANE | sequential token autoencoder for neural-network weights, sampled in its latent space |
| DiT | diffusion transformer, here trained directly on weight tokens |
| guidance | steering diffusion sampling with the gradient of the task loss |
| functional / hypernetwork | a generator trained through the networks it writes (their loss on data), not by copying weights |
| output-loss DiT | a DiT trained only on what its predicted weights output |
| collapse | a generator whose samples are effectively one network (ensemble gain about 0) |
| fine-tune (ft) | a few hundred to a few thousand ordinary training steps on generated networks; hollow markers in the visualizer |
