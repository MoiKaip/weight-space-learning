# Weight-Space Learning

**Representation, compression, combination and generation of neural-network parameters.**

Can a neural network learn from the weights of other neural networks: read what a trained network
knows from its weights, write new working networks without training them, merge or compress them?
This repository holds the code, run records and an interactive results viewer for thirteen studies
on that question. They use "zoos" of small trained classifiers, mostly 784-128-64-k MLPs on
MNIST-style data, with CNNs on CIFAR-10 at the end.

Every generated network is scored on the official test set against **the bar**: the mean test
accuracy of 10 networks trained the normal way with the same recipe (0.89027 for the
Fashion-MNIST MLP).

![The results visualizer](docs/img/visualizer.png) https://moikaip.github.io/weight-space-learning/visualizer/

## Findings

| Question | Answer |
|---|---|
| **Representation:** do weights reveal how a network behaves and how it was trained? | **Yes, clearly.** A permutation-invariant encoder predicts the test accuracy of unseen training runs from their weights with R² 0.82 (chance ≤ 0.02), and their learning rate with 0.96. Handling weight-space symmetry is what makes this work: raw weights reach 0.14. |
| **Generation:** can a generator write networks as good as trained ones, faster? | **Accurate, but not diverse.** A functional hypernetwork writes networks above the bar on all five datasets (four of them statistically clear) in about 1 ms each. Its samples are effectively one network, though, and the advantage is plausibly ensemble distillation plus extra training. Diffusion over weights is diverse but needs fine-tuning to reach the bar, and then it is no faster than batched training. |
| **Generalization:** does any of this transfer beyond what the generator saw? | **No, not usefully.** Merge generators fail on an unseen pairing of datasets (0.40–0.57). On 25 never-seen classes the best class-subset generator scores 0.864 against 0.923 for a head trained on the same support images. Cross-dataset transfer is mostly no better than a random start. |
| **Compression and combination:** does weight space help store or merge networks? | **Only in limited ways.** Plain 4-bit quantisation (7.9× smaller for −0.3 points) beats weight-space coding except at 2 bits. Aligned weight averages keep a working network (about 0.80), but only ensembles beat a single network. |

The full results, with every number, are in [docs/studies.md](docs/studies.md). The visualizer
shows every run.

## The studies

| ID | Study | Question |
|---|---|---|
| **Representation** | | |
| [R1](docs/studies.md#r1-what-mlp-weights-reveal) | What MLP weights reveal | Do weights encode behaviour and training history better than chance? |
| [R2](docs/studies.md#r2-what-cnn-weights-reveal) | What CNN weights reveal | Does that carry over to CIFAR-10 CNNs? |
| **Generation** | | |
| [G1](docs/studies.md#g1-generator-families) | Generator families | p-diff, SANE, weight diffusion, functional hypernetworks and combinations on Fashion-MNIST |
| [G2](docs/studies.md#g2-five-datasets) | Five datasets | Do the best recipes hold on five datasets, and is the generator needed at all (distillation control)? |
| [G3](docs/studies.md#g3-zoo-size-and-symmetry-handling) | Zoo size and symmetry handling | 10 vs 50 vs 200 training networks; six ways of handling weight-space symmetry |
| [G4](docs/studies.md#g4-cnns-and-cifar-10) | CNNs and CIFAR-10 | Do the recipes scale to convolutional networks and colour images? |
| [G5](docs/studies.md#g5-never-the-same-network-twice) | Never the same network twice | Can the hypernetwork be forced to write genuinely different networks? |
| **Generalization** | | |
| [X1](docs/studies.md#x1-merging-two-networks-into-one) | Merging two networks | Can a generator merge two classifiers into one, for parents it has never seen? |
| [X2](docs/studies.md#x2-transfer-and-a-conditional-hypernetwork) | Transfer, conditional hypernetwork | Does a generated network give a head start on another dataset? |
| [X3](docs/studies.md#x3-a-classifier-for-any-set-of-classes) | A classifier for any set of classes | Can a generator write a classifier for any subset of 103 classes, including unseen ones? |
| **Compression and combination** | | |
| [C1](docs/studies.md#c1-compression-and-combination) | Compression and combination | Quantisation, pruning, zoo-relative coding, subspace training, weight averaging vs ensembles |
| **Statistics** | | |
| [S1](docs/studies.md#s1-how-sure-are-the-headline-numbers) | How sure are the headline numbers? | Bootstrap intervals and McNemar tests for every headline comparison |
| **Prototype** | | |
| [P0](prototype/README.md) | The first pipeline | Contrastive autoencoder + latent diffusion (superseded by G1) |

The IDs replace the "phases" in which the work was originally done. [docs/code_map.md](docs/code_map.md)
maps every old folder, file, phase and section name to its place here.

## Viewing the results

Open **[`visualizer/index.html`](visualizer/index.html)** in a browser. It is one self-contained
file with no server and no internet access needed, so it also works from GitHub Pages. Every study
page starts with its key numbers and a table of the methods compared, followed by every result:
interactive charts with tooltips, a table view and a CSV download for each, the run records with
their configurations and logs, and the raw console logs. Index pages list all methods and all 317
generation runs. It has light and dark themes.

It is built from `results/` by a standard-library Python script:

```bash
python visualizer/build.py                     # rewrites visualizer/index.html and docs/studies.md
```

## Repository layout

```
weightspace/                 the experiment code (run as `python -m weightspace.<module>`)
  paths.py                   every file location, overridable with WS_DATA / WS_WORK / WS_RESULTS
  core/                      shared code: target networks, datasets, alignment, transformers, reporting
  representation/            R1, R2: zoos with varied training, representations, probes
  generation/
    families/                G1 (and G3, G5): every generator family, fine-tuning, comparison
    datasets/                G2: zoos, hypernetwork, DiT and distillation control for five datasets
    zoo_scale/               G3: the 200-network zoo and the symmetry-handling conditions
    conv_scaling/            G4: CNN / CIFAR-10 zoos and generators
  generalization/
    merging/                 X1: parent zoos, merge generators v1 and v2
    transfer.py              X2
    class_subsets/           X3: class tokens, baselines, generators, the fair test
  compression/               C1
  analysis/                  S1: bootstrap intervals and McNemar tests
prototype/                   P0, self-contained (flat imports)
scripts/                     one runner per study, run_all.sh, download_data.py
results/                     the original run records (see results/README.md)
visualizer/                  build.py + template.html -> index.html
docs/                        studies, evaluation protocol, reproduction guide, code map
```

## Reproducing

```bash
pip install -r requirements.txt                # after installing PyTorch for your CUDA version
python scripts/download_data.py                # MNIST, Fashion-MNIST, KMNIST, EMNIST, CIFAR-10
bash scripts/G1_generator_families.sh          # or any other study; scripts/run_all.sh for all
```

Each runner repeats the original runs in their original order with their recorded settings. It
is resumable, and it writes to `results_repro/`, so the committed record is never overwritten. The
whole set takes about 110 GPU-hours on one RTX 3060 Laptop GPU (6 GB). The single studies take
between a few minutes and about 40 hours. See **[docs/reproducing.md](docs/reproducing.md)** for
setup, dependencies between studies, smoke tests and what to expect.

Tested with Python 3.11, PyTorch 2.6.0 (CUDA 12.4), Windows 10 with Git Bash.

## Documentation

| | |
|---|---|
| [docs/studies.md](docs/studies.md) | every study: question, what was run, what it found, where the code is |
| [docs/evaluation.md](docs/evaluation.md) | data splits, the bar, every recorded metric, baselines and controls, symmetry handling, glossary |
| [docs/reproducing.md](docs/reproducing.md) | environment, data, running studies, outputs, smoke tests |
| [docs/code_map.md](docs/code_map.md) | original folders, files, phases and variable names → this repository |
| [results/README.md](results/README.md) | what each results file contains, renames, known gaps |
| [prototype/README.md](prototype/README.md) | the P0 pipeline |

## Known limitations

* Small networks and small datasets throughout; the largest target network has 402,250 parameters.
* One GPU, one run per configuration for most results. Generator-seed spread was measured only
  for the headline hypernetwork (G2, three seeds per dataset), and test-set noise only in S1.
* The distillation control is not compute-matched, so how much of the hypernetwork's advantage
  comes from extra training is open.
* Some G1 runs were started by hand. Their runner commands were reconstructed from the recorded
  configurations.

## Authors

**Graham Widener** ([@MoiKaip](https://github.com/MoiKaip)) and **Claude Opus 5.5** (Anthropic),
which co-designed and wrote much of the experiment code, this repository and its documentation.

## Citation

```bibtex
@software{widener2026weightspace,
  author = {Widener, Graham and {Claude Opus 5.5}},
  title  = {Weight-Space Learning: Representation, Compression, Combination, and Generation of Neural Network Parameters},
  year   = {2026},
  url    = {https://github.com/MoiKaip/weight-space-learning}
}
```

GitHub also reads [`CITATION.cff`](CITATION.cff) and shows a "Cite this repository" button.

## License

Code: [MIT](LICENSE). Results, documentation and figures: [CC BY 4.0](LICENSE-DATA.md).
