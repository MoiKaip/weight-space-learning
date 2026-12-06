"""Build the standalone results visualizer: visualizer/index.html.

    python visualizer/build.py                      # reads results/, writes visualizer/index.html
    python visualizer/build.py --results results_repro --out my_results.html

Reads only the committed run records (no weights, no GPU, standard library only), normalizes
every study into one JSON object, and embeds it in template.html. The output is a single
self-contained file: open it from disk or publish it with GitHub Pages.

The study texts below (STUDIES, ANSWER) are the single source for docs/studies.md, which is
rewritten whenever the build reads the committed results/. The visualizer shows only each study's
question, its METHODS table and KEYS numbers, then the results themselves.
"""
from __future__ import annotations

import argparse
import base64
import datetime
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BAR = 0.89027   # mean test accuracy of the 10 original Fashion-MNIST MLPs (G1)


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------
def jl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def js(path: Path):
    if not path.exists():
        return None
    # json.load rejects NaN only in strict mode; Python's parser accepts it, the browser does not
    return clean(json.loads(path.read_text(encoding="utf-8")))


def clean(o):
    """NaN/inf -> None, floats rounded to 6 significant digits (keeps the file small)."""
    if isinstance(o, float):
        if math.isnan(o) or math.isinf(o):
            return None
        return float(f"{o:.6g}")
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    return o


def logs_of(folder: Path) -> dict:
    out = {}
    for f in sorted(folder.glob("*.txt")):
        t = f.read_text(encoding="utf-8", errors="replace")
        if len(t) > 60_000:                      # keep the page light: head + tail of very long logs
            t = t[:30_000] + "\n\n[... middle of the log omitted in the visualizer ...]\n\n" + t[-30_000:]
        out[f.name] = t
    return out


def run_row(r: dict, study: str, **kw) -> dict:
    """The fields every generation run shares (G1-G5)."""
    t = r.get("timings") or {}
    dv = r.get("diversity") or {}
    row = dict(
        study=study, name=r["name"], time=r.get("time"), note=r.get("note", ""),
        n=r.get("n"), test_mean=r.get("test_mean"), test_min=r.get("test_min"), test_max=r.get("test_max"),
        test_std=r.get("test_std"), val_mean=r.get("val_mean"), best_by_val=r.get("best_by_val_test"),
        bar=r.get("bar", r.get("zoo_mean")), frac_ge_bar=r.get("frac_ge_bar", r.get("frac_ge_zoo_mean")),
        spread=dv.get("spread_l2"), ens_acc=dv.get("ens10_acc"), ens_gain=dv.get("ens10_gain"),
        gen_train_time=t.get("gen_train_time"), sample_time=t.get("sample_time_per_model"),
        config=r.get("config") or {}, meta=r.get("meta") or {},
    )
    row.update(kw)
    return row


# group = colour family used everywhere in the visualizer
#   hyper  functional hypernetworks (incl. the latent hypernetwork)
#   diff   weight diffusion transformers (plain, guided, task-tuned, output-loss)
#   ae     autoencoder generators (p-diff, SANE)
#   base   networks trained by gradient descent (originals, scratch, distillation control, random start)
def g1_group(name: str) -> tuple[str, bool, str]:
    """(group, fine-tuned?, family label) for a G1 run name."""
    if name.startswith("x_batched_scratch"):
        return "base", False, "Trained from scratch (batched)"
    m = re.match(r"x_ft_(\w+?)_(\d+)", name)
    if m:
        base = m.group(1)
        if base == "random":
            return "base", True, "Random start + fine-tune"
        if base in ("pdiff", "sane"):
            return "ae", True, "Autoencoder samples + fine-tune"
        return "diff", True, "DiT samples + fine-tune"
    if name.startswith(("pdiff",)):
        return "ae", False, "A  p-diff"
    if name.startswith("sane"):
        return "ae", False, "B  SANE"
    if name.startswith("x_sane_latent"):
        return "hyper", False, "E4  Latent hypernetwork"
    if name == "dit":
        return "diff", False, "C  Weight DiT"
    if name.startswith(("x_dit_guided", "x_func_guided")):
        return "diff", False, "E1  Guided DiT sampling"
    if name.startswith("x_dit_func"):
        return "diff", False, "E3  Task-tuned DiT"
    if name.startswith("x_hyper_bag"):
        return "hyper", False, "E6  Hyper-bagging"
    if name.startswith("x_hyper"):
        return "hyper", False, "E2  Hypernetwork + diversity loss"
    if name.startswith("hyper"):
        return "hyper", False, "D  Hypernetwork"
    return "base", False, name


def fam_group(f: str) -> tuple[str, bool]:
    """(group, fine-tuned?) for the family strings logged by G2-G5."""
    f = f or ""
    ft = "ft" in f or "finetune" in f
    if f.startswith(("hypernetwork", "latent-hypernetwork")):
        return "hyper", ft
    if f.startswith(("dit", "dit-out")):
        return "diff", ft
    if f in ("sane", "pdiff"):
        return "ae", ft
    return "base", ft


# ------------------------------------------------------------------------------------------------
# study texts (what each study asked, what was run, what it found)
# ------------------------------------------------------------------------------------------------
THEMES = [
    ("overview", "Overview"),
    ("representation", "Representation"),
    ("generation", "Generation"),
    ("generalization", "Generalization"),
    ("compression", "Compression & combination"),
    ("analysis", "Statistics"),
    ("prototype", "Prototype"),
]

STUDIES = [
    dict(id="R1", theme="representation", title="What MLP weights reveal",
         question="Do a network's weights encode its behaviour and training history better than chance?",
         setup=["400 Fashion-MNIST MLPs (784-128-64-10) with randomly drawn learning rate, weight decay, data fraction, label noise and initialisation scale; 9 checkpoints each (3,600 networks).",
                "Seven representations of each network: raw weights, aligned weights (Git Re-Basin), per-tensor statistics, singular values, a learned permutation-invariant neuron-set encoder, the network's outputs on 32 probe images, and random numbers (control).",
                "Each fixed representation predicts 8 properties of 80 held-out runs with ridge regression and with gradient-boosted trees (the better of the two is reported); the learned encoder predicts them directly. Chance = boosted trees on weight statistics fitted to shuffled targets (best of 5 shuffles)."],
         findings=["Weights reveal accuracy, over-fitting, training stage, learning rate, label noise and initialisation scale of unseen runs far above chance (learned encoder R² 0.82 / 0.88 / 0.93 / 0.96 / 0.81 / 0.92; chance at most 0.02).",
                   "Permutation symmetry hides most of the information: raw weights reach R² 0.14 for test accuracy, the same weights after alignment 0.81.",
                   "Learning rate and initialisation scale are read far better from the weights than from the outputs (R² 0.96 vs 0.65 and 0.92 vs 0.17); weight decay could not be recovered by any representation.",
                   "The dataset a network was trained on is identified from its first two layers with 100% accuracy (chance 20%)."],
         results="results/representation/mlp", code="weightspace/representation/", script="scripts/R_representation.sh"),
    dict(id="R2", theme="representation", title="What CNN weights reveal",
         question="Does the representation result carry over to convolutional networks on CIFAR-10?",
         setup=["200 CIFAR-10 CNNs (3 conv + 2 fc, 122,570 parameters) with the same hyperparameter distributions as R1, 8 checkpoints each.",
                "The same representations, predictors, held-out-run split and chance control; the learned encoder treats every conv filter or neuron as one token."],
         findings=["The learned invariant encoder carries over: R² 0.78 for test accuracy and 0.97 for initialisation scale.",
                   "Symmetry matters even more for CNNs: raw weights R² 0.03, aligned weights only 0.40 for test accuracy, the invariant encoder 0.78."],
         results="results/representation/cnn", code="weightspace/representation/cnn_probes.py", script="scripts/R_representation.sh"),
    dict(id="G1", theme="generation", title="Generator families",
         question="Which generator design writes a new Fashion-MNIST classifier at least as accurate as a trained one, much faster than training it?",
         setup=["10 original 784-128-64-10 MLPs trained the same way (seeds 0-9). The bar = their mean test accuracy, 0.89027. Training one alone takes 12.7 s; 100 trained together on the GPU take 0.64 s each (the fair baseline).",
                "Five families: A p-diff (autoencoder + latent diffusion), B SANE (token autoencoder + sampling), C weight diffusion transformer (DiT), D functional hypernetwork (trained through the networks it writes), E combinations (guided sampling, diversity losses, task-tuned DiT, latent hypernetwork, generate-then-fine-tune, hyper-bagging).",
                "Every run generates 100 networks and is scored on the official test set; diversity = mean weight distance between samples and the accuracy gain of a 10-sample ensemble."],
         findings=["The functional hypernetwork beats the bar (0.8914-0.8920) at about 1 ms per network, but its samples are effectively one network: weight spread about 1.5 against about 26 between originals, ensemble gain about 0. Diversity losses and bagging (E2, E6) did not restore functional diversity: only a strong negative-correlation loss raised the ensemble gain, by making samples wrong (0.847).",
                   "The weight DiT is diverse but weaker (0.863). Light task guidance lifts it to 0.884, and a 6,000-step batched fine-tune to 0.8903 while staying diverse, but at 0.62 s per network that is no faster than batched training from scratch (0.64 s); the roughly 2x saving holds only at shorter budgets (1k fine-tune: 0.8885).",
                   "p-diff fails (0.38-0.53). SANE's autoencoder is near-lossless, but sampling its latent space caps it at 0.85.",
                   "Fairness correction: speed-ups must be measured against training many networks together on the GPU, not one at a time."],
         results="results/generation/families", code="weightspace/generation/families/", script="scripts/G1_generator_families.sh"),
    dict(id="G2", theme="generation", title="Five datasets",
         question="Do the best recipes from G1 hold on other datasets, and is the generator needed at all?",
         setup=["MNIST, Fashion-MNIST, KMNIST, EMNIST letters (26 classes) and EMNIST balanced (47 classes); target 784-128-64-k MLP; 10 originals per dataset define each bar.",
                "Per dataset: the hypernetwork (6k and 12k functional steps), the DiT chain (+ guidance, + fine-tunes), scratch baselines, and a distillation control: networks trained from scratch with the hypernetwork's own loss (same teacher, same weight).",
                "The 12k hypernetwork was trained with three generator seeds per dataset."],
         findings=["The hypernetwork beats the bar on all five datasets (12k: 0.9820 / 0.8924 / 0.9013 / 0.9171 / 0.8516 against 0.9800 / 0.8902 / 0.8959 / 0.9071 / 0.8400), and all 15 seed repeats beat both the bar and the distillation control (seed s.d. 0.03-0.11 points).",
                   "It still collapses to one network on every dataset.",
                   "The DiT with guidance and a 3k fine-tune ends 0.03-0.42 points under the bar, with real diversity.",
                   "Caveat: the advantage is plausibly ensemble distillation plus extra training compute (12k steps x 256 images against the full 7.8k-18k-step schedule x 128 for the control). The distillation control explains under half of the margin on every dataset, and a compute-matched control was not run."],
         results="results/generation/datasets", code="weightspace/generation/datasets/", script="scripts/G2_five_datasets.sh"),
    dict(id="G3", theme="generation", title="Zoo size and symmetry handling",
         question="Do more training networks help, and how much does handling weight-space symmetry matter?",
         setup=["The 10 originals were extended to 200 with the identical recipe. One zoo per condition: weight matching with 10 / 50 / 200 networks, final weights only, no symmetry handling (with and without permutation augmentation), sorted units, activation matching, and scale canonicalisation + weight matching.",
                "Every G1 generator was re-run on the conditions, plus tuning of the two best generators and an output-loss DiT (trained only on what its predicted weights output). The teacher stays fixed to the 10 originals and the bar stays 0.89027."],
         findings=["Generators that copy weights degrade as the number of distinct training networks grows: the plain DiT reaches 0.860 with 10 networks, 0.359 with 50 and 0.310 with 200, although alignment quality is the same at every size.",
                   "Without symmetry handling the weight DiT fails completely (raw200: 0.10). Functional generators are far less sensitive: the hypernetwork stays at 0.889-0.890 at every zoo size and loses 2.1 points without alignment (0.869, because its first stage pulls samples towards real networks); the latent hypernetwork is unaffected (0.886).",
                   "Random-permutation augmentation, the usual alternative to alignment, rescued nothing and hurt the hypernetwork (0.858).",
                   "Guided DiT + 1k fine-tune holds 0.875-0.888 across sizes. SANE depended on G1's 195 snapshots per network: with 10 per network it reaches only 0.54 even on the 10 originals (0.45 with 200), although its autoencoder still reconstructs almost perfectly."],
         results="results/generation/zoo_scale", code="weightspace/generation/zoo_scale/ (+ generation/families/)", script="scripts/G3_zoo_size_and_symmetry.sh"),
    dict(id="G4", theme="generation", title="CNNs and CIFAR-10",
         question="Do the working recipes scale to convolutional networks and colour images (\"until failure\")?",
         setup=["Fashion-MNIST CNN (105,866 parameters), CIFAR-10 CNN (122,570) and CIFAR-10 MLP (402,250); zoo of 10 per architecture.",
                "Per architecture: the hypernetwork (12k functional steps, + 1k fine-tune), the output-loss DiT (+ 1k fine-tune), scratch, distillation control and random-start baselines."],
         findings=["The hypernetwork beats the bar on all three (+0.68, +4.13 and +1.87 points) and beats the distillation control on both CNNs, but not on the CIFAR MLP (0.548 for the control against 0.542).",
                   "Collapse persists (ensemble gain about 0).",
                   "The output-loss DiT falls 4-11 points below the bar without fine-tuning; after a 1k fine-tune it ties the bar on the two CIFAR-10 networks (+0.01, +0.22 points) and stays 0.57 points under on the Fashion-MNIST CNN."],
         results="results/generation/conv_scaling", code="weightspace/generation/conv_scaling/ + weightspace/core/convnets.py", script="scripts/G4_conv_scaling.sh"),
    dict(id="G5", theme="generation", title="Never the same network twice",
         question="Can the hypernetwork be forced to write genuinely different networks without losing accuracy?",
         setup=["The plain hypernetwork recipe on G3's scale-canonicalised 200-network zoo, plus three extra losses (alone and combined): repulsion between samples in canonical weight space, pulling each seed towards its own mix of aligned originals, and seed-dependent labels for off-data inputs.",
                "Every run is scored with the same uniqueness evaluation: canonical distances between samples and to the nearest zoo network."],
         findings=["Canonical repulsion produces networks that are far apart in weight space at almost no accuracy cost (-0.11 points), but they still compute the same function: ensemble gain +0.07 points against +0.55 for the originals.",
                   "Distinct weights are easy; distinct functions are not."],
         results="results/generation/distinct_samples", code="weightspace/generation/families/distinctness.py", script="scripts/G5_distinct_samples.sh"),
    dict(id="X1", theme="generalization", title="Merging two networks into one",
         question="Can a generator merge an MNIST parent and a Fashion-MNIST parent into one 20-way network, and does the merge depend on the parents?",
         setup=["v1: 96 MNIST and 96 Fashion-MNIST parents; 512 training pairs, 64 test pairs of unseen parents. MergeNet, a transformer over both parents' neuron tokens, corrects the naive merge; trained with regression to jointly trained merges, with functional losses, or both.",
                "v2: a third parent pool (KMNIST) gives three pairings; each generator trains on two pairings and is tested on the held-out third."],
         findings=["On pairings it has seen, the merge generator writes 20-way networks at 0.81-0.92 in about 5 ms, comparable to 100 steps of joint training from the naive merge (0.79-0.90) and below full joint training (0.88-0.93).",
                   "On the held-out pairing it fails (0.40-0.57; 0.06 without the residual connection): it learned one mapping per pairing, so the half of the output for the dataset in an unfamiliar slot collapses, and it does not read individual parents (its agreement with its own parents is no higher than with unrelated parents)."],
         results="results/generalization/merging", code="weightspace/generalization/merging/", script="scripts/X1_merging.sh"),
    dict(id="X2", theme="generalization", title="Transfer and a conditional hypernetwork",
         question="Does a network generated for one dataset give a better start on another, and can one hypernetwork serve several datasets?",
         setup=["Start a target-dataset network from a generated network (hypernetwork or DiT sample) of another dataset, fine-tune 1,000 steps, compare with a random start after the same 1,000 steps.",
                "One hypernetwork conditioned on the dataset, for MNIST, Fashion-MNIST and KMNIST."],
         findings=["Transfer is mostly about as good as a random start and clearly worse into KMNIST (4-8 points); it helps only from handwriting (MNIST or KMNIST) to the EMNIST sets (+2.5 to +4.7 points).",
                   "The conditional hypernetwork matches three separate ones."],
         results="results/generalization/transfer (records in results/generation/datasets)", code="weightspace/generalization/transfer.py", script="scripts/X2_transfer.sh"),
    dict(id="X3", theme="generalization", title="A classifier for any set of classes",
         question="Can a generator write a classifier for any chosen subset of 103 classes, including classes it has never seen?",
         setup=["The five G2 datasets pooled into 103 classes. A generator reads one class token per class and writes a 784-128-64-|S| network for exactly those classes.",
                "Round 1: generators that write every weight. Round 2: generators starting from a shared 103-way body (which had seen the held-out classes, so this proves little). Round 3, the fair test: 25 novel classes never trained on by anything, seen only through 32 support images; no teacher, no class names."],
         findings=["In the fair test no generator beats simple baselines on novel classes: best generator 0.864, against 0.923 for a head trained on the frozen body and 0.881 for class prototypes; novel-class recall 0.56 against 0.78.",
                   "On base classes the generator matches the masked 78-class base model (0.978 vs 0.979) and memorises: meta-validation accuracy peaks early. Generating a per-task change to the shared body adds nothing (0.864 vs 0.863 for the fixed-body control)."],
         results="results/generalization/class_subsets", code="weightspace/generalization/class_subsets/", script="scripts/X3_class_subsets.sh"),
    dict(id="C1", theme="compression", title="Compression and combination",
         question="How small can a network be stored, does the zoo help, and can many networks become one?",
         setup=["Held-out networks 0-49 of the 200-network Fashion-MNIST zoo; networks 50-199 are the zoo that zoo-level methods may learn from.",
                "Per-network compression (quantisation, pruning, low-rank), zoo-level compression (projection on the zoo's principal directions, delta to the zoo mean, training inside the zoo's subspace vs a random one), generated vs trained networks, and weight averages of N networks (raw vs aligned, with and without a short repair) against ensembles."],
         findings=["Plain 4-bit quantisation is the practical winner: 7.9x smaller for -0.3 points.",
                   "Zoo-relative coding helps only at the extreme: 2-bit deltas to the aligned zoo mean keep 0.766 against 0.656 for direct 2-bit; projection onto the zoo's principal directions is useless.",
                   "Training inside the aligned zoo's subspace beats a random subspace through the same point by 0.7-2.3 points for k >= 5 (but not at k = 2).",
                   "Aligned weight averages keep a working network (about 0.80, 0.875 after a short repair); raw averages collapse; only ensembles beat a single network."],
         results="results/compression", code="weightspace/compression/", script="scripts/C1_compression_and_combination.sh"),
    dict(id="S1", theme="analysis", title="How sure are the headline numbers?",
         question="Are the generators' margins over the bar larger than test-set noise?",
         setup=["95% bootstrap intervals over test images (2,000 resamples) for every method behind the headline claim, paired differences to the originals, one-sided bootstrap p-values, and McNemar tests between generated and original networks."],
         findings=["The hypernetwork's margin is clear of zero everywhere except G2's Fashion-MNIST, where the intervals touch or include zero (seed 2: +0.10 [-0.14, +0.33]): there the honest claim is \"at least as good\".",
                   "Paired with G2's caveat: being better is plausibly explained by ensemble distillation plus extra training, which a compute-matched control would have to confirm."],
         results="results/statistics", code="weightspace/analysis/statistics.py", script="scripts/S1_statistics.sh"),
    dict(id="P0", theme="prototype", title="The first pipeline",
         question="Can a contrastive autoencoder + latent diffusion generate working MLP weights, and does a contrastive latent space beat reconstruction-only?",
         setup=["300 Fashion-MNIST MLPs (784-128-64-32-10) with varied learning rate, epochs and data fraction (accuracy 0.32-0.89, mean 0.806); Git Re-Basin alignment; a 1024-wide autoencoder with a contrastive term (alpha 0.5) or reconstruction only (alpha 1.0); a DDPM in the 256-d latent; an accuracy-conditioned variant with classifier-free guidance."],
         findings=["Generated networks work (mean 0.47-0.51 against 0.10 for random weights, best 0.84) and are not copies of the zoo, but they stay far below it.",
                   "Unconditionally, contrastive is no better than reconstruction-only (0.469 vs 0.480). With accuracy guidance the contrastive latent is the best variant (0.509 mean, 0.837 max).",
                   "The ceiling is the autoencoder's reconstruction fidelity. This pipeline was replaced by G1's fixed-recipe zoo and fairer bar."],
         results="results/prototype", code="prototype/", script="scripts/P0_prototype.sh"),
]

ANSWER = [
    dict(theme="Representation", verdict="Yes, clearly",
         text="Weights reveal a network's accuracy and training history far above chance, once the symmetries of weight space are taken into account.",
         stat="R² 0.82", stat_label="test accuracy of unseen runs from weights (chance ≤ 0.02)"),
    dict(theme="Generation", verdict="Accurate, but not diverse",
         text="The best generator writes networks more accurate than normally trained ones, but they are essentially one network written many times, and the advantage is plausibly ensemble distillation plus extra training.",
         stat="5 of 5", stat_label="datasets where the hypernetwork beats the trained originals (4 statistically clear)"),
    dict(theme="Generalization", verdict="No",
         text="Nothing generalized usefully beyond what the generator had seen: new datasets, new merge pairings, new classes.",
         stat="0.864 vs 0.923", stat_label="best generator vs a trained head on 25 novel classes"),
    dict(theme="Compression & combination", verdict="Only in limited ways",
         text="Weight-space methods help only at the extremes; conventional methods (quantisation, ensembles) remain better.",
         stat="7.9x", stat_label="smaller with plain 4-bit quantisation, for -0.3 points"),
]

# ------------------------------------------------------------------------------------------------
# what the visualizer shows at the top of each study page: the methods compared (name, colour
# group or None, one line on what it is) and a few key numbers (value, what it is). The longer
# setup / findings texts above go to docs/studies.md only.
# ------------------------------------------------------------------------------------------------
def M(name, group, what):
    return dict(name=name, group=group, what=what)


METHODS = {
    "R1": [M("Raw weights", None, "the flattened parameters as trained"),
           M("Aligned weights", None, "weights after Git Re-Basin matching to one reference network"),
           M("Weight statistics", None, "per-tensor summary statistics (mean, spread, quantiles, norms)"),
           M("Singular values", None, "the spectrum of each weight matrix"),
           M("Probe outputs", None, "the network's outputs on 32 fixed probe images"),
           M("Learned invariant encoder", None, "permutation-invariant neuron-set encoder, trained to predict the properties"),
           M("Random features", "base", "control: random numbers in place of a representation"),
           M("Ridge / boosted trees", None, "predictors fitted on each fixed representation (better one reported)"),
           M("Chance", None, "boosted trees fitted to shuffled targets, best of 5 shuffles")],
    "R2": [M("Same representations as R1", None, "raw, aligned, statistics, singular values, probe outputs, random"),
           M("Learned invariant encoder", None, "every conv filter or neuron is one token"),
           M("Targets", None, "200 CIFAR-10 CNNs x 8 checkpoints, same hyperparameter ranges as R1")],
    "G1": [M("A  p-diff", "ae", "autoencoder over the weights + diffusion in its latent space"),
           M("B  SANE", "ae", "autoencoder over neuron tokens; new networks sampled from its latent space"),
           M("C  Weight DiT", "diff", "diffusion transformer directly on aligned weights"),
           M("D  Hypernetwork", "hyper", "noise -> weights, trained through the outputs of the networks it writes"),
           M("E1  Guided DiT", "diff", "DiT sampling nudged by the task-loss gradient at every step"),
           M("E2  Hypernetwork + diversity loss", "hyper", "extra losses that push samples apart"),
           M("E3  Task-tuned DiT", "diff", "DiT trained further with a task loss on its own clean-weight predictions"),
           M("E4  Latent hypernetwork", "hyper", "functional hypernetwork that writes SANE latents"),
           M("E6  Hyper-bagging", "hyper", "each sample tied to its own bootstrap view of the data"),
           M("Generate + fine-tune", "diff", "generated networks + 1k-6k batched SGD steps"),
           M("Trained from scratch, batched", "base", "100 networks trained together on the GPU (the fair baseline)"),
           M("Random start + fine-tune", "base", "the same fine-tune budget from random weights")],
    "G2": [M("Hypernetwork 6k / 12k", "hyper", "G1's D with 6,000 or 12,000 functional steps; 12k with 3 seeds"),
           M("DiT (+ guidance, + fine-tune)", "diff", "G1's C, E1 and generate-then-fine-tune chain"),
           M("Distillation control", "base", "networks trained from scratch with the hypernetwork's own loss and teacher"),
           M("Trained from scratch", "base", "1k, 3k and full-length training"),
           M("Random start + fine-tune", "base", "1k and 3k steps from random weights")],
    "G3": [M("wm10 / wm50 / wm200", None, "zoos of 10, 50 or 200 networks, weight matching"),
           M("wm200f", None, "final weights only (no training snapshots)"),
           M("raw200", None, "no symmetry handling (optionally with random-permutation augmentation)"),
           M("sort200 / am200 / wmscale200", None, "sorted units / activation matching / scale canonicalisation + matching"),
           M("Hypernetwork, latent hypernetwork", "hyper", "functional generators from G1"),
           M("DiT, + guidance, + fine-tune", "diff", "weight-copying generators from G1"),
           M("Output-loss DiT", "diff", "DiT trained only on what its predicted weights output"),
           M("SANE, p-diff", "ae", "autoencoder generators from G1")],
    "G4": [M("Hypernetwork 12k (+ 1k fine-tune)", "hyper", "G2's recipe on each architecture"),
           M("Output-loss DiT (+ 1k fine-tune)", "diff", "G3's output-loss DiT"),
           M("Distillation control", "base", "scratch training with the hypernetwork's loss"),
           M("Scratch, random start + 1k", "base", "baselines"),
           M("Targets", None, "Fashion-MNIST CNN (105,866 params), CIFAR-10 CNN (122,570), CIFAR-10 MLP (402,250)")],
    "G5": [M("Plain hypernetwork", "hyper", "G3 recipe on the scale-canonicalised 200-network zoo"),
           M("+ canonical repulsion", "hyper", "pushes samples apart in canonical weight space"),
           M("+ pull to own mix", "hyper", "pulls each seed towards its own mix of aligned originals"),
           M("+ off-data labels", "hyper", "seed-dependent labels for inputs off the data"),
           M("+ repulsion + off-data labels", "hyper", "both combined")],
    "X1": [M("Naive merge", "base", "average the hidden layers, stack the two heads; no training"),
           M("Naive merge + joint training", "base", "100 to 3,000 steps, or full training on both datasets"),
           M("MergeNet (regression)", "hyper", "transformer over both parents' neuron tokens, trained to match joint-trained merges"),
           M("MergeNet (functional / both)", "hyper", "trained through the merged network's outputs, or both losses"),
           M("v2 held-out pairing", None, "trained on two of MNIST+Fashion, MNIST+KMNIST, Fashion+KMNIST; tested on the third")],
    "X2": [M("Transfer from a hypernetwork sample", "hyper", "start from another dataset's generated network, 1,000 fine-tune steps"),
           M("Transfer from a DiT sample", "diff", "the same from a DiT sample"),
           M("Random start + 1k", "base", "reference: the same 1,000 steps from random weights"),
           M("Conditional hypernetwork", "hyper", "one hypernetwork told which of 3 datasets to write for")],
    "X3": [M("Class-subset generator", "hyper", "reads one token per class, writes a 784-128-64-|S| network for that subset"),
           M("Shared-body generators (round 2)", "hyper", "write only the head (or a body change) on a 103-way body"),
           M("Head on frozen body", "base", "linear head trained on the support images"),
           M("Class prototypes", "base", "nearest class mean of the support images' features"),
           M("Masked base model", "base", "the 78-class base network restricted to the task's classes"),
           M("Fair test (round 3)", None, "25 novel classes, known only through 32 support images each")],
    "C1": [M("Quantisation", None, "2 to 8 bits per weight, or float16"),
           M("Pruning (+ int8)", None, "global magnitude pruning, keep 1-50% of weights; optionally int8 values"),
           M("Low rank", None, "per-layer truncated SVD, rank 1-64"),
           M("Zoo projection", None, "k coefficients on the zoo's principal directions"),
           M("Zoo delta", None, "quantised difference to the zoo mean"),
           M("Subspace training", None, "train only k coordinates inside the zoo's (or a random) subspace"),
           M("Weight average (raw / aligned)", "hyper", "average N networks' weights, optionally a short repair"),
           M("Ensemble", "base", "average N networks' outputs")],
    "S1": [M("Bootstrap intervals", None, "2,000 resamples of the test images, 95% intervals"),
           M("Paired differences", None, "each method minus the originals on the same resampled images"),
           M("One-sided p-values", None, "bootstrap probability that the method is not above the originals"),
           M("McNemar tests", None, "each of 10 generated networks against each of the 10 originals")],
    "P0": [M("Zoo", None, "300 Fashion-MNIST MLPs (784-128-64-32-10), varied training; Git Re-Basin aligned"),
           M("Contrastive autoencoder", "ae", "reconstruction + NT-Xent term (alpha 0.5), 256-d latent"),
           M("Reconstruction-only autoencoder", "ae", "alpha 1.0, as in p-diff"),
           M("Latent DDPM", "ae", "diffusion in the autoencoder's latent"),
           M("Accuracy-conditioned DDPM", "ae", "conditioned on target accuracy, classifier-free guidance")],
}

KEYS = {
    "R1": [("0.82", "R² for test accuracy, learned encoder"), ("0.14", "R² for test accuracy, raw weights"),
           ("0.96", "R² for learning rate"), ("100%", "dataset identified from weights (chance 20%)")],
    "R2": [("0.78", "R² for test accuracy, learned encoder"), ("0.40", "aligned weights"), ("0.03", "raw weights"),
           ("0.97", "R² for initialisation scale")],
    "G1": [("0.892", "best hypernetwork (bar 0.8903)"), ("~1 ms", "per hypernetwork sample"),
           ("≈ 0", "hypernetwork ensemble gain (originals +0.55 pts)"), ("0.62 s", "DiT + 6k fine-tune per network (batched scratch 0.64 s)")],
    "G2": [("5 / 5", "datasets with the hypernetwork above the bar"), ("15 / 15", "seed repeats above bar and control"),
           ("0.03–0.11", "seed s.d. (points)"), ("−0.03 to −0.42", "DiT + guidance + 3k vs bar (points)")],
    "G3": [("0.860 → 0.310", "plain DiT, 10 → 200 networks"), ("0.10", "DiT without symmetry handling"),
           ("0.889–0.890", "hypernetwork at every zoo size"), ("0.869", "hypernetwork without alignment")],
    "G4": [("+0.68 / +4.13 / +1.87", "hypernetwork vs bar (points), per architecture"), ("2 / 3", "architectures above the distillation control"),
           ("−4 to −11", "output-loss DiT vs bar before fine-tune (points)"), ("≈ 0", "ensemble gain")],
    "G5": [("−0.11", "accuracy cost of canonical repulsion (points)"), ("+0.07", "ensemble gain with repulsion (points)"),
           ("+0.55", "ensemble gain of the originals (points)")],
    "X1": [("0.81–0.92", "merged, seen pairings"), ("~5 ms", "per merge"), ("0.79–0.90", "naive merge + 100 steps"),
           ("0.40–0.57", "merged, held-out pairing")],
    "X2": [("+2.5 to +4.7", "handwriting → EMNIST vs random start (points)"), ("−4 to −8", "into KMNIST (points)"),
           ("≈", "conditional vs separate hypernetworks")],
    "X3": [("0.864", "best generator, novel-class tasks"), ("0.923", "head trained on frozen body"), ("0.881", "class prototypes"),
           ("0.56 vs 0.78", "novel-class recall, generator vs head")],
    "C1": [("7.9x", "4-bit quantisation, −0.3 points"), ("0.766 vs 0.656", "2-bit zoo delta vs direct 2-bit"),
           ("+0.7 to +2.3", "zoo subspace vs random, k ≥ 5 (points)"), ("~0.80", "aligned weight average (0.875 repaired)")],
    "S1": [("8 / 8", "settings with the hypernetwork mean above the originals"), ("7 / 8", "above the distillation control"),
           ("+0.10 [−0.14, +0.33]", "Fashion-MNIST, seed 2 (points)")],
    "P0": [("0.47–0.51", "mean generated accuracy"), ("0.84", "best generated network"), ("0.806", "zoo mean"), ("0.10", "random weights")],
}
assert set(METHODS) == set(KEYS) == {s["id"] for s in STUDIES}


# ------------------------------------------------------------------------------------------------
def build(results: Path) -> dict:
    R = results
    runs: list[dict] = []
    logs: dict[str, dict] = {}

    # ---- G1 ----
    g1 = jl(R / "generation/families/experiments.jsonl")
    for r in g1:
        grp, ft, fam = g1_group(r["name"])
        runs.append(run_row(r, "G1", group=grp, ft=ft, family=fam, dataset="fmnist"))
    zoo1 = js(R / "generation/families/zoo_summary.json") or {}
    logs["G1"] = logs_of(R / "generation/families")

    # ---- G2 (+ X2 rows) ----
    for r in jl(R / "generation/datasets/experiments.jsonl"):
        fam = r.get("family", "")
        study = "X2" if fam in ("transfer", "hypernetwork-cond") else "G2"
        grp, ft = fam_group(fam)
        if r["name"].startswith(("scratch_kd",)):
            label = "Distillation control"
        else:
            label = fam
        runs.append(run_row(r, study, group=grp, ft=ft, family=label, dataset=r.get("dataset")))
    logs["G2"] = logs_of(R / "generation/datasets")
    logs["X2"] = logs_of(R / "generalization/transfer")

    # ---- G3 ----
    for r in jl(R / "generation/zoo_scale/experiments.jsonl"):
        m = r.get("meta") or {}
        grp, ft = fam_group(m.get("family", ""))
        runs.append(run_row(r, "G3", group=grp, ft=ft, family=m.get("family"), condition=m.get("condition"),
                            variant=m.get("variant"), dataset="fmnist"))
    logs["G3"] = logs_of(R / "generation/zoo_scale")
    cond = js(R / "generation/zoo_scale/conditions.json") or {}

    # ---- G4 ----
    for r in jl(R / "generation/conv_scaling/experiments.jsonl"):
        grp, ft = fam_group(r.get("family", ""))
        runs.append(run_row(r, "G4", group=grp, ft=ft, family=r.get("family"), arch=r.get("arch"), dataset=r.get("dataset"),
                            extra={k: v for k, v in (r.get("extra") or {}).items() if not isinstance(v, list)}))
    logs["G4"] = logs_of(R / "generation/conv_scaling")

    # ---- G5 ----
    for r in jl(R / "generation/distinct_samples/experiments.jsonl"):
        u = (r.get("extra") or {}).get("uniqueness") or {}
        runs.append(run_row(r, "G5", group="hyper", ft=False, family="hypernetwork", dataset="fmnist", uniq=u))
    logs["G5"] = logs_of(R / "generation/distinct_samples")

    # ---- R1 / R2 ----
    def rep(path):
        o = js(path)
        if not o:
            return None
        keep = {k: o.get(k) for k in ("n_runs", "ckpts", "n_train_runs", "n_test_runs", "targets", "reps", "chance",
                                      "dataset_id", "learned_invariance_max_change", "raw_change_under_permutation",
                                      "arch", "dataset")}
        sim = o.get("similarity")
        if isinstance(sim, dict):
            keep["similarity"] = {k: {kk: vv for kk, vv in v.items() if kk != "sample" and not isinstance(vv, list)} for k, v in sim.items()
                                  if isinstance(v, dict)}
        sc = o.get("scatter")
        if isinstance(sc, dict) and "true" in sc:
            keep["scatter"] = sc
        return keep
    rep_mlp, rep_cnn = rep(R / "representation/mlp/rep_results.json"), rep(R / "representation/cnn/rep_cnn_c.json")
    logs["R1"] = logs_of(R / "representation/mlp")
    logs["R2"] = logs_of(R / "representation/cnn")

    # ---- X1 ----
    merge = dict(v1=jl(R / "generalization/merging/experiments.jsonl"), v2=jl(R / "generalization/merging/experiments_v2.jsonl"))
    logs["X1"] = logs_of(R / "generalization/merging")

    # ---- X3 ----
    subsets = dict(summary=js(R / "generalization/class_subsets/summary.json"),
                   fair=js(R / "generalization/class_subsets/fair_summary.json"),
                   runs=[{k: v for k, v in r.items() if not isinstance(v, list)} for r in jl(R / "generalization/class_subsets/experiments.jsonl")])
    # every method's accuracy on every test task (rounds 1-2: tasks.json; fair test: fair_summary's base/novel groups)
    tasks = js(R / "generalization/class_subsets/tasks.json") or {}
    subsets["tasks"] = {t["tid"]: {k: t.get(k) for k in ("kind", "split", "size", "ds")} for t in tasks.get("tasks", [])}
    subsets["task_results"] = [dict(method=r.get("method"), family=r.get("family"), note=(r.get("note") or "").replace("Phase 2", "G2"),
                                    fair=str(r.get("method", "")).startswith("fair"),
                                    acc={tid: clean((v or {}).get("micro")) for tid, v in (r.get("tasks") or {}).items()})
                               for r in jl(R / "generalization/class_subsets/task_results.jsonl")]
    for tbl in (subsets["summary"] or {}, (subsets["fair"] or {}).get("table") or {}):
        for v in tbl.values():                    # notes written before the studies were renamed
            if isinstance(v, dict) and isinstance(v.get("note"), str):
                v["note"] = v["note"].replace("Phase 2", "G2")
    logs["X3"] = logs_of(R / "generalization/class_subsets")

    # ---- C1, S1, P0 ----
    comp = js(R / "compression/compress_results.json") or {}
    comp.pop("zoo_variance", None)
    logs["C1"] = logs_of(R / "compression")
    stats = js(R / "statistics/stats.json")
    logs["S1"] = logs_of(R / "statistics")
    proto = dict(summary=js(R / "prototype/summary.json"), conditional=js(R / "prototype/conditional_summary.json"),
                 figures={p.stem: "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")
                          for p in sorted((R / "prototype").glob("*.png"))})   # only P0 has results that exist only as figures
    logs["P0"] = logs_of(R / "prototype")

    return clean(dict(
        meta=dict(bar=BAR, built=datetime.date.today().isoformat(), n_runs=len(runs), results=str(R.relative_to(ROOT)) if R.is_relative_to(ROOT) else R.name),
        themes=THEMES, answer=ANSWER,
        studies=[dict({k: v for k, v in s.items() if k not in ("setup", "findings")}, methods=METHODS[s["id"]], keys=KEYS[s["id"]])
                 for s in STUDIES],
        runs=runs, zoo1=zoo1, conditions=cond, rep=dict(mlp=rep_mlp, cnn=rep_cnn), merge=merge, subsets=subsets,
        compression=comp, stats=stats, prototype=proto, logs=logs,
    ))


def studies_md() -> str:
    """docs/studies.md: the same study texts the visualizer shows, as Markdown."""
    out = ["# The studies", "",
           "<!-- generated by visualizer/build.py from its STUDIES list; edit there, not here -->", "",
           "Thirteen studies, grouped by the question they answer. Each lists what it asked, what was run,",
           "what it found, and where its code, runner and records are. The numbers are from `results/`;",
           "[evaluation.md](evaluation.md) defines the terms. The overall answer:", ""]
    for a in ANSWER:
        out.append(f"* **{a['theme']}: {a['verdict']}.** {a['text']}")
    for th, tl in THEMES:
        sts = [s for s in STUDIES if s["theme"] == th]
        if not sts:
            continue
        out += ["", f"## {tl}"]
        for s in sts:
            out += ["", f"### {s['id']}: {s['title']}", "", f"*{s['question']}*", "", "**What was run**", ""]
            out += [f"* {x}" for x in s["setup"]]
            out += ["", "**What it found**", ""]
            out += [f"* {x}" for x in s["findings"]]
            out += ["", f"Code: `{s['code']}` · Runner: `{s['script']}` · Records: `{s['results']}`"]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--out", default=str(HERE / "index.html"))
    a = ap.parse_args()
    data = build(Path(a.results).resolve())
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    html = (HERE / "template.html").read_text(encoding="utf-8")
    assert "/*__DATA__*/null" in html
    html = html.replace("/*__DATA__*/null", payload)
    Path(a.out).write_text(html, encoding="utf-8")
    print(f"wrote {a.out}: {len(html) / 1e6:.2f} MB, {data['meta']['n_runs']} generation runs")
    if Path(a.results).resolve() == (ROOT / "results").resolve():      # docs follow the committed record only
        (ROOT / "docs" / "studies.md").write_text(studies_md(), encoding="utf-8")
        print("wrote docs/studies.md")


if __name__ == "__main__":
    main()
