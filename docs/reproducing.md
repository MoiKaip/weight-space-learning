# Reproducing the experiments

Everything in `results/` can be regenerated from this repository. The full set is about
110 GPU-hours on the hardware it was first run on (one RTX 3060 Laptop GPU, 6 GB, at full
power), so most people will want to run one study at a time.

## 1. Environment

The experiments were run with Python 3.11 and the CUDA 12.4 build of PyTorch 2.6.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
# install the PyTorch build for your CUDA version first, e.g.
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

The runners in `scripts/` are bash scripts. On Windows, use Git Bash or WSL. Point them at your
interpreter with `PYTHON=/path/to/python` if `python` on your PATH is not the right one.

A CPU works for the smoke tests (below) but is far too slow for the real runs.

## 2. Data

```bash
python scripts/download_data.py              # MNIST, Fashion-MNIST, KMNIST, EMNIST, CIFAR-10 (~2.7 GB)
python scripts/download_data.py fmnist       # or only what one study needs
```

The files go to `data/` in torchvision's own layout (`FashionMNIST/raw/`, `MNIST/raw/`,
`KMNIST/raw/`, `EMNIST/raw/`, `cifar-10-batches-py/`), which the code reads directly. To keep
the data elsewhere, set `WS_DATA=/path/to/data` for both the download and the runs.

Behind a TLS-intercepting proxy, set `SSL_CERT_FILE` to a CA bundle that contains the proxy's
certificate before downloading.

| Study | Datasets |
|---|---|
| P0, G1, G3, G5, C1 | Fashion-MNIST |
| R1 | Fashion-MNIST (plus G2's zoos for the dataset-identification test) |
| G2, X2, X3 | MNIST, Fashion-MNIST, KMNIST, EMNIST |
| X1 | MNIST, Fashion-MNIST, KMNIST |
| G4 | Fashion-MNIST, CIFAR-10 |
| R2 | CIFAR-10 |
| S1 | everything G2 and G4 use |

## 3. Running a study

Each study has one runner. It calls the Python modules in the order the runs were originally
done, with the settings they were done with:

```bash
bash scripts/G1_generator_families.sh
```

| Runner | Needs first | Time (RTX 3060 Laptop) |
|---|---|---|
| `G1_generator_families.sh` | – | ~14 h |
| `G2_five_datasets.sh` | – | ~16 h |
| `X1_merging.sh` | – | ~6 h |
| `G4_conv_scaling.sh` | – | ~9 h |
| `P0_prototype.sh` | – | not timed separately |
| `X2_transfer.sh` | G2 | ~1.5 h |
| `X3_class_subsets.sh` | G2 | ~14 h |
| `R_representation.sh` | G2 (for the dataset-identification test) | ~2.5 h |
| `G3_zoo_size_and_symmetry.sh` | G1 (steps `zoo`, `align`) | ~40 h |
| `G5_distinct_samples.sh` | G3 (steps `zoo200`, `conditions`) | ~1 h |
| `C1_compression_and_combination.sh` | G3 (the wm200 zoo and its generators) | ~20 min |
| `S1_statistics.sh` | G2 and G4 | a few minutes |

`scripts/run_all.sh` runs all of them in a valid order.

Run one job at a time on a GPU. The runners are strictly sequential for that reason: two jobs
on one GPU distort each other's timings and can crash a 6 GB card.

### Where things go

| What | Where | In git? |
|---|---|---|
| Run records (`experiments.jsonl`, summaries) and the console log of every step (`log_<step>.txt`, `status.txt`) | `results_repro/<study>/` | no |
| Zoos, trained generators, generated weights, resume state | `work/` (about 30 GB after every study) | no |
| The original record | `results/` | yes, never written by a reproduction |

To append to `results/` instead, set `WS_RESULTS=$PWD/results`. To put the heavy files on
another disk, set `WS_WORK`.

### Resuming

Every finished step is recorded in `work/queue_state/`. If a runner is interrupted, start it
again: finished steps are skipped and it picks up at the first unfinished one. `FORCE=1`
re-runs everything. A step that fails is logged with its exit code and the queue continues.
Later steps that need its output then fail as well, so check `status.txt` for non-zero exit codes.

### Running a single step

The runners only call modules, so any step can be run by hand from the repository root, for example

```bash
python -m weightspace.generation.families.hypernetwork --tag my_hyper --s2_steps 12000 --kd 0.7
python -m weightspace.generation.datasets.hypernetwork --ds kmnist --tag hyper_12k --s2_steps 12000
```

Every module documents its arguments (`--help`) and the runners show the exact settings of each
recorded run. The prototype (P0) is the exception: its scripts use flat imports and run from
inside `prototype/`.

## 4. Smoke tests

`WS_SMOKE=1` shrinks step counts where a study supports it and writes to separate folders
(`results_smoke/`, `work/_smoke/`), so a whole runner can be checked in minutes:

```bash
WS_SMOKE=1 bash scripts/G2_five_datasets.sh
```

Some modules take their step counts only from the command line: the G1 generators, and the G2
hypernetwork and DiT (whose fine-tunes do shrink). Under `WS_SMOKE=1` those still train at full
length. For a quick check, run them directly with small `--steps` / `--s1_steps` / `--s2_steps`
values. Very small values can fail for reasons unrelated to the code: a one-cycle learning-rate
schedule needs a few dozen steps, some evaluations need at least 10 zoo networks, and the G2
generators sample in blocks of 50 (`--n_gen` must be a multiple of 50).

## 5. Comparing with the record

```bash
python visualizer/build.py --results results_repro --out visualizer/reproduction.html
```

builds the same visualizer from a reproduction, to compare against `visualizer/index.html`.

Expect small numerical differences. GPU kernels are not bit-for-bit deterministic, and dataset
loading orders depend on library versions. Timings depend on the GPU and on what else it is
doing. The conclusions rest on differences far larger than run-to-run noise (see S1 for the test-set
noise and G2 for the spread across generator seeds), but individual third-decimal values will
not match exactly.
