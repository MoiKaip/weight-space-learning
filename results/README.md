# results/: the original run record

Every number in the write-up and the visualizer comes from the files in this folder. They are the
records written by the experiments when they were first run (October–November 2026), copied here
unchanged except for the small changes listed at the end. Model weights are not included: zoos,
generators and generated networks total about 30 GB and can be regenerated with `scripts/`.

Reproductions write to `results_repro/` by default and never touch this folder (see
[docs/reproducing.md](../docs/reproducing.md)).

## Layout

| Folder | Study | Main files |
|---|---|---|
| `generation/families/` | G1 | `experiments.jsonl` (67 runs), `zoo_summary.json` (the 10 originals), `comparison.json/.png`, `summary.json`, `notes.json`, `ideas.json` |
| `generation/datasets/` | G2 (+ X2 run records) | `experiments.jsonl` (112 rows: 85 G2 runs, 24 transfer runs, 3 conditional-hypernetwork rows) |
| `generation/zoo_scale/` | G3 | `experiments.jsonl` (106 runs, `meta` = condition / variant / family), `conditions.json` (zoo statistics, interpolation curves) |
| `generation/conv_scaling/` | G4 | `experiments.jsonl` (27 rows: 9 per architecture) |
| `generation/distinct_samples/` | G5 | `experiments.jsonl` (5 runs, `extra.uniqueness`) |
| `representation/mlp/` | R1 | `rep_results.json` (R² per representation × property, chance, dataset identification, similarity, scatter data) |
| `representation/cnn/` | R2 | `rep_cnn_c.json` |
| `generalization/merging/` | X1 | `experiments.jsonl` (v1), `experiments_v2.jsonl` (v2, with `held_out` and validation curves) |
| `generalization/transfer/` | X2 | console logs only; the records are in `generation/datasets/experiments.jsonl` |
| `generalization/class_subsets/` | X3 | `summary.json/.md` (rounds 1–2), `fair_summary.json/.md` (round 3), `task_results.jsonl` (every method × test task), `tasks.json`, `fair_split.json`, `experiments.jsonl` |
| `compression/` | C1 | `compress_results.json` |
| `statistics/` | S1 | `stats.json`, `stats.md` |
| `prototype/` | P0 | `summary.json`, `conditional_summary.json`, figures (accuracy and novelty, UMAP of the latent space, interpolation, conditional comparison) |

Every folder also has the console output of each step (`log_<step>.txt`) and, where runs were
queued, a status file (`status.txt`, `*_status.txt`) with start and finish times and exit codes.

## Run records (`experiments.jsonl`)

One JSON object per line, one line per generator run. The fields are defined in
[docs/evaluation.md](../docs/evaluation.md#scoring-a-generator). The `note` field was written when
each run was launched and says why it was run.

Read them with, for example:

```python
import json
runs = [json.loads(l) for l in open("results/generation/families/experiments.jsonl")]
best = max(runs, key=lambda r: r["test_mean"])
```

## Changes made when the repository was assembled

The studies were originally organised as numbered "phases" in separate folders
([docs/code_map.md](../docs/code_map.md) has the full mapping). Changes made when they were copied here:

* `generation/distinct_samples/experiments.jsonl` was `uniq.jsonl`.
* In `statistics/stats.json` the top-level keys `phase2` and `phase6` are now `G2` and `G4`, and the
  section headings in `stats.md` were renamed the same way. The current code writes these names.
* Absolute paths in console logs had the local home folder replaced by `~`
  (for example `~/OneDrive/Documents/Capstone/arch_tests/...`).

Nothing else was edited. Console logs, `note` fields and older summaries still use the original
names ("Phase 2", `arch_tests`, `ARCH_WORK_DIR`, …), because they record what actually ran.

## Known gaps in the record

* Four G3 runs crashed with a CUDA error on 26 Oct, when another job started on the same GPU. They
  were re-run alone on 3 Nov, and the records include the re-runs. The original queue logged them
  as "exit 0" because of a bug in its status line.
* The exact classifier-free-guidance sweep used for P0's conditional result was not logged. The
  record shows it reached w = 8.
* A compute-matched distillation control (G2) was planned but never run.
