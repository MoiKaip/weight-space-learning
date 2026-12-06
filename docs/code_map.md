# Code map: original project layout → this repository

The experiments were first run from five separate working folders, organised by the order they
were done in ("phases"). This repository regroups the same code by research question. The code
itself is unchanged apart from imports, file paths, environment-variable names and comments.

Use this page when a raw log in `results/` or the original write-up mentions an old name.

## Studies

| Study | Name here | Original folder / name |
|---|---|---|
| P0 | prototype pipeline | `weight_diffusion/` ("Phase 0") |
| G1 | generator families | `arch_tests/` ("Phase 1") |
| G2 | five datasets (incl. distillation control, seed repeats) | `multi_tests/` ("Phase 2b"); seed repeats queued from `phase5/` |
| G3 | zoo size and symmetry handling | `zoo_tests/` ("Phase 3"), incl. the output-loss DiT ("L.6") and the reruns of four crashed runs (queued from `phase5/`) |
| G4 | CNNs and CIFAR-10 | `phase6/` ("Phase 6", scaling "until failure") |
| G5 | distinct samples | `phase6/` uniqueness runs ("L.7", "never the same network twice") |
| R1 | MLP representation | `phase5/` ("Phase 5a") |
| R2 | CNN representation | `phase6/` (`p6_rep.py`) |
| X1 | merging two networks | `merge_tests/` ("Phase 2a" = v1, "Phase 2c" = v2) |
| X2 | transfer, conditional hypernetwork | `multi_tests/` (`mt_transfer.py`, `mt_hyper.py --cond`) |
| X3 | class subsets | `phase4/` ("Phase 4") |
| C1 | compression and combination | `phase5/` ("Phase 5b/5c") |
| S1 | statistics | `phase6/` (`p6_stats.py`) |

The original write-up's parts map the same way: Part D → P0, Part E → G1, Parts G and J → X1,
Part I → G2 + X2, Part L → G3, Part M → X3, Part N → R1 + C1, Part O → G4, G5, R2 and S1,
Part Q → the overall synthesis. Its section labels "L.6" (output-loss DiT) and "L.7" (never the
same network twice) are part of G3 and G5 here.

## Modules

`weightspace/` is run as `python -m weightspace.<module>` from the repository root.

| New module | Original file |
|---|---|
| **Shared code (`core/`)** | |
| `core/mlp.py` | `arch_tests/src/common.py` |
| `core/transformer.py` | `arch_tests/src/nets.py` |
| `core/alignment.py` | `arch_tests/src/align.py` |
| `core/reporting.py` | `arch_tests/src/gen_utils.py` |
| `core/mlp_kclass.py` | `merge_tests/src/mcommon.py` |
| `core/datasets.py` | `multi_tests/src/mt.py` |
| `core/convnets.py` | `phase6/src/p6common.py` |
| `core/zoo_utils.py` | `phase5/src/p5common.py` |
| **G1 / G3 / G5 (`generation/families/`)** | `arch_tests/src/` |
| `train_zoo.py` | `train_zoo.py` |
| `pdiff.py` | `gen_pdiff.py` |
| `sane.py` | `gen_sane.py` |
| `dit.py` | `gen_dit.py` |
| `dit_guided.py` | `gen_dit_guided.py` |
| `dit_task_tuned.py` | `gen_dit_func.py` |
| `dit_output_loss.py` | `gen_dit_out.py` |
| `hypernetwork.py` | `gen_hyper.py` |
| `latent_hypernetwork.py` | `gen_sane_latent.py` |
| `finetune.py` | `gen_ft.py` |
| `distinctness.py` | `uniq.py` |
| `compare.py` | `compare.py` |
| **G2 (`generation/datasets/`)** | `multi_tests/src/` |
| `train_zoo.py`, `hypernetwork.py`, `dit.py`, `distill_control.py` | `mt_zoo.py`, `mt_hyper.py`, `mt_dit.py`, `mt_kd.py` |
| **G3 (`generation/zoo_scale/`)** | `zoo_tests/src/` |
| `build_zoo200.py`, `make_conditions.py` | `build_zoo200.py`, `make_conditions.py` |
| **G4 (`generation/conv_scaling/`)** | `phase6/src/` |
| `train_zoo.py`, `generators.py` | `p6_zoo.py`, `p6_gen.py` |
| **R1 / R2 (`representation/`)** | |
| `build_zoo.py`, `probes.py` | `phase5/src/p5_repzoo.py`, `p5_rep.py` |
| `cnn_probes.py` | `phase6/src/p6_rep.py` |
| **X1 (`generalization/merging/`)** | `merge_tests/src/` |
| `build_parents.py`, `build_pairs.py`, `evaluate.py`, `merge_generator.py` | `build_zoo.py`, `build_pairs.py`, `meval.py`, `gen_merge.py` |
| `pairings.py`, `build_kmnist_parents.py`, `merge_generator_v2.py` | `m2.py`, `build_km.py`, `gen_merge2.py` |
| **X2** `generalization/transfer.py` | `multi_tests/src/mt_transfer.py` |
| **X3 (`generalization/class_subsets/`)** | `phase4/src/` (same file names: `common`, `nets`, `tasks`, `finetune_zoo`, `class_tokens`, `baselines`, `generator`, `summary`, `fair_prep`, `fair_baselines`, `fair_summary`) |
| **C1** `compression/compress_and_combine.py` | `phase5/src/p5_compress.py` |
| **S1** `analysis/statistics.py` | `phase6/src/p6_stats.py` |
| **P0** `prototype/*.py` | `weight_diffusion/src/*.py` (same names) |

Not carried over: report builders and HTML templates (replaced by `visualizer/`), the old local
results explorer app, two backup copies of `gen_hyper.py`, and a Colab notebook.

## Run scripts

| New | Original |
|---|---|
| `scripts/G1_generator_families.sh` | `arch_tests/run_*.sh` queues plus runs started by hand (those reconstructed from their logged configurations), in run order |
| `scripts/G2_five_datasets.sh`, `X2_transfer.sh` | `multi_tests/run_all.sh`, `run_queue2.sh` |
| `scripts/G3_zoo_size_and_symmetry.sh` | `zoo_tests/run_phase3*.sh`, `run_outloss.sh` |
| `scripts/G4_conv_scaling.sh`, `G5_distinct_samples.sh`, `S1_statistics.sh` | `phase6/run_phase6.sh`, `run_phase6_followup.sh` |
| `scripts/R_representation.sh`, `C1_compression_and_combination.sh` | `phase5/run_phase5_queue.sh` |
| `scripts/X1_merging.sh` | `merge_tests/run_queue1.sh` (v1) and the v2 commands from the write-up |
| `scripts/X3_class_subsets.sh` | `phase4/run_phase4*.sh`, `run_diag.sh` |
| `scripts/P0_prototype.sh` | `weight_diffusion/run_pipeline.sh` and the commands in its README |

## Environment variables

| New | Original |
|---|---|
| `WS_SMOKE` | `MT_SMOKE`, `P4_SMOKE`, `P5_SMOKE`, `P6_SMOKE` |
| `WS_FAMILIES_DIR` | `ARCH_WORK_DIR` |
| `WS_LOG` | `ARCH_LOG` |
| `WS_EXP_META`, `WS_EXP_NOTE` | `EXP_META`, `EXP_NOTE` |
| `WS_TEACHER_N`, `WS_PERM_AUG`, `WS_DIFF_PRED`, `WS_UNIQ_EVAL` | same names without `WS_` |
| `WS_DATA`, `WS_WORK`, `WS_RESULTS` | new (paths used to be hard-coded) |

## Result folders

| `results/…` | Original |
|---|---|
| `generation/families/` | `arch_tests/results/` |
| `generation/datasets/` | `multi_tests/results/` (+ seed-repeat logs from `phase5/results/`) |
| `generation/zoo_scale/` | `zoo_tests/results/` |
| `generation/conv_scaling/` | `phase6/results/` (scaling runs) |
| `generation/distinct_samples/` | `phase6/results/uniq.jsonl` → `experiments.jsonl` |
| `representation/mlp/`, `representation/cnn/` | `phase5/results/rep_*`, `phase6/results/rep_cnn_c.json` |
| `generalization/merging/` | `merge_tests/results/` |
| `generalization/transfer/` | `multi_tests/results/log_transfer*`, `log_hyper_cond*` |
| `generalization/class_subsets/` | `phase4/results/` |
| `compression/` | `phase5/results/compress_*` |
| `statistics/` | `phase6/results/stats.*` |
| `prototype/` | `weight_diffusion/results/` |
