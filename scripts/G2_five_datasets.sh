#!/usr/bin/env bash
# G2 - The best recipes on five datasets (results/generation/datasets).
#
# MNIST, Fashion-MNIST, KMNIST, EMNIST letters (26 classes), EMNIST balanced (47 classes); the
# target is a 784-128-64-k MLP. Per dataset:
#   zoo_<ds>        10 originals (+ snapshots, aligned) and the baselines: scratch 1k/3k/full
#                   (batched), random start + 1k fine-tune
#   hyper_d6_<ds>   functional hypernetwork, G1's D6 recipe (6k functional steps)
#   dit_<ds>        weight DiT, + task-loss guidance (scale 0.1), + 1k / 3k batched fine-tunes
#   hyper_12k_<ds>  the same hypernetwork with 12k functional steps (the headline result)
#   kd_<ds>         distillation control: networks trained from scratch with the hypernetwork's
#                   loss (same teacher, same KD weight) - is the generator needed at all?
#   seed repeats    hyper_12k with generator seeds 1 and 2 (spread across generator trainings)
# The transfer and conditional-hypernetwork runs that reuse these zoos are in X2_transfer.sh.
# About 16 GPU-hours.
. "$(dirname "$0")/lib.sh"
use_study generation/datasets
DSS="mnist kmnist emnist_letters emnist_balanced fmnist"

for ds in $DSS; do
  step "zoo_$ds"      generation.datasets.train_zoo   --ds $ds
  step "hyper_d6_$ds" generation.datasets.hypernetwork --ds $ds --tag hyper_d6 \
       --note "D6 recipe: IMLE 1.5k + 6k functional steps, distillation 0.7, no prior"
  step "dit_$ds"      generation.datasets.dit          --ds $ds
done
for ds in $DSS; do
  step "hyper_12k_$ds" generation.datasets.hypernetwork --ds $ds --tag hyper_12k --s2_steps 12000 \
       --note "D6 recipe with 12k functional steps"
done
for ds in mnist fmnist kmnist emnist_letters emnist_balanced; do
  step "kd_$ds" generation.datasets.distill_control --ds $ds
done
# generator-seed repeats of the headline hypernetwork (run after everything above, one job at a time)
for s in 1 2; do
  for ds in mnist fmnist kmnist emnist_letters emnist_balanced; do
    step "hyper_12k_s${s}_$ds" generation.datasets.hypernetwork --ds $ds --tag "hyper_12k_s$s" --s2_steps 12000 --seed $s \
         --note "D6 recipe with 12k functional steps, generator seed $s (repeat of hyper_12k)"
  done
done
say "G2 finished"
