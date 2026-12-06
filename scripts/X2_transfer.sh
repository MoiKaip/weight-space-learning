#!/usr/bin/env bash
# X2 - Transfer between datasets, and one conditional hypernetwork for three datasets
# (logs in results/generalization/transfer; run records are appended to G2's
# results/generation/datasets/experiments.jsonl, families "xfer" and "hyper_cond").
#
#   transfer    start a network for dataset T from a generated / trained network of dataset S,
#               fine-tune 1,000 steps, compare with a random start after the same 1,000 steps
#   hyper_cond  one hypernetwork, conditioned on the dataset, for MNIST + Fashion-MNIST + KMNIST
# Needs G2 (zoos and generated networks of every dataset). About 1.5 GPU-hours.
. "$(dirname "$0")/lib.sh"
use_study generalization/transfer

step transfer   generalization.transfer
step hyper_cond generation.datasets.hypernetwork --ds mnist,fmnist,kmnist --cond --tag hyper_cond \
     --note "one conditional hypernetwork for MNIST, Fashion-MNIST and KMNIST (D6 recipe per dataset)"
say "X2 finished"
