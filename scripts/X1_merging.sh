#!/usr/bin/env bash
# X1 - Merging two networks into one (results/generalization/merging).
#
# v1  An MNIST parent A_i and a Fashion-MNIST parent B_j (both 784-128-64-10) must become one
#     784-128-64-20 network that does both. 96 parents of each kind, 32 jointly trained 20-way
#     networks; 512 training pairs from parents 0-79, 64 test pairs from unseen parents 80-95.
#     MergeNet (a transformer over both parents' neuron tokens, residual on the naive merge) is
#     trained with three objectives and two controls.          -> experiments.jsonl
# v2  The right merge must depend on the parents: a third pool (KMNIST) gives three pairings;
#     each generator trains on two pairings and is tested on the held-out third.
#                                                              -> experiments_v2.jsonl
# About 6 GPU-hours.
. "$(dirname "$0")/lib.sh"
use_study generalization/merging

# ---- v1 ----
step zoo   generalization.merging.build_parents   # parents A (MNIST), B (Fashion-MNIST), joint C
step pairs generalization.merging.build_pairs     # 576 pairs + their trained merges C_ij, baselines
step g_reg        generalization.merging.merge_generator --tag g_reg  --steps 10000 --w_reg 1 --w_ce 0 --w_kd 0 \
     --note "match the trained merges C_ij only (regression)"
step g_func       generalization.merging.merge_generator --tag g_func --steps 10000 --w_reg 0 --w_ce 1 --w_kd 1 \
     --note "functional only: 20-way CE + distillation from its own parents"
step g_both       generalization.merging.merge_generator --tag g_both --steps 10000 --w_reg 1 --w_ce 1 --w_kd 1 \
     --note "regression to C_ij + CE + parent distillation"
step g_both_nores generalization.merging.merge_generator --tag g_both_nores --steps 10000 --w_reg 1 --w_ce 1 --w_kd 1 --residual 0 \
     --note "as g_both, but generated from scratch instead of correcting the naive merge"
step g_ce         generalization.merging.merge_generator --tag g_ce   --steps 10000 --w_reg 0 --w_ce 1 --w_kd 0 \
     --note "control: 20-way CE only, no parent distillation (does distillation make merges follow their parents?)"

# ---- v2 ----
step km generalization.merging.build_kmnist_parents   # KMNIST parents + per-pairing baselines
for h in 2 1 0; do
  step "merge2_res_h$h" generalization.merging.merge_generator_v2 --tag "res_h$h" --holdout $h --residual 1
done
step merge2_nores_h2 generalization.merging.merge_generator_v2 --tag nores_h2 --holdout 2 --residual 0
say "X1 finished"
