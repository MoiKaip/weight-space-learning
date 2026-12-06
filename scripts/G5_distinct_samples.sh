#!/usr/bin/env bash
# G5 - "A generator that never outputs the same network twice" (results/generation/distinct_samples).
#
# The G1 hypernetwork collapses: its 100 samples are effectively one network. Three extra losses
# are tried, alone and combined, against the plain recipe with the same uniqueness evaluation:
#   uniq_canon   repulsion between samples in canonical space (scale canonicalisation + weight matching)
#   uniq_assign  pull each latent seed towards its own convex mix of aligned originals
#   uniq_fn      seed-determined labelling of off-data inputs (functional difference)
# All on G3's wmscale200 zoo condition. Needs G3 (steps zoo200 + conditions). About 1 GPU-hour.
. "$(dirname "$0")/lib.sh"
use_study generation/distinct_samples
export WS_LOG="$LOGDIR/experiments.jsonl"
export WS_TEACHER_N=10
export WS_FAMILIES_DIR="$WORK_ROOT/generation/zoo_scale/wmscale200"

uq() { local name=$1; shift
  WS_EXP_META="{\"condition\":\"wmscale200\",\"variant\":\"$name\",\"family\":\"hypernetwork\"}" \
  step "$name" generation.families.hypernetwork --s2_steps 6000 --lam 0 --kd 0.7 --tag "$name" "$@"; }

WS_UNIQ_EVAL=1 uq uniq_base                       # plain recipe, scored with the uniqueness evaluation
uq uniq_canon    --uniq_canon 1.0
uq uniq_assign   --uniq_assign 1.0
uq uniq_fn       --uniq_fn 0.5
uq uniq_canon_fn --uniq_canon 1.0 --uniq_fn 0.5
say "G5 finished"
