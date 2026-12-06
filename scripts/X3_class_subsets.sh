#!/usr/bin/env bash
# X3 - A classifier for any chosen set of classes (results/generalization/class_subsets).
#
# The five G2 datasets are pooled into a bank of 103 classes. A generator reads one "class token"
# per class in a subset S and outputs a 784-128-64-|S| classifier for exactly those classes.
# Three rounds, in the order they were run:
#   1. generators that write every weight (12 held-out classes) + ablations
#   2. generators that start from a shared 103-way body (--base). This removes the early plateau of
#      round 1, but the body had been trained on the held-out classes, so it proves little.
#   3. the fair test: 25 novel classes never trained on by anything, each seen only through 32
#      support images; no zoo teacher, no class names, tokens from the support images.
# Needs G2's zoos. About 14 GPU-hours (round 3 alone: about 3.5 h).
. "$(dirname "$0")/lib.sh"
use_study generalization/class_subsets
M=generalization.class_subsets

# ---- round 1: benchmark, fine-tuned zoo, class tokens, baselines, generators ----------------------
step tasks     $M.tasks          # 12 held-out classes + 198 benchmark tasks -> tasks.json
step zoo_ft    $M.finetune_zoo   # zoo fine-tuned 1k more steps; the 103-way all-class model
step tokens    $M.class_tokens   # class tokens from the zoo (activations, weights, saliency)
step baselines $M.baselines      # all-class (raw / masked), specialists, scratch 1k / 5k
step hyper     $M.generator --arch hyper       --tag hyper
step tf        $M.generator --arch tf          --tag tf
step tf_staged $M.generator --arch tf --staged --tag tf_staged
step summary1  $M.summary
step tf_staged_all $M.generator --arch tf --staged --holdout none --tag tf_staged_all
step hyper_all     $M.generator --arch hyper       --holdout none --tag hyper_all
step ab_noramp $M.generator --arch tf --staged --ramp 0         --tag tf_staged_noramp --note "no curriculum: sizes 2-50 from the start"
step ab_inp    $M.generator --arch tf --staged --feats inp      --tag tf_staged_inp    --note "tokens: input-space features only (no hidden activations / weights)"
step ab_hid    $M.generator --arch tf --staged --feats hid,conf --tag tf_staged_hid    --note "tokens: hidden activations / weights only"
step ab_id     $M.generator --arch tf --staged --info id        --tag tf_staged_id     --note "class info = learned id (cannot describe unseen classes)"
step ab_noinfo $M.generator --arch tf --staged --info none      --tag tf_staged_noinfo --note "no class name / dataset, activations only"
step ab_kd0    $M.generator --arch tf --staged --kd 0           --tag tf_staged_kd0    --note "cross-entropy only, no zoo teacher"
step ab_ftsrc  $M.generator --arch tf --staged --tokens ft --teacher ft --tag tf_staged_ftsrc --note "tokens + teacher from the fine-tuned zoo"
step tf_staged_60k $M.generator --arch tf --staged --steps 60000 --tag tf_staged_60k
step tf_staged_big $M.generator --arch tf --staged --d 384 --depth 4 --tag tf_staged_big --note "d 384, 4 blocks per stage"
step summary $M.summary

# plateau diagnostic: does a shared starting body remove the early plateau? (validation curves only)
for v in "staged_none --arch tf --staged" "staged_allclass --arch tf --staged --base allclass" \
         "staged_random --arch tf --staged --base random" "tf_allclass --arch tf --base allclass"; do
  set -- $v; n=$1; shift
  step "diag_$n" $M.generator --steps 8000 --val_every 1000 --no_eval --tag "diag_$n" "$@"
done

# ---- round 2: a shared starting body ---------------------------------------------------------------
G="$M.generator --steps 12000"
step tf_base            $G --arch tf          --base allclass --tag tf_base
step tf_staged_base     $G --arch tf --staged --base allclass --tag tf_staged_base
step hyper_base         $G --arch hyper       --base allclass --tag hyper_base
step tf_staged_rbase    $G --arch tf --staged --base random   --tag tf_staged_rbase   --note "staged transformer, random learned starting body"
step tf_headonly        $G --arch tf          --base allclass --freeze_body --tag tf_headonly        --note "control: fixed 103-way body, only output rows generated"
step tf_staged_headonly $G --arch tf --staged --base allclass --freeze_body --tag tf_staged_headonly --note "control: fixed 103-way body, only output rows generated (staged)"
step summary_b1 $M.summary
step tf_base_all        $G --arch tf          --base allclass --holdout none --tag tf_base_all
step tf_staged_base_all $G --arch tf --staged --base allclass --holdout none --tag tf_staged_base_all
B="$G --arch tf --staged --base allclass"
step b_noramp $B --ramp 0         --tag tf_staged_base_noramp --note "no curriculum: sizes 2-50 from the start"
step b_inp    $B --feats inp      --tag tf_staged_base_inp    --note "tokens: input-space features only"
step b_hid    $B --feats hid,conf --tag tf_staged_base_hid    --note "tokens: hidden activations / weights only"
step b_id     $B --info id        --tag tf_staged_base_id     --note "class info = learned id (cannot describe unseen classes)"
step b_noinfo $B --info none      --tag tf_staged_base_noinfo --note "no class name / dataset"
step b_kd0    $B --kd 0           --tag tf_staged_base_kd0    --note "cross-entropy only, no zoo teacher"
step b_ftsrc  $B --tokens ft --teacher ft --tag tf_staged_base_ftsrc --note "tokens + teacher from the fine-tuned zoo"
step tf_staged_base_30k $M.generator --steps 30000 --arch tf --staged --base allclass --tag tf_staged_base_30k
step summary_b $M.summary

# ---- round 3: the fair test on 25 novel classes ----------------------------------------------------
F="$M.generator --holdout fair --tokens fair --feats inp,hid --info none --kd 0 --kmax 40 --keep_best"
step fair_prep      $M.fair_prep        # novel/base/meta-val split, 78-class body, support-image tokens
step fair_baselines $M.fair_baselines   # body + masked / prototypes / probe / ft100, scratch 1k / 5k
step fair_tf        $F --steps 60000 --arch tf          --tag fair_tf        --note "fair: no base, plain transformer"
step fair_tf_staged $F --steps 60000 --arch tf --staged --tag fair_tf_staged --note "fair: no base, staged transformer"
step fair_tf_px     $F --steps 60000 --arch tf --feats inp --tag fair_tf_px  --note "fair: no base, pixel-statistics tokens only (no trained network anywhere)"
step fair_summary1  $M.fair_summary
step fair_base      $F --steps 30000 --arch tf --staged --base fair   --tag fair_base     --note "fair: staged transformer from the 78-class body"
step fair_headonly  $F --steps 30000 --arch tf --staged --base fair --freeze_body --tag fair_headonly --note "fair control: fixed 78-class body, only output rows generated"
step fair_rbase     $F --steps 30000 --arch tf --staged --base random --tag fair_rbase    --note "fair: staged transformer, random learned body"
step fair_summary   $M.fair_summary     # -> fair_summary.md / fair_summary.json
say "X3 finished"
