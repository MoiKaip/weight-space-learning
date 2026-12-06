#!/usr/bin/env bash
# G3 - Zoo size and symmetry handling (results/generation/zoo_scale).
#
# The 10 G1 originals are expanded to 200 networks with the identical recipe, and one zoo file is
# built per "condition" (symmetry handling x zoo size):
#   wm10 / wm50 / wm200   Git Re-Basin weight matching, 10 / 50 / 200 networks
#   wm200f                weight matching, final weights only (no snapshots)
#   raw200                no symmetry handling;  raw200 + WS_PERM_AUG=1 = random-permutation augmentation
#   sort200               reference-free canonical order (units sorted by weight norm)
#   am200                 activation matching (data-based Git Re-Basin)
#   wmscale200            positive-scale canonicalisation, then weight matching
# The G1 generator scripts are then re-run on each condition (WS_FAMILIES_DIR points them at it).
# Every run is still scored against the same bar (the 10 G1 originals, 0.89027), and the
# distillation teacher stays fixed to those 10 (WS_TEACHER_N=10) so zoo size and teacher
# strength are not confounded.
# Needs G1's zoo (scripts/G1_generator_families.sh, steps zoo + align). About 40 GPU-hours.
. "$(dirname "$0")/lib.sh"
use_study generation/zoo_scale
export WS_LOG="$LOGDIR/experiments.jsonl"
export WS_TEACHER_N=10

step zoo200     generation.zoo_scale.build_zoo200      # 190 new networks, seeds 10-199
step conditions generation.zoo_scale.make_conditions   # one zoo file per condition (+ conditions.json)

# run <condition> <variant> <family> <tag> <module> [args...]
run() { local c=$1 v=$2 fam=$3 tag=$4 mod=$5; shift 5
  WS_FAMILIES_DIR="$WORK_ROOT/generation/zoo_scale/$c" \
  WS_EXP_META="{\"condition\":\"$c\",\"variant\":\"$v\",\"family\":\"$fam\",\"perm_aug\":\"${WS_PERM_AUG:-0}\",\"diff_pred\":\"${WS_DIFF_PRED:-v}\",\"teacher_n\":\"${WS_TEACHER_N:-all}\"}" \
  step "$tag" "generation.families.$mod" --tag "$tag" "$@"; }
guided_ft() { local c=$1 v=$2 t=$3      # DiT -> + task-loss guidance 0.1 -> + 1k batched fine-tune
  run $c $v dit+guidance    ${t}_g01        dit_guided --ckpt gen_${t}.pt --base_run ${t} --scale 0.1
  run $c $v dit+guidance+ft ${t}_g01_ft1000 finetune --base ${t}_g01 --steps 1000 --indep; }
dit_chain() { local c=$1 v=$2 t=$3; shift 3; run $c $v dit ${t} dit "$@"; guided_ft $c $v $t; }
hyper()  { run $1 $2 hypernetwork $3 hypernetwork --s2_steps 6000 --lam 0 --kd 0.7 "${@:4}"; }
sane()   { run $1 $2 sane $3 sane --rounds 4 --draw 1000 "${@:4}"; }
latent() { run $1 $2 latent-hypernetwork $3 latent_hypernetwork --sane_ckpt gen_$4.pt --sane_run $4 "${@:5}"; }
pdiff()  { run $1 $2 pdiff $3 pdiff --ae_steps 10000 "${@:4}"; }

# ---- every family on the four core conditions: zoo size (10/50/200) and no symmetry handling --------
for c in wm200 raw200 wm10 wm50; do
  hyper $c base ${c}_hyper; dit_chain $c base ${c}_dit
  sane $c base ${c}_sane; latent $c base ${c}_latent ${c}_sane; pdiff $c base ${c}_pdiff
done

# ---- output-loss DiT: a weight DiT trained only on what its clean-weight prediction outputs ---------
O="--steps 6000 --ema 0.998"
run wm200  out_kd    dit-output-loss wm200_ditout     dit_output_loss $O
run wm200  out_kd_ce dit-output-loss wm200_ditout_ce  dit_output_loss $O --ce 0.5
run wm10   out_kd    dit-output-loss wm10_ditout      dit_output_loss $O
run wm10   out_kd_ce dit-output-loss wm10_ditout_ce   dit_output_loss $O --ce 0.5
run raw200 out_kd_ce dit-output-loss raw200_ditout_ce dit_output_loss $O --ce 0.5
run wm200 out_kd_ce+guidance dit-output-loss+guidance wm200_ditout_ce_g01 dit_guided --ckpt gen_wm200_ditout_ce.pt --base_run wm200_ditout_ce --scale 0.1

# ---- the other symmetry handlings (hypernetwork + DiT chain first, the rest later) -------------------
(export WS_PERM_AUG=1; hyper raw200 permaug raw200aug_hyper; dit_chain raw200 permaug raw200aug_dit)
for c in am200 wmscale200 sort200; do hyper $c base ${c}_hyper; dit_chain $c base ${c}_dit; done
hyper wm200f base wm200f_hyper; dit_chain wm200f base wm200f_dit           # final weights only

# ---- tuning the two best generators on wm200, one change at a time -----------------------------------
hyper wm200 lr2_1e-4 wm200_hyper_lr1e-4 --lr2 1e-4
hyper wm200 lr2_4e-4 wm200_hyper_lr4e-4 --lr2 4e-4
run wm200 ce_only hypernetwork wm200_hyper_ce  hypernetwork --s2_steps 6000 --lam 0 --kd 0
run wm200 kd_only hypernetwork wm200_hyper_kd1 hypernetwork --s2_steps 6000 --lam 0 --kd 1.0
(unset WS_TEACHER_N; hyper wm200 teacher_all200 wm200_hyper_t200)        # teacher = all 200 networks
run wm200 steps_3k  hypernetwork wm200_hyper_s3k  hypernetwork --s2_steps 3000  --lam 0 --kd 0.7
run wm200 steps_12k hypernetwork wm200_hyper_s12k hypernetwork --s2_steps 12000 --lam 0 --kd 0.7
dit_chain wm200 lr_1e-4 wm200_dit_lr1e-4 --lr 1e-4
dit_chain wm200 lr_6e-4 wm200_dit_lr6e-4 --lr 6e-4
(export WS_DIFF_PRED=eps; dit_chain wm200 pred_eps wm200_dit_eps)          # diffusion target: noise
(export WS_DIFF_PRED=x0;  dit_chain wm200 pred_x0  wm200_dit_x0)           # diffusion target: clean weights
dit_chain wm200 steps_5k  wm200_dit_s5k  --steps 5000
dit_chain wm200 steps_20k wm200_dit_s20k --steps 20000

# ---- least important: SANE / latent / p-diff on the remaining conditions, training lengths -----------
for c in am200 wmscale200 sort200; do sane $c base ${c}_sane; latent $c base ${c}_latent ${c}_sane; done
(export WS_PERM_AUG=1; sane raw200 permaug raw200aug_sane)
run wm200 ae_5k  pdiff wm200_pdiff_ae5k  pdiff --ae_steps 5000
run wm200 ae_20k pdiff wm200_pdiff_ae20k pdiff --ae_steps 20000
sane wm200 steps_3k  wm200_sane_s3k  --steps 3000
sane wm200 steps_12k wm200_sane_s12k --steps 12000
latent wm200 steps_3k  wm200_latent_s3k  wm200_sane --s2_steps 3000
latent wm200 steps_12k wm200_latent_s12k wm200_sane --s2_steps 12000
for c in am200 wmscale200 sort200; do pdiff $c base ${c}_pdiff; done
(export WS_PERM_AUG=1; pdiff raw200 permaug raw200aug_pdiff)
say "G3 finished"
