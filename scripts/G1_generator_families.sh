#!/usr/bin/env bash
# G1 - Generator families on Fashion-MNIST (results/generation/families).
#
# The 10-network zoo (784-128-64-10 MLPs), Git Re-Basin alignment, then five generator families
# and every iteration on them, in the order they were run. Each generator writes 100 networks,
# scores them on the test set, and appends one row to experiments.jsonl (with its note).
#   A  p-diff                (autoencoder + latent diffusion)       generation/families/pdiff.py
#   B  SANE                  (token autoencoder + KDE sampling)     generation/families/sane.py
#   C  weight DiT            (diffusion transformer on weights)     generation/families/dit.py
#   D  functional hypernetwork                                      generation/families/hypernetwork.py
#   E  combinations: guided DiT sampling (E1), diversity losses (E2), task-tuned DiT (E3),
#      latent hypernetwork on the SANE decoder (E4), generate + batched fine-tune (E5),
#      hyper-bagging (E6)
# Ends with the fair baseline: 100 networks trained from scratch together on the GPU.
# About 14 GPU-hours on an RTX 3060 Laptop (6 GB) at full power.
. "$(dirname "$0")/lib.sh"
use_study generation/families

# run <tag> <note> <module> [args...]  (the note is stored with the run's record)
run() { local tag=$1 note=$2 mod=$3; shift 3
  WS_EXP_NOTE="$note" step "$tag" "generation.families.$mod" --tag "$tag" "$@"; }

# ---- the zoo and its alignment --------------------------------------------------------------------
step zoo   generation.families.train_zoo           # 10 originals; the bar = their mean test accuracy
step align core.alignment                          # Git Re-Basin weight matching to original 0

# ---- baselines of the four families ---------------------------------------------------------------
run pdiff  "A baseline: conv AE 5k steps (noise in 0.025 / latent 0.1) + latent DiT 6k steps, DDIM100" pdiff
run sane   "B baseline: transformer AE 6k steps (recon + 0.1 contrastive), KDE on top-30 anchors, 2 rounds x 500 draws" sane
run dit    "C baseline: DiT d256x6, 10k steps, bs32, DDIM100" dit --steps 10000
run hyper  "D baseline: IMLE 1500 steps then CE+0.5*IMLE 3000 steps, M=8 models/step" hypernetwork

# ---- D: hypernetwork iterations -------------------------------------------------------------------
run hyper_kd       "D2: same as hyper + distill from zoo ensemble (alpha 0.7, T 4)" hypernetwork --kd 0.7 --T 4
run hyper_kd_long  "D3: D2 + weaker IMLE prior (lam 0.5->0.1) + longer functional stage (3k->6k steps)" hypernetwork --kd 0.7 --T 4 --lam 0.1 --s2_steps 6000
run hyper_kd_12k   "D4: D3 with functional stage doubled again (6k->12k steps)" hypernetwork --kd 0.7 --T 4 --lam 0.1 --s2_steps 12000
run hyper_m16      "D5: D3 recipe with 16 models per functional step instead of 8" hypernetwork --kd 0.7 --T 4 --lam 0.1 --s2_steps 6000 --M 16
run hyper_noprior  "D6: D3 recipe with no IMLE prior in stage 2 (lam 0) - does diversity collapse?" hypernetwork --kd 0.7 --T 4 --lam 0.0 --s2_steps 6000
run hyper_kd09     "D7: D3 recipe with distillation weight 0.9" hypernetwork --kd 0.9 --T 4 --lam 0.1 --s2_steps 6000
run hyper_deep8    "D8: D3 recipe with an 8-block hypernetwork (was 6)" hypernetwork --kd 0.7 --T 4 --lam 0.1 --s2_steps 6000 --depth 8
run hyper_nostage1 "D9: D3 recipe without the IMLE stage 1 (functional training from scratch)" hypernetwork --kd 0.7 --T 4 --lam 0.1 --s1_steps 0 --s2_steps 6000
run hyper_kd_20k   "D10: D4 recipe with 20k functional steps" hypernetwork --kd 0.7 --T 4 --lam 0.1 --s2_steps 20000

# ---- A / B variations -----------------------------------------------------------------------------
run sane_r4     "B2: SANE with 4 subsampling rounds x 1000 draws" sane --rounds 4 --draw 1000
run pdiff_ae10k "A2: p-diff with a 2x longer autoencoder (10k steps)" pdiff --ae_steps 10000

# ---- E1: task-loss guided sampling of the trained DiT (no retraining) ------------------------------
run x_dit_guided      "E1: DiT sampling + task-loss guidance (scale 0.5, last 60% of steps, 30 refine steps)" dit_guided --scale 0.5
run x_dit_guided_s2   "E1b: guidance twice as strong (scale 1.0)" dit_guided --scale 1.0
run x_dit_guided_r100 "E1c: scale 1.0 + 100 refine steps at t=0" dit_guided --scale 1.0 --refine 100
run x_dit_guided_s02  "E1d: DiT guided sampling, gentler scale 0.2" dit_guided --scale 0.2
run x_dit_guided_s01  "E1e: DiT guided sampling, scale 0.1" dit_guided --scale 0.1
run x_dit_guided_s03  "E1f: DiT guided sampling, scale 0.3" dit_guided --scale 0.3
run x_dit_guided_s02_r0  "E1g: scale 0.2 with no refinement steps after diffusion" dit_guided --scale 0.2 --refine 0
run x_dit_guided_s02_all "E1h: scale 0.2 guiding every step (start 1.0 instead of last 60%)" dit_guided --scale 0.2 --start 1.0
run x_dit_guided_s005 "E1i: DiT guided sampling, scale 0.05" dit_guided --scale 0.05
run x_dit_guided_s003 "E1j: DiT guided sampling, scale 0.03" dit_guided --scale 0.03

# ---- E3: diffusion keeps diversity; add the task loss to its clean-weight prediction ----------------
run x_dit_func    "E3: DiT fine-tuned 4k steps with diffusion loss + 0.1 x task/distillation loss on x0_hat (t<300)" dit_task_tuned --gamma 0.1
run x_dit_func_g1 "E3b: same with task-loss weight 1.0" dit_task_tuned --gamma 1.0
run x_func_guided_s02 "E1+E3: gentle guidance (0.2) on the task-fine-tuned DiT from E3" dit_guided --scale 0.2 --ckpt gen_x_dit_func.pt --base_run x_dit_func

# ---- E2: hypernetwork with explicit diversity pressure (D5 recipe: M16, lam 0.1, 6k steps, kd 0.7) --
H="--kd 0.7 --T 4 --lam 0.1 --s2_steps 6000 --M 16"
run x_hyper_ncl        "E2: D5 recipe + negative-correlation diversity loss (beta 0.5)" hypernetwork $H --div_ncl 0.5
run x_hyper_ncl2       "E2b: negative-correlation beta 2.0" hypernetwork $H --div_ncl 2.0
run x_hyper_spread     "E2c: D5 recipe + weight-space spread hinge to the originals' spacing (weight 1.0)" hypernetwork $H --div_l2 1.0
run x_hyper_spread_ncl "E2d: spread hinge 1.0 + negative-correlation 0.5 together" hypernetwork $H --div_l2 1.0 --div_ncl 0.5

# ---- E6: hyper-bagging (functional diversity from bootstrap views of the data) ---------------------
run x_hyper_bag    "E6: hyper-bagging, 32 bootstrap views, no distillation (D5 recipe otherwise)" hypernetwork --views 32 --kd 0.0 --lam 0.1 --s2_steps 6000 --M 16
run x_hyper_bag_kd "E6b: hyper-bagging with distillation 0.7 (tests whether distillation causes the collapse)" hypernetwork --views 32 --kd 0.7 --T 4 --lam 0.1 --s2_steps 6000 --M 16
run x_hyper_bag_v8 "E6c: hyper-bagging with only 8 views, no distillation" hypernetwork --views 8 --kd 0.0 --lam 0.1 --s2_steps 6000 --M 16

# ---- E4: latent hypernetworks on the frozen SANE decoder (uses sane_r4) ----------------------------
run x_sane_latent      "E4: latent hypernet on frozen SANE decoder; IMLE in latent 1.5k + task loss 6k (M16, latent prior 0.1)" latent_hypernetwork
run x_sane_latent_ncl  "E4b: E4 + negative-correlation diversity (beta 0.5)" latent_hypernetwork --div_ncl 0.5
run x_sane_latent_lam1 "E4c: E4 with a 10x stronger latent IMLE prior (1.0) to hold diversity" latent_hypernetwork --lam 1.0

# ---- E5: generate, then fine-tune all 100 together; random-init controls ---------------------------
for S in 100 300 1000; do
  run x_ft_dit_$S    "E5: 100 DiT samples fine-tuned together for $S steps (CE, Adam 3e-4 cosine, batch 128)" finetune --base dit --steps $S
  run x_ft_random_$S "E5 control: 100 random initializations, same $S-step batched fine-tune" finetune --base random --steps $S
done
run x_ft_sane_300        "E5: 100 SANE (B2) samples fine-tuned together for 300 steps" finetune --base sane_r4 --steps 300
run x_ft_pdiff_1000      "E5: 100 p-diff (A2) samples fine-tuned together for 1000 steps" finetune --base pdiff_ae10k --steps 1000
run x_ft_dit_3000        "E5b: DiT samples + 3000-step shared-batch fine-tune" finetune --base dit --steps 3000
run x_ft_dit_1000_ind    "E5c: DiT samples + 1000-step fine-tune, independent image batch per model" finetune --base dit --steps 1000 --indep
run x_ft_dit_3000_ind    "E5d: DiT samples + 3000-step fine-tune, independent batches" finetune --base dit --steps 3000 --indep
run x_ft_random_3000_ind "E5 control: random init + 3000-step fine-tune, independent batches" finetune --base random --steps 3000 --indep
run x_ft_guided_1000_ind "E5e: gently guided DiT samples (E1d, 0.8806) + 1000-step fine-tune, independent batches" finetune --base x_dit_guided_s02 --steps 1000 --indep
run x_ft_guided_3000_ind "E5f: gently guided DiT samples (E1d) + 3000-step fine-tune, independent batches" finetune --base x_dit_guided_s02 --steps 3000 --indep
run x_ft_func_1000_ind   "E5g: task-tuned DiT samples (E3) + 1000-step fine-tune, independent batches" finetune --base x_dit_func --steps 1000 --indep
run x_ft_pdiff_3000_ind  "E5h: p-diff (A2) samples + 3000-step fine-tune, independent batches" finetune --base pdiff_ae10k --steps 3000 --indep
run x_ft_s01_1000_ind    "E5i: scale-0.1 guided DiT samples (E1e, 0.8842) + 1000-step fine-tune, independent batches" finetune --base x_dit_guided_s01 --steps 1000 --indep
run x_ft_s01_3000_ind    "E5j: scale-0.1 guided DiT samples (E1e) + 3000-step fine-tune, independent batches" finetune --base x_dit_guided_s01 --steps 3000 --indep
run x_ft_s01_3000        "E5k: scale-0.1 guided DiT samples (E1e) + 3000-step fine-tune, shared batch" finetune --base x_dit_guided_s01 --steps 3000
run x_ft_dit_6000_ind    "E5l: DiT samples + 6000-step fine-tune, independent batches" finetune --base dit --steps 6000 --indep
run x_ft_s01_6000_ind    "E5m: scale-0.1 guided DiT samples + 6000-step fine-tune, independent batches" finetune --base x_dit_guided_s01 --steps 6000 --indep
run x_ft_guided_6000_ind "E5n: scale-0.2 guided DiT samples + 6000-step fine-tune, independent batches" finetune --base x_dit_guided_s02 --steps 6000 --indep
run x_ft_random_6000_ind "E5 control: random init + 6000-step fine-tune, independent batches" finetune --base random --steps 6000 --indep

# ---- the fair baseline: 100 networks trained from scratch together, the originals' recipe -----------
B="Fair baseline: 100 models trained from scratch together, originals' recipe (Adam 1e-3, cosine)"
run x_batched_scratch      "$B, full 7,800 steps" finetune --base random --steps 7800 --lr 1e-3 --indep
run x_batched_scratch_1000 "$B shortened to 1000 steps" finetune --base random --steps 1000 --lr 1e-3 --indep
run x_batched_scratch_2000 "$B shortened to 2000 steps" finetune --base random --steps 2000 --lr 1e-3 --indep
run x_batched_scratch_3000 "$B shortened to 3000 steps" finetune --base random --steps 3000 --lr 1e-3 --indep

# ---- side-by-side comparison of every run (comparison.json / comparison.png) -----------------------
step compare generation.families.compare
say "G1 finished"
