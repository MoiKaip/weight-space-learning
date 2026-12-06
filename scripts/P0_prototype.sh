#!/usr/bin/env bash
# P0 - The first pipeline: contrastive autoencoder + latent diffusion (results/prototype).
#
# 300 Fashion-MNIST MLPs (784-128-64-32-10, 111,146 parameters) with varied learning rate, epochs
# and data fraction -> Git Re-Basin alignment -> a denoising autoencoder with a contrastive
# (NT-Xent) term (alpha 0.5) and a reconstruction-only ablation (alpha 1.0, p-diff style) ->
# a DDPM in the 256-d latent space -> 100 generated networks per variant -> evaluation.
# Then an accuracy-conditioned diffusion model with classifier-free guidance for both latents.
# This pipeline was superseded by the generator-families study (G1); see prototype/README.md.
# The scripts in prototype/ use flat imports, so they run from that folder.
. "$(dirname "$0")/lib.sh"
use_study prototype
cd "$REPO/prototype" || exit 1

pstep() { local name=$1; shift
  if [ "${FORCE:-0}" != 1 ] && grep -qx "ok $name" "$STATE" 2>/dev/null; then say "skip  $name"; return 0; fi
  say "start $name"; "$PY" -u "$@" > "$LOGDIR/log_$name.txt" 2>&1; local rc=$?
  say "done  $name (exit $rc)"; [ "$rc" = 0 ] && echo "ok $name" >> "$STATE"; return 0; }
CK="$WORK_ROOT/prototype/checkpoints"

pstep zoo             zoo_generation.py
pstep align           alignment.py
pstep ae_contrastive  autoencoder.py --alpha 0.5 --tag contrastive --epochs 200
pstep ae_recononly    autoencoder.py --alpha 1.0 --tag recononly --epochs 200
pstep diff_contrastive diffusion.py --ae_ckpt "$CK/autoencoder_contrastive.pt" --epochs 1000
pstep diff_recononly   diffusion.py --ae_ckpt "$CK/autoencoder_recononly.pt" --epochs 1000
pstep gen_contrastive  generate.py --diff_ckpt "$CK/diffusion_contrastive.pt" --n 100
pstep gen_recononly    generate.py --diff_ckpt "$CK/diffusion_recononly.pt" --n 100
pstep evaluate         evaluate.py --tags contrastive recononly
# accuracy-conditioned extension (classifier-free guidance). The recorded contrastive result used a
# guidance sweep that reached w = 8 (conditional_summary.json); the exact list was not logged.
pstep cdiff_contrastive conditional_diffusion.py --ae_ckpt "$CK/autoencoder_contrastive.pt"
pstep cdiff_recononly   conditional_diffusion.py --ae_ckpt "$CK/autoencoder_recononly.pt"
pstep cgen_contrastive  generate_conditional.py --diff_ckpt "$CK/diffusion_contrastive_cond.pt" --guidances 0 1.5 3 5 8
pstep cgen_recononly    generate_conditional.py --diff_ckpt "$CK/diffusion_recononly_cond.pt"
pstep compare_cond      compare_conditional.py
say "P0 finished"
