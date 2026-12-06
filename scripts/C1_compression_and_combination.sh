#!/usr/bin/env bash
# C1 - Compression and combination (results/compression).
#
# Compression: accuracy vs compression ratio for per-network methods (quantisation, pruning,
# low-rank) and weight-space methods that use the zoo (projection onto the zoo's principal
# directions, delta to the zoo mean, training inside the zoo's subspace vs a random subspace),
# plus whether generated networks compress like trained ones.
# Combination: weight averages ("soups") of N networks, raw vs aligned, with and without a short
# repair, against the ensemble of the same N networks.
# Needs G3 (zoo200_raw.pt, the wm200 condition, and the wm200 hypernetwork / guided-DiT outputs).
# About 20 GPU-minutes.
. "$(dirname "$0")/lib.sh"
use_study compression
step compress compression.compress_and_combine
say "C1 finished"
