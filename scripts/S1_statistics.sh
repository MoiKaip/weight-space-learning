#!/usr/bin/env bash
# S1 - Statistics for the headline numbers (results/statistics).
#
# 95% bootstrap intervals over test images (2,000 resamples) for every method that matters for the
# headline claim, paired differences to the originals with one-sided bootstrap p-values, McNemar
# tests between generated and original networks, and the spread across hypernetwork seeds.
# Needs G2 (all five datasets, including the seed repeats) and G4. A few GPU-minutes.
. "$(dirname "$0")/lib.sh"
use_study statistics
step stats analysis.statistics
say "S1 finished"
