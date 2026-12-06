#!/usr/bin/env bash
# Every study, in dependency order (about 110 GPU-hours on an RTX 3060 Laptop GPU at full power).
# Each runner is resumable: start this script again after an interruption and finished steps are
# skipped. Studies can also be run one at a time; each script header lists what it needs first.
#
#   PYTHON=/path/to/python bash scripts/run_all.sh
#
# Outputs go to results_repro/ (run records) and work/ (weights); see scripts/lib.sh.
set -u
S="$(cd "$(dirname "$0")" && pwd)"

bash "$S/G1_generator_families.sh"           # needs nothing
bash "$S/G2_five_datasets.sh"                # needs nothing
bash "$S/X1_merging.sh"                      # needs nothing
bash "$S/X2_transfer.sh"                     # needs G2
bash "$S/X3_class_subsets.sh"                # needs G2
bash "$S/G3_zoo_size_and_symmetry.sh"        # needs G1
bash "$S/G5_distinct_samples.sh"             # needs G3
bash "$S/R_representation.sh"                # needs G2 (dataset-identification test)
bash "$S/C1_compression_and_combination.sh"  # needs G3
bash "$S/G4_conv_scaling.sh"                 # needs nothing
bash "$S/S1_statistics.sh"                   # needs G2 and G4
bash "$S/P0_prototype.sh"                    # needs nothing (the superseded first pipeline)
