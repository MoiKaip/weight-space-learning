#!/usr/bin/env bash
# R1 + R2 - Representation: do a network's weights encode its behaviour and training history?
# (results/representation/mlp and results/representation/cnn)
#
# R1  400 Fashion-MNIST MLPs with randomly drawn learning rate, weight decay, data fraction, label
#     noise and initialisation scale, 9 checkpoints each (3,600 networks). Seven representations of
#     each network (raw, aligned, statistics, spectral, learned neuron-set encoder, output probe,
#     random control) predict 8 properties of held-out runs, against a shuffled-target chance level.
#     The probes step also uses G2's five-dataset zoos for the "which dataset?" test, so run G2 first.
# R2  the same test on a 200-run CIFAR-10 CNN zoo (8 checkpoints each).
# About 2.5 GPU-hours.
. "$(dirname "$0")/lib.sh"

use_study representation/mlp
step repzoo representation.build_zoo      # the 400-run hyperparameter zoo -> work/representation/repzoo.pt
step rep    representation.probes         # -> rep_results.json
say "R1 finished"

use_study representation/cnn
step rep_cnn_c representation.cnn_probes --arch cnn_c    # -> rep_cnn_c.json
say "R2 finished"
