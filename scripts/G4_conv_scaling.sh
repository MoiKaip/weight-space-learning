#!/usr/bin/env bash
# G4 - Scaling to convolutional networks and CIFAR-10 (results/generation/conv_scaling).
#
#   cnn_f   Fashion-MNIST CNN  (2 conv + 2 fc, 105,866 parameters)
#   cnn_c   CIFAR-10 CNN       (3 conv + 2 fc, 122,570 parameters)
#   mlp_c   CIFAR-10 MLP       (3072-128-64-10, 402,250 parameters)
# Per architecture: zoo of 10 (+ baselines), the functional hypernetwork (12k functional steps,
# + 1k fine-tune and a random-start control), and the output-loss DiT (+ 1k fine-tune).
# The original plan ran the CIFAR MLP's DiT only if its hypernetwork came within 1 point of the
# bar; it did (0.5418 vs 0.5232), so it is simply run here.
# About 9 GPU-hours.
. "$(dirname "$0")/lib.sh"
use_study generation/conv_scaling

for arch in cnn_f cnn_c mlp_c; do
  step "zoo_$arch"    generation.conv_scaling.train_zoo  --arch $arch
  step "hyper_$arch"  generation.conv_scaling.generators --arch $arch --mode hyper  --tag hyper_12k --steps 12000 --ft 1000 \
       --note "functional hypernetwork (D6 recipe, 12k functional steps)"
  step "ditout_$arch" generation.conv_scaling.generators --arch $arch --mode ditout --tag ditout    --steps 8000  --ft 1000 \
       --note "output-loss DiT (KL to target outputs + 0.3 CE), 8k steps"
done
say "G4 finished"
