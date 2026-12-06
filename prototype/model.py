"""The target model (SmallMLP) and weight (un)flattening utilities.

Weight flattening is the contract shared by every stage: the zoo, the alignment
step, the autoencoder, and the generation/reconstruction pipeline all represent a
network as a single 1-D vector with a fixed, deterministic ordering.
"""
from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn

from config import LAYER_SIZES


class SmallMLP(nn.Module):
    """784 -> 128 -> 64 -> 32 -> 10 MLP with ReLU activations."""

    def __init__(self):
        super().__init__()
        layers = []
        for i in range(len(LAYER_SIZES) - 1):
            layers.append(nn.Linear(LAYER_SIZES[i], LAYER_SIZES[i + 1]))
            if i < len(LAYER_SIZES) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        if x.dim() > 2:
            x = x.flatten(1)
        return self.net(x)


# ---------------------------------------------------------------------------
# Flatten / unflatten
# ---------------------------------------------------------------------------
# A fixed ordering of parameter names, derived once from a fresh model.
_REF = SmallMLP()
PARAM_SHAPES: "OrderedDict[str, torch.Size]" = OrderedDict(
    (name, p.shape) for name, p in _REF.named_parameters()
)
PARAM_NUMEL = OrderedDict((name, int(torch.tensor(list(s)).prod()))
                          for name, s in PARAM_SHAPES.items())
WEIGHT_DIM = sum(PARAM_NUMEL.values())  # total number of parameters, computed


def flatten_state_dict(sd: "OrderedDict[str, torch.Tensor]") -> torch.Tensor:
    """Flatten a state_dict into a 1-D vector using the canonical ordering."""
    parts = [sd[name].reshape(-1) for name in PARAM_SHAPES]
    return torch.cat(parts)


def flatten_model(model: nn.Module) -> torch.Tensor:
    return flatten_state_dict(OrderedDict(model.named_parameters()))


def unflatten_to_state_dict(vec: torch.Tensor) -> "OrderedDict[str, torch.Tensor]":
    """Inverse of flatten_state_dict: vector -> named-parameter state_dict."""
    sd = OrderedDict()
    offset = 0
    for name, shape in PARAM_SHAPES.items():
        n = PARAM_NUMEL[name]
        sd[name] = vec[offset:offset + n].reshape(shape)
        offset += n
    assert offset == vec.numel(), f"size mismatch: {offset} vs {vec.numel()}"
    return sd


def model_from_vector(vec: torch.Tensor, device=None) -> SmallMLP:
    """Build a SmallMLP whose parameters are set from a flat weight vector."""
    model = SmallMLP()
    sd = unflatten_to_state_dict(vec.detach().cpu().float())
    # named_parameters keys are like "net.0.weight"; load into the module.
    model.load_state_dict(sd, strict=True)
    if device is not None:
        model = model.to(device)
    return model


if __name__ == "__main__":
    print(f"SmallMLP architecture: {LAYER_SIZES}")
    print(f"Total parameters (WEIGHT_DIM) = {WEIGHT_DIM}")
    for name, shape in PARAM_SHAPES.items():
        print(f"  {name:16s} {tuple(shape)}  ({PARAM_NUMEL[name]})")
    # round-trip sanity check
    m = SmallMLP()
    v = flatten_model(m)
    m2 = model_from_vector(v)
    v2 = flatten_model(m2)
    print("round-trip max abs diff:", (v - v2).abs().max().item())
