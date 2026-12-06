"""Step 2: permutation alignment (Git Re-Basin weight matching).

Every model in the zoo is aligned to a single reference model (the most accurate
one) by permuting the hidden units of each layer to maximize correlation with the
reference. Permuting hidden units is an *exact* symmetry of an MLP: applying a
permutation to a layer's output units (rows of W_l, b_l) and the matching input
units of the next layer (columns of W_{l+1}) leaves the computed function
unchanged. Collapsing this symmetry before representation learning means the
autoencoder no longer has to learn invariance to ~10^(hundreds) equivalent
weight orderings.

The permutation for each hidden layer is found with the Hungarian algorithm
(scipy.optimize.linear_sum_assignment); because adjacent layers' permutations
interact, we iterate to convergence (coordinate descent), exactly as in
Ainsworth et al. 2022.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from config import HIDDEN_DIMS
from model import (PARAM_SHAPES, flatten_state_dict, model_from_vector,
                   unflatten_to_state_dict)

# Canonical linear-layer parameter names in order (weights/biases).
# SmallMLP -> net.0, net.2, net.4, net.6
_LINEAR_W = [n for n in PARAM_SHAPES if n.endswith(".weight")]
_LINEAR_B = [n for n in PARAM_SHAPES if n.endswith(".bias")]
N_HIDDEN = len(HIDDEN_DIMS)  # number of permutable hidden layers


def _identity_perms():
    return [np.arange(h) for h in HIDDEN_DIMS]


def _apply_perms(sd, perms):
    """Return a new state_dict with hidden-unit permutations applied.

    perms[h] is an array of target indices in reference order for hidden layer h.
    """
    out = {k: v.clone() for k, v in sd.items()}
    for li in range(len(_LINEAR_W)):
        W = out[_LINEAR_W[li]]
        b = out[_LINEAR_B[li]]
        # rows (output units): hidden layer `li` if li < N_HIDDEN else output (fixed)
        if li < N_HIDDEN:
            rperm = perms[li]
            W = W[rperm]
            b = b[rperm]
        # columns (input units): hidden layer `li-1` if li >= 1 else input (fixed)
        if li >= 1 and (li - 1) < N_HIDDEN:
            cperm = perms[li - 1]
            W = W[:, cperm]
        out[_LINEAR_W[li]] = W
        out[_LINEAR_B[li]] = b
    return out


def weight_matching(ref_sd, tgt_sd, iters=20, seed=0):
    """Find hidden-unit permutations aligning tgt to ref via coordinate descent."""
    perms = _identity_perms()
    rng = np.random.default_rng(seed)
    for _ in range(iters):
        changed = False
        for h in rng.permutation(N_HIDDEN):  # randomized coordinate order
            # Incoming linear layer feeds hidden h (its rows == hidden h units).
            Win_ref = ref_sd[_LINEAR_W[h]]
            bin_ref = ref_sd[_LINEAR_B[h]]
            Win_tgt = tgt_sd[_LINEAR_W[h]].clone()
            bin_tgt = tgt_sd[_LINEAR_B[h]].clone()
            # Its input columns are permuted by the previous hidden layer's perm.
            if h >= 1:
                Win_tgt = Win_tgt[:, perms[h - 1]]

            A = Win_ref @ Win_tgt.T                  # [n_h, n_h] incoming rows
            A = A + torch.outer(bin_ref, bin_tgt)    # incoming bias

            # Outgoing linear layer leaves hidden h (its columns == hidden h units).
            Wout_ref = ref_sd[_LINEAR_W[h + 1]]
            Wout_tgt = tgt_sd[_LINEAR_W[h + 1]].clone()
            # Its output rows are permuted by the next hidden layer's perm.
            if (h + 1) < N_HIDDEN:
                Wout_tgt = Wout_tgt[perms[h + 1]]
            A = A + Wout_ref.T @ Wout_tgt            # outgoing columns

            row_ind, col_ind = linear_sum_assignment(A.detach().cpu().numpy(),
                                                      maximize=True)
            new_perm = col_ind[np.argsort(row_ind)]
            if not np.array_equal(new_perm, perms[h]):
                changed = True
            perms[h] = new_perm
        if not changed:
            break
    return perms


def align_vector(ref_sd, tgt_vec, iters=20):
    tgt_sd = unflatten_to_state_dict(tgt_vec)
    perms = weight_matching(ref_sd, tgt_sd, iters=iters)
    aligned_sd = _apply_perms(tgt_sd, perms)
    return flatten_state_dict({k: aligned_sd[k] for k in PARAM_SHAPES})


def main():
    from config import ZOO_ALIGNED, ZOO_WEIGHTS
    blob = torch.load(ZOO_WEIGHTS, weights_only=False)
    W = blob["weights"].float()          # [N, D]
    acc = blob["test_acc"]
    N = W.shape[0]
    ref_idx = int(np.argmax(acc))
    print(f"Reference model: id={ref_idx} acc={acc[ref_idx]:.4f}")
    ref_sd = unflatten_to_state_dict(W[ref_idx])

    aligned = torch.empty_like(W)
    import time
    t0 = time.time()
    d_before = d_after = 0.0
    ref_vec = W[ref_idx]
    for i in range(N):
        if i == ref_idx:
            aligned[i] = W[i]
            continue
        av = align_vector(ref_sd, W[i])
        aligned[i] = av
        d_before += (W[i] - ref_vec).pow(2).sum().item()
        d_after += (av - ref_vec).pow(2).sum().item()
        if (i + 1) % 50 == 0:
            print(f"  aligned {i + 1}/{N}  ({time.time() - t0:.0f}s)")

    torch.save({**blob, "weights_aligned": aligned, "ref_idx": ref_idx}, ZOO_ALIGNED)
    print(f"\nSaved aligned zoo -> {ZOO_ALIGNED}")
    print(f"Mean L2^2 to reference:  before={d_before / (N - 1):.2f}  "
          f"after={d_after / (N - 1):.2f}  "
          f"(reduction {100 * (1 - d_after / d_before):.1f}%)")


if __name__ == "__main__":
    main()
