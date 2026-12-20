"""Cross-slice batch correction of observed spot embeddings for spatial domains."""

from itertools import combinations
from numbers import Integral

import numpy as np
import torch

from .graph import _mutual_indices


def _slice_shifts(z, groups, k):
    """Fit one translation per slice by minimizing squared distances of all MNN pairs."""
    # Each matched pair (i, j) requests shift_a - shift_b = z_j - z_i.
    # Accumulate the normal equations over slices so only a small system is solved.
    n = len(groups)
    laplacian = np.zeros((n, n))
    rhs = np.zeros((n, z.shape[1]))
    for a, b in combinations(range(n), 2):
        left, right = groups[a], groups[b]
        i, j = _mutual_indices(z[left], z[right], k)
        delta = (z[right[j]] - z[left[i]]).sum(axis=0)
        rhs[a] += delta
        rhs[b] -= delta
        laplacian[a, a] += len(i)
        laplacian[b, b] += len(i)
        laplacian[a, b] -= len(i)
        laplacian[b, a] -= len(i)
    # The common translation is arbitrary. Preserve the original centroid of all spots.
    shifts = np.linalg.lstsq(laplacian, rhs, rcond=None)[0]
    return shifts - np.average(shifts, axis=0, weights=[len(group) for group in groups])


@torch.no_grad()
def correct_latent(z: torch.Tensor, slices, k: int) -> torch.Tensor:
    """Match reciprocal neighbors in latent space and remove slice-level shifts.

    Each (..., n, H) input contains one observed representation per spot, after any
    paired-assay fusion. Euclidean MNNs are recomputed for each leading batch.
    Using a common shift within each slice preserves within-slice distances. This
    inference step leaves the fitted graph and molecular reconstructions unchanged.
    """
    if isinstance(k, bool) or not isinstance(k, Integral) or k < 0:
        raise ValueError("k must be a nonnegative integer")
    slices = np.asarray(slices)
    if z.ndim < 2 or slices.shape != (z.shape[-2],):
        raise ValueError("Expected one slice identifier per latent spot")
    labels, ids = np.unique(slices, return_inverse=True)
    if k == 0 or len(labels) < 2:
        return z
    groups = [np.flatnonzero(ids == i) for i in range(len(labels))]
    # The CPU search and small linear solve use double precision even for float32 inputs.
    views = z.detach().to(device="cpu", dtype=torch.float64).numpy().reshape(-1, *z.shape[-2:])
    corrected = np.empty_like(views)
    for view, result in zip(views, corrected, strict=True):
        result[:] = view + _slice_shifts(view, groups, k)[ids]
    return z.new_tensor(corrected).reshape_as(z)
