"""Residual errors along the axes of the fixed-image tensor (Sec. 3)."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def to_physical(tensors: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """Express voxel tensors ``(N, 3, 3)`` in physical units, ``S^-T T S^-1``."""
    s = np.asarray(spacing, dtype=np.float64)
    return tensors / (s[None, :, None] * s[None, None, :])


def principal_axes(tensors: np.ndarray):
    """Eigenvalues and eigenvectors, ordered from the weakest to the strongest axis."""
    t = np.asarray(tensors, dtype=np.float64)
    return np.linalg.eigh((t + t.transpose(0, 2, 1)) / 2)


def squared_components(errors: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Squared error components ``(N, 3)`` along the supplied axes."""
    return np.einsum("nji,nj->ni", axes, np.asarray(errors, dtype=np.float64)) ** 2


def axis_ratios(errors: np.ndarray, initial: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """RMS residual divided by RMS initial motion along each axis, pooled over landmarks."""
    return np.sqrt(squared_components(errors, axes).mean(0) / squared_components(initial, axes).mean(0))


def weak_share(errors: np.ndarray, axes: np.ndarray) -> float:
    """Fraction of the squared error along the weakest axis."""
    c = squared_components(errors, axes).sum(0)
    return float(c[0] / c.sum())


def permuted_weak_share(errors: np.ndarray, axes: np.ndarray, cases: np.ndarray, draws: int = 1000,
                        rng: Optional[np.random.Generator] = None) -> float:
    """Expected weak share after permuting the axes among the landmarks of each case."""
    rng = rng or np.random.default_rng(0)
    groups = [np.flatnonzero(cases == c) for c in np.unique(cases)]
    shares = []
    for _ in range(draws):
        order = np.arange(len(cases))
        for index in groups:
            order[index] = rng.permutation(index)
        shares.append(weak_share(errors, axes[order]))
    return float(np.mean(shares))
