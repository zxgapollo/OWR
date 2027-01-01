"""Paired subject bootstrap used for the intervals in Tables 8, 10 and 12."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def paired_bootstrap(differences: np.ndarray, subjects: Sequence[Sequence[str]], draws: int = 10_000,
                     level: float = 0.95, seed: int = 0) -> Dict[str, float]:
    """Mean paired difference with a percentile interval from resampled subjects.

    Parameters
    ----------
    differences
        ``(pairs,)`` or ``(baselines, pairs)``. Baselines get equal weight.
    subjects
        Subjects of each pair. A pair of two subjects is weighted by the product
        of their multiplicities in a draw. List a patient once when both images
        belong to the same patient, and leave out an atlas that stays fixed.
    """
    d = np.atleast_2d(np.asarray(differences, dtype=np.float64)).mean(0)
    if len(d) != len(subjects):
        raise ValueError("One subject tuple is required per pair")
    names = sorted({s for pair in subjects for s in pair})
    column = {s: i for i, s in enumerate(names)}
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=draws).astype(np.float64)
    weights = np.ones((draws, len(d)))
    for j, pair in enumerate(subjects):
        for s in set(pair):
            weights[:, j] *= counts[:, column[s]]
    total = weights.sum(1)
    keep = total > 0
    means = weights[keep] @ d / total[keep]
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return {"mean": float(d.mean()), "lo": float(lo), "hi": float(hi), "wins": int((d > 0).sum()), "pairs": len(d)}
