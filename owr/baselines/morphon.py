"""Diffeomorphic Morphon started from a predicted displacement.

The update follows Janssens et al. (2011): a local phase step, certainty-weighted
accumulation, exponential composition and normalised convolution of the residual
field. It shares the phase measurements of OWR, which isolates the difference in
the estimator. Table D.15 also couples it with the shared field of OWR.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from ..metrics import folding_percent
from ..ops import compose, exponential, gaussian_smooth, matvec3, soft_limit, solve3, trace3
from ..refine import Refiner, reduce_system


@dataclass(frozen=True)
class MorphonConfig:
    """Settings of the Morphon. ``iterations=30`` gives Morphon-30."""

    iterations: int = 30
    sigma: float = 1.0   # width of the normalised convolution, voxels
    kappa: float = 0.5   # initial certainty relative to the mean of the first step


@torch.no_grad()
def morphon(refiner: Refiner, moving: torch.Tensor, displacement: torch.Tensor,
            config: MorphonConfig = MorphonConfig()) -> torch.Tensor:
    """Iterate the classical update. The first step uses the two coarser bands."""
    initial, field, certainty = displacement, displacement.clone(), None
    for step in range(config.iterations):
        bands = 2 if step == 0 else 3
        limit = refiner.bank.wavelengths[bands - 1] / 4
        m = refiner.measure(moving, field, bands)
        current = trace3(m.tensor)[:, None] / 3
        eye = torch.eye(3, device=field.device).view(1, 3, 3, 1, 1, 1)
        update = solve3(m.tensor + 1e-3 * current.clamp_min(1e-12)[:, None] * eye, m.moment)
        update = update * (limit / update.norm(dim=1, keepdim=True).clamp_min(limit))
        if certainty is None:
            certainty = config.kappa * current.mean(dim=(1, 2, 3, 4), keepdim=True).expand_as(current)
        step_field = current / (certainty + current + 1e-12) * update
        field = compose(field, exponential(step_field, refiner.config.squarings))
        certainty = (certainty**2 + current**2) / (certainty + current + 1e-12)
        field, certainty = _normalised_convolution(field, initial, certainty, config.sigma)
    return field


@torch.no_grad()
def coupled_morphon(refiner: Refiner, moving: torch.Tensor, displacement: torch.Tensor,
                    config: MorphonConfig = MorphonConfig(iterations=10),
                    folding_margin: Optional[float] = 0.05) -> torch.Tensor:
    """Morphon accumulation with the OWR solve (DM+C in Table D.15).

    A step is halved up to three times while folding exceeds that of the supplied
    field by more than ``folding_margin`` percentage points. If no step qualifies,
    the iteration stops and the last accepted field is returned.
    """
    initial, field, certainty = displacement, displacement.clone(), None
    cap = None if folding_margin is None else folding_percent(initial, inclusive=True) + folding_margin
    for step in range(config.iterations):
        bands = 2 if step == 0 else 3
        limit = refiner.bank.wavelengths[bands - 1] / 4
        m = refiner.measure(moving, field, bands)
        current = trace3(m.tensor)[:, None] / 3
        a, t_l, m_l = reduce_system(m)
        shared = refiner.basis.solve(t_l, m_l, refiner.config.gamma)
        local = solve3(a, m.moment - matvec3(m.tensor, shared))
        local = gaussian_smooth(soft_limit(local, limit), refiner.config.smooth)
        if certainty is None:
            certainty = config.kappa * current.mean(dim=(1, 2, 3, 4), keepdim=True).expand_as(current)
        update = soft_limit(shared, refiner.config.limit_shared)
        update = update + current / (certainty + current + 1e-12) * local
        new_certainty = (certainty**2 + current**2) / (certainty + current + 1e-12)
        scale = 1.0
        for _ in range(4):
            proposal = compose(field, exponential(scale * update, refiner.config.squarings))
            proposal, smoothed = _normalised_convolution(proposal, initial, new_certainty, config.sigma)
            if cap is None or folding_percent(proposal, inclusive=True) <= cap:
                break
            scale /= 2
        else:
            return field
        field, certainty = proposal, smoothed
    return field


def _normalised_convolution(field, initial, certainty, sigma):
    """Certainty-weighted smoothing of the residual field and of its certainty."""
    weight = gaussian_smooth(certainty, sigma).clamp_min(1e-12)
    smoothed = initial + gaussian_smooth(certainty * (field - initial), sigma) / weight
    return smoothed, gaussian_smooth(certainty * certainty, sigma) / weight
