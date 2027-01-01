"""Recoverable error and fitting error of the shared field (Theorem 1)."""
from __future__ import annotations

from typing import Dict, Optional

import torch

from ..ops import matvec3
from ..phase import Measurement
from ..refine import solve_lpr, solve_owr


def _mse(field: torch.Tensor, mask: Optional[torch.Tensor]) -> float:
    energy = field.square().sum(1)[0]
    return float((energy if mask is None else energy[mask]).mean())


def gain_decomposition(measurement: Measurement, basis, residual: torch.Tensor, gamma: float = 1e-4,
                       mask: Optional[torch.Tensor] = None) -> Dict[str, float]:
    """Gain of one quadratic OWR update over LPR for a known residual motion.

    Returns means over the evaluation voxels of

    ``W``      squared local error without measurement discrepancy,
    ``G0``     noise-free gain,
    ``kappa``  recovered fraction ``G0 / W``,
    ``G``      gain with the measured phase differences,
    ``B``      ``G0 - G``, the effect of measurement discrepancy.

    The shared field is fitted on the full grid.
    """
    ideal = measurement._replace(moment=matvec3(measurement.tensor, residual))
    local = _mse(residual - solve_lpr(ideal).total, mask)
    coupled = _mse(residual - solve_owr(ideal, basis, gamma).total, mask)
    measured = (_mse(residual - solve_lpr(measurement).total, mask)
                - _mse(residual - solve_owr(measurement, basis, gamma).total, mask))
    g0 = local - coupled
    return {"W": local, "G0": g0, "kappa": g0 / local, "G": measured, "B": g0 - measured}


def correction_by_axis(measurement: Measurement, basis, gamma: float = 1e-4,
                       mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Energy share of ``r_owr - r_loc`` along the weak, middle and strong axes."""
    extra = solve_owr(measurement, basis, gamma).total - solve_lpr(measurement).total
    tensors, vectors = measurement.tensor[0].permute(2, 3, 4, 0, 1), extra[0].permute(1, 2, 3, 0)
    if mask is not None:
        tensors, vectors = tensors[mask], vectors[mask]
    _, axes = torch.linalg.eigh(tensors.reshape(-1, 3, 3).double())
    energy = torch.einsum("nji,nj->ni", axes, vectors.reshape(-1, 3).double()).square().sum(0)
    return energy / energy.sum()
