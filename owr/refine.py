"""Local phase refinement (LPR) and observability-weighted refinement (OWR).

Both refinements start from a predicted displacement and repeat three layers:
measure the phase quadratic at the current deformation, solve for an update in
closed form, and compose the update. They need the image pair and the predicted
field only. No network weights or gradients are used.

LPR solves each voxel separately (Eq. 6),

    r_loc = (T + Lambda I)^-1 m,

which shrinks poorly observed components towards zero. OWR centres the same
penalty on a smooth field ``Phi a`` and estimates both jointly (Eqs. 8 to 10).
Before limiting and smoothing the two are related by

    r_owr = r_loc + D Phi a,    D = Lambda (T + Lambda I)^-1,

so the shared motion enters in each direction with the weight that LPR lost.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple, Optional, Sequence

import torch

from .bases import FourierBasis
from .ops import compose, exponential, gaussian_smooth, matvec3, soft_limit, solve3, warp
from .phase import LogGaborBank, Measurement, damping, phase_normal_equations, pool


@dataclass(frozen=True)
class RefineConfig:
    """Settings of Algorithm 1. The defaults were used for every experiment."""

    wavelengths: Sequence[float] = (16.0, 8.0, 4.0)
    schedule: Sequence[int] = (2, 3, 3)   # active bands per layer, coarse to fine
    bandwidth: float = 0.55               # log-Gabor bandwidth ratio
    rho: float = 2.5                      # pooling width, voxels
    beta: float = 0.3                     # local damping
    beta0: float = 0.010001               # volume-wide damping
    order: int = 2                        # largest Fourier frequency, K = (2 * order + 1)^3
    gamma: float = 1e-4                   # relative ridge on the shared coefficients
    limit_shared: float = 4.0             # component limit of the shared field, voxels
    smooth: float = 1.0                   # smoothing of the limited local term, voxels
    squarings: int = 4                    # scaling and squaring steps


class Update(NamedTuple):
    """Quadratic solution of one layer, before limiting and smoothing."""

    shared: Optional[torch.Tensor]  # Phi a, or None for LPR
    local: torch.Tensor             # r_loc for LPR, the departure s for OWR

    @property
    def total(self) -> torch.Tensor:
        return self.local if self.shared is None else self.shared + self.local


def reduce_system(m: Measurement):
    """Eliminate the local departure by a Schur complement (Eq. 9).

    Returns ``A = T + Lambda I``, ``T_L = D T`` and ``m_L = D m``.
    """
    eye = torch.eye(3, device=m.tensor.device, dtype=m.tensor.dtype).view(1, 3, 3, 1, 1, 1)
    a = m.tensor + m.damping[:, None, None] * eye
    t_l = torch.stack([solve3(a, m.tensor[:, :, j]) for j in range(3)], dim=2) * m.damping[:, None, None]
    t_l = 0.5 * (t_l + t_l.transpose(1, 2))
    return a, t_l, m.damping[:, None] * solve3(a, m.moment)


def solve_lpr(m: Measurement) -> Update:
    """Damped local step (Eq. 6)."""
    eye = torch.eye(3, device=m.tensor.device, dtype=m.tensor.dtype).view(1, 3, 3, 1, 1, 1)
    return Update(None, solve3(m.tensor + m.damping[:, None, None] * eye, m.moment))


def solve_owr(m: Measurement, basis, gamma: float = 1e-4) -> Update:
    """Joint solution for the shared field and the local departure (Eq. 10)."""
    a, t_l, m_l = reduce_system(m)
    shared = basis.solve(t_l, m_l, gamma)
    return Update(shared, solve3(a, m.moment - matvec3(m.tensor, shared)))


def solve_scalar(m: Measurement, basis, gamma: float = 1e-4, factor: float = 1.0) -> Update:
    """Control with one transfer weight per voxel (Eq. D.1).

    The shared field is the one fitted by OWR. Its directional weights ``D`` are
    replaced by ``min(1, factor * tr(D) / 3)``. ``factor=1`` keeps the mean weight.
    """
    a, t_l, m_l = reduce_system(m)
    shared = basis.solve(t_l, m_l, gamma)
    eye = torch.eye(3, device=a.device, dtype=a.dtype)
    inverse_trace = sum(solve3(a, eye[k].view(1, 3, 1, 1, 1).expand_as(m.moment))[:, k] for k in range(3))
    alpha = (factor * m.damping * inverse_trace / 3).clamp(0, 1)
    return Update(shared, solve3(a, m.moment) - (1 - alpha[:, None]) * shared)


def solve_sequential(m: Measurement, basis, gamma: float = 1e-4) -> Update:
    """Control that freezes the local step before fitting the shared field (Eq. D.2)."""
    _, _, m_l = reduce_system(m)
    return Update(basis.solve(m.tensor, m_l, gamma), solve_lpr(m).local)


class Refiner:
    """Refine predicted displacements for one fixed image.

    The filter bank and the fixed-image responses are computed once, so the same
    object can refine several starting fields of the same pair.

    Parameters
    ----------
    fixed
        Fixed image ``(B, 1, D, H, W)``, scaled to ``[0, 1]`` as for the networks.
    config
        Solver settings.
    basis
        Optional replacement for the Fourier basis of the configuration.
    bank
        Optional filter bank to reuse between pairs of equal shape.
    chunk
        Number of filters processed at a time. ``None`` processes all of them,
        which is fastest. A small value such as 3 lowers peak memory: the
        fixed-image responses are then recomputed at every layer.
    """

    METHODS = ("lpr", "owr", "scalar", "sequential")

    def __init__(self, fixed: torch.Tensor, config: RefineConfig = RefineConfig(), basis=None,
                 bank: Optional[LogGaborBank] = None, chunk: Optional[int] = None):
        if fixed.ndim != 5 or fixed.shape[1] != 1:
            raise ValueError("Expected an image of shape (B, 1, D, H, W)")
        self.fixed, self.config, self.chunk = fixed.float(), config, chunk
        self.shape = tuple(fixed.shape[2:])
        self.bank = bank or LogGaborBank(self.shape, config.wavelengths, config.bandwidth, fixed.device)
        if self.bank.shape != self.shape:
            raise ValueError("The filter bank was built for another volume shape")
        self._basis = basis
        self._fixed_response = None
        if chunk is None:
            with torch.no_grad():
                self._fixed_response = self.bank.respond(self.fixed)

    @property
    def basis(self):
        if self._basis is None:
            self._basis = FourierBasis(self.shape, self.config.order, self.fixed.device)
        return self._basis

    def measure(self, moving: torch.Tensor, displacement: torch.Tensor, bands: int) -> Measurement:
        """Pooled phase quadratic at the current deformation, from the ``bands`` coarsest scales."""
        warped = warp(moving.float(), displacement)
        # Filters are ordered from coarse to fine.
        count = int((self.bank.band < bands).sum())
        if self.chunk is None:
            q_f, dq_f = self._fixed_response
            use = slice(0, count)
            q_m, dq_m = self.bank.respond(warped, use)
            tensor, moment = phase_normal_equations(q_f[:, use], dq_f[:, use], q_m, dq_m)
        else:
            tensor = moment = 0.0
            for start in range(0, count, self.chunk):
                use = slice(start, min(start + self.chunk, count))
                t, m = phase_normal_equations(*self.bank.respond(self.fixed, use), *self.bank.respond(warped, use))
                tensor, moment = tensor + t, moment + m
        tensor, moment = pool(tensor, moment, self.config.rho)
        return Measurement(tensor, moment, damping(tensor, self.config.beta, self.config.beta0))

    def solve(self, measurement: Measurement, method: str = "owr", scalar_factor: float = 1.0) -> Update:
        """Closed-form update of one layer."""
        if method == "lpr":
            return solve_lpr(measurement)
        if method == "owr":
            return solve_owr(measurement, self.basis, self.config.gamma)
        if method == "scalar":
            return solve_scalar(measurement, self.basis, self.config.gamma, scalar_factor)
        if method == "sequential":
            return solve_sequential(measurement, self.basis, self.config.gamma)
        raise ValueError(f"Unknown method {method!r}; choose from {self.METHODS}")

    def velocity(self, update: Update, bands: int) -> torch.Tensor:
        """Limit both terms and smooth the local one (Eqs. 7 and F.2).

        The local limit is one quarter of the finest active wavelength.
        """
        limit = self.bank.wavelengths[bands - 1] / 4.0
        v = gaussian_smooth(soft_limit(update.local, limit), self.config.smooth)
        return v if update.shared is None else soft_limit(update.shared, self.config.limit_shared) + v

    def apply(self, displacement: torch.Tensor, update: Update, bands: int) -> torch.Tensor:
        """Compose the exponential of the limited update with the current map."""
        return compose(displacement, exponential(self.velocity(update, bands), self.config.squarings))

    @torch.no_grad()
    def __call__(self, moving: torch.Tensor, displacement: torch.Tensor, method: str = "owr",
                 scalar_factor: float = 1.0) -> torch.Tensor:
        """Run all layers and return the refined displacement."""
        if moving.shape != self.fixed.shape:
            raise ValueError("Fixed and moving images must share one grid")
        if displacement.shape != (self.fixed.shape[0], 3, *self.shape):
            raise ValueError("Expected a displacement of shape (B, 3, D, H, W) on the image grid")
        u = displacement.float()
        for bands in self.config.schedule:
            update = self.solve(self.measure(moving, u, bands), method, scalar_factor)
            u = self.apply(u, update, bands)
        return u


def refine(fixed: torch.Tensor, moving: torch.Tensor, displacement: torch.Tensor, method: str = "owr",
           chunk: Optional[int] = None, **settings) -> torch.Tensor:
    """Refine one predicted displacement.

    ``settings`` overrides fields of :class:`RefineConfig`.

    >>> refined = refine(fixed, moving, predicted)               # OWR
    >>> refined = refine(fixed, moving, predicted, method="lpr")
    """
    return Refiner(fixed, replace(RefineConfig(), **settings), chunk=chunk)(moving, displacement, method)


def transfer_weights(measurement: Measurement) -> torch.Tensor:
    """Directional transfer weights ``Lambda / (lambda_i + Lambda)`` (Eq. 12).

    Shape ``(B, D, H, W, 3)``, ordered from the weakest to the strongest axis.
    """
    eigenvalues = torch.linalg.eigvalsh(measurement.tensor.permute(0, 3, 4, 5, 1, 2).double())
    lam = measurement.damping[..., None].double()
    return (lam / (eigenvalues.clamp_min(0) + lam)).to(measurement.tensor.dtype)


__all__ = ["RefineConfig", "Refiner", "Update", "refine", "reduce_system", "solve_lpr", "solve_owr",
           "solve_scalar", "solve_sequential", "transfer_weights"]
