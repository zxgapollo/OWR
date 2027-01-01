"""Directional error model fitted on validation pairs (Sec. 6.2 and Appendix D).

The scale matrix of the residual error at a point, in voxel coordinates, is

    Sigma = tau^2 D S^-2 D + sigma^2 (A^-1 T A^-1 + D L D) + k r r^T,

where ``L = Phi H_gamma^-1 Phi^T`` is the covariance of the shared field, ``r``
the local update and ``S`` the voxel spacing. A factor ``c`` rescales the damping
inside ``A`` and ``D``. The scalars ``tau^2, sigma^2, c, k`` are fitted by
maximum likelihood on validation landmarks; the Student-t model also fits the
degrees of freedom. Evaluate the fitted model on separate test pairs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import torch

from ..ops import sample_at_points
from ..phase import Measurement
from ..refine import reduce_system, solve_lpr

LEVELS = (0.50, 0.6827, 0.90, 0.95)


@dataclass
class PointData:
    """Quantities at ``N`` points, in voxel units with ``(x, y, z)`` components."""

    error: np.ndarray    # (N, 3)
    tensor: np.ndarray   # (N, 3, 3)
    damping: np.ndarray  # (N,)
    shared: np.ndarray   # (N, 3, 3), L = Phi H_gamma^-1 Phi^T
    update: np.ndarray   # (N, 3), local phase step

    @staticmethod
    def concatenate(items: Sequence["PointData"]) -> "PointData":
        names = ("error", "tensor", "damping", "shared", "update")
        return PointData(**{n: np.concatenate([getattr(i, n) for i in items]) for n in names})

    def subset(self, index) -> "PointData":
        return PointData(self.error[index], self.tensor[index], self.damping[index], self.shared[index],
                         self.update[index])


@torch.no_grad()
def collect(measurement: Measurement, basis, errors: torch.Tensor, points: torch.Tensor,
            gamma: float = 1e-4) -> PointData:
    """Sample the model inputs of one pair at ``(N, 3)`` voxel coordinates."""
    _, t_l, m_l = reduce_system(measurement)
    h, _ = basis.assemble(t_l, m_l)
    h = 0.5 * (h + h.transpose(-1, -2))[0]
    n, k = h.shape[0], basis.size
    inverse = torch.linalg.inv(h + gamma * h.trace() / n * torch.eye(n, dtype=h.dtype, device=h.device))

    # Rows of psi at the points, obtained by synthesising each basis function.
    psi = []
    for start in range(0, k, 3):
        a = torch.zeros(1, 3, k, dtype=torch.float64, device=h.device)
        count = min(3, k - start)
        a[0, torch.arange(count), start + torch.arange(count)] = 1
        psi.append(sample_at_points(basis.synthesise(a.reshape(1, -1)).float(), points)[:, :count])
    psi = torch.cat(psi, dim=1).double()
    shared = torch.einsum("nk,ikjl,nl->nij", psi, inverse.view(3, k, 3, k), psi)

    shape = measurement.moment.shape[2:]
    return PointData(
        errors.double().cpu().numpy(),
        sample_at_points(measurement.tensor.reshape(1, 9, *shape), points).double().cpu().numpy().reshape(-1, 3, 3),
        sample_at_points(measurement.damping[:, None], points)[:, 0].double().cpu().numpy(),
        shared.cpu().numpy(),
        sample_at_points(solve_lpr(measurement).local, points).double().cpu().numpy(),
    )


class ErrorModel:
    """Gaussian or Student-t error model with the directional scale matrix."""

    def __init__(self, spacing: Sequence[float], heavy_tailed: bool = True):
        self.inverse_spacing2 = np.diag(1.0 / np.asarray(spacing, dtype=np.float64) ** 2)
        self.heavy_tailed = heavy_tailed
        self.theta: Optional[np.ndarray] = None

    @property
    def parameters(self) -> Dict[str, float]:
        """Fitted ``tau^2`` (mm^2), ``sigma^2``, damping factor, ``k`` and ``nu``."""
        names = ("tau2", "sigma2", "damping_factor", "k")
        values = {n: float(np.exp(v)) for n, v in zip(names, self.theta)}
        if self.heavy_tailed:
            values["nu"] = float(0.5 + np.exp(self.theta[4]))
        return values

    def scale(self, data: PointData, theta=None) -> np.ndarray:
        """Scale matrices ``(N, 3, 3)``; the covariance for the Gaussian model."""
        tau2, sigma2, factor, k = np.exp((self.theta if theta is None else theta)[:4])
        t = (data.tensor + data.tensor.transpose(0, 2, 1)) / 2
        shared = (data.shared + data.shared.transpose(0, 2, 1)) / 2
        lam = factor * data.damping
        a_inv = np.linalg.inv(t + lam[:, None, None] * np.eye(3))
        d = lam[:, None, None] * a_inv
        s = tau2 * (d @ self.inverse_spacing2 @ d.transpose(0, 2, 1))
        s = s + sigma2 * (a_inv @ t @ a_inv + d @ shared @ d.transpose(0, 2, 1))
        s = s + k * data.update[:, :, None] * data.update[:, None, :]
        s = (s + s.transpose(0, 2, 1)) / 2
        return s + 1e-12 * np.trace(s, axis1=1, axis2=2).mean() * np.eye(3)

    def _distance(self, data, theta):
        s = self.scale(data, theta)
        sign, logdet = np.linalg.slogdet(s)
        if not np.all(sign > 0):
            return None, None
        return np.einsum("ni,ni->n", data.error, np.linalg.solve(s, data.error[..., None])[..., 0]), logdet

    def nll(self, data: PointData, theta=None) -> float:
        """Mean negative log-likelihood in nats per point."""
        from scipy.special import gammaln

        theta = self.theta if theta is None else np.asarray(theta, dtype=np.float64)
        try:
            d2, logdet = self._distance(data, theta)
        except np.linalg.LinAlgError:
            return 1e9
        if d2 is None or not np.all(np.isfinite(d2)):
            return 1e9
        if not self.heavy_tailed:
            return float(0.5 * np.mean(logdet + d2) + 1.5 * np.log(2 * np.pi))
        nu = 0.5 + np.exp(theta[4])
        constant = gammaln(nu / 2) - gammaln((nu + 3) / 2) + 1.5 * np.log(nu * np.pi)
        return float(constant + np.mean(0.5 * logdet + 0.5 * (nu + 3) * np.log1p(d2 / nu)))

    def fit(self, data: PointData, max_points: int = 30_000, seed: int = 0) -> "ErrorModel":
        """Nelder-Mead fit on validation points, started from several scales."""
        from scipy.optimize import minimize

        if len(data.error) > max_points:
            data = data.subset(np.random.default_rng(seed).choice(len(data.error), max_points, replace=False))

        def search(model, starts):
            runs = [minimize(lambda x: model.nll(data, x), np.asarray(s, dtype=np.float64), method="Nelder-Mead",
                             options=dict(xatol=3e-3, fatol=1e-5, maxiter=1200)) for s in starts]
            return min(runs, key=lambda r: r.fun).x

        variance = np.log(np.mean(np.sum(data.error**2, axis=1)) / np.trace(self.inverse_spacing2) + 1e-12)
        a_inv = np.linalg.inv(data.tensor + data.damping[:, None, None] * np.eye(3))
        typical = np.median(np.trace(a_inv @ data.tensor @ a_inv, axis1=1, axis2=2))
        noise = variance + np.log(np.trace(self.inverse_spacing2) / (typical + 1e-30))
        gaussian = ErrorModel(1 / np.sqrt(np.diag(self.inverse_spacing2)), heavy_tailed=False)
        theta = search(gaussian, [[variance, noise - 2, np.log(c), k] for c in (1.0, 5.0) for k in (0.0, -3.0)])
        if self.heavy_tailed:
            # The Student-t scale is smaller than the Gaussian covariance. The
            # damping factor is not a scale and keeps its Gaussian estimate.
            starts = []
            for shift, nu in ((-0.7, 2.5), (-1.5, 1.0)):
                start = theta + shift
                start[2] = theta[2]
                starts.append([*start, np.log(nu)])
            theta = search(self, starts)
        self.theta = np.asarray(theta)
        return self

    def coverage(self, data: PointData, levels: Sequence[float] = LEVELS) -> np.ndarray:
        """Percentage of points inside the predicted ellipsoids at each nominal level."""
        from scipy.stats import chi2, f

        d2, _ = self._distance(data, self.theta)
        if self.heavy_tailed:
            nu = 0.5 + np.exp(self.theta[4])
            limits = [3 * f.ppf(q, 3, nu) for q in levels]
        else:
            limits = [chi2.ppf(q, 3) for q in levels]
        return np.array([100.0 * np.mean(d2 <= q) for q in limits])
