"""Phase measurements and the directional observability tensor (Sec. 3.1 and 4.5).

Each one-sided log-Gabor response contributes one linear constraint on the
residual displacement ``r``,

    delta_theta = arg(q_fixed * conj(q_moving)) = omega^T r + error,

weighted by the product of the two response amplitudes. Pooling over filters
and a Gaussian window gives the local quadratic ``r^T T r - 2 m^T r``. The
eigenvalues of ``T`` measure how strongly the images constrain each direction.
"""
from __future__ import annotations

import math
from typing import NamedTuple, Sequence

import torch

from .ops import gaussian_smooth, trace3

_PHI = (1 + 5**0.5) / 2
# Six directions through the vertices of an icosahedron, one per antipodal pair.
ORIENTATIONS = ((0, 1, _PHI), (0, -1, _PHI), (1, _PHI, 0), (-1, _PHI, 0), (_PHI, 0, 1), (-_PHI, 0, 1))


class LogGaborBank:
    """Fixed bank of one-sided log-Gabor filters for one volume shape.

    Parameters
    ----------
    shape
        Spatial size ``(D, H, W)``.
    wavelengths
        Centre wavelengths in voxels, from coarse to fine.
    bandwidth
        Ratio of the radial standard deviation to the centre frequency.
    """

    def __init__(self, shape: Sequence[int], wavelengths: Sequence[float] = (16.0, 8.0, 4.0),
                 bandwidth: float = 0.55, device=None):
        self.shape = tuple(int(n) for n in shape)
        self.wavelengths = tuple(float(w) for w in wavelengths)
        d, h, w = self.shape
        fz, fy, fx = torch.meshgrid(
            torch.fft.fftfreq(d, device=device),
            torch.fft.fftfreq(h, device=device),
            torch.fft.fftfreq(w, device=device),
            indexing="ij",
        )
        self.freq = torch.stack([fx, fy, fz], dim=-1)  # cycles per voxel, (x, y, z)
        radius = self.freq.norm(dim=-1).clamp_min(1e-9)

        # Linear taper from one to zero between 0.4 and 0.5 cycles per voxel.
        taper = torch.ones_like(radius)
        for axis in range(3):
            taper = taper * ((0.5 - self.freq[..., axis].abs()) / 0.1).clamp(0, 1)

        directions = torch.tensor(ORIENTATIONS, dtype=torch.float32, device=device)
        directions = directions / directions.norm(dim=1, keepdim=True)
        filters, band = [], []
        for index, wavelength in enumerate(self.wavelengths):
            radial = torch.exp(-torch.log(radius * wavelength) ** 2 / (2 * math.log(bandwidth) ** 2))
            radial = radial * taper
            radial[0, 0, 0] = 0.0
            for direction in directions:
                cosine = (self.freq @ direction) / radius
                # The squared positive part keeps one half-space only, so the
                # spatial response is complex and its phase is defined.
                filters.append(radial * torch.where(cosine > 0, cosine * cosine, torch.zeros_like(cosine)))
                band.append(index)
        self.filters = torch.stack(filters)  # (F, D, H, W)
        self.band = torch.tensor(band, device=device)

    def __len__(self) -> int:
        return len(self.filters)

    def respond(self, image: torch.Tensor, index=slice(None)):
        """Complex responses ``(B, F, D, H, W)`` and gradients ``(B, F, 3, D, H, W)``."""
        axes = (-3, -2, -1)
        spectrum = torch.fft.fftn(image[:, 0].float(), dim=axes)[:, None] * self.filters[index][None]
        response = torch.fft.ifftn(spectrum, dim=axes)
        gradient = torch.stack(
            [torch.fft.ifftn(spectrum * (2j * math.pi * self.freq[..., k]), dim=axes) for k in range(3)],
            dim=2,
        )
        return response, gradient


class Measurement(NamedTuple):
    """Pooled quadratic at the current deformation."""

    tensor: torch.Tensor   # T, (B, 3, 3, D, H, W)
    moment: torch.Tensor   # m, (B, 3, D, H, W)
    damping: torch.Tensor  # Lambda, (B, D, H, W)


def _phase_difference(z: torch.Tensor) -> torch.Tensor:
    """Argument of ``z``, set to zero where the response is numerically empty."""
    valid = (z.real * z.real + z.imag * z.imag) > 1e-20
    return torch.atan2(torch.where(valid, z.imag, torch.zeros_like(z.imag)),
                       torch.where(valid, z.real, torch.ones_like(z.real)))


def phase_normal_equations(q_f, dq_f, q_m, dq_m):
    """Sum of the amplitude-weighted phase constraints over filters (Eqs. 2, 3 and 18)."""
    cross = q_f * q_m.conj()
    weight = torch.sqrt(cross.real**2 + cross.imag**2 + 1e-12)
    delta = _phase_difference(cross)
    numerator = (q_f.conj()[:, :, None] * dq_f).imag + (q_m.conj()[:, :, None] * dq_m).imag
    energy = q_f.real**2 + q_f.imag**2 + q_m.real**2 + q_m.imag**2
    omega = numerator / (energy[:, :, None] + 1e-8)  # local frequency, rad per voxel
    weighted = weight[:, :, None] * omega
    tensor = torch.einsum("bnidhw,bnjdhw->bijdhw", weighted, omega)
    moment = torch.einsum("bnidhw,bndhw->bidhw", weighted, delta)
    return tensor, moment


def damping(tensor: torch.Tensor, beta: float = 0.3, beta0: float = 0.010001) -> torch.Tensor:
    """Local damping with a volume-wide term for low-contrast regions (Eq. 5)."""
    mean_eigenvalue = trace3(tensor) / 3
    floor = (trace3(tensor).flatten(1).mean(1) / 3).clamp_min(1e-12).view(-1, 1, 1, 1)
    return beta * mean_eigenvalue + beta0 * floor


def pool(tensor: torch.Tensor, moment: torch.Tensor, rho: float = 2.5):
    """Gaussian pooling of the normal equations."""
    b, shape = tensor.shape[0], tensor.shape[3:]
    smoothed = gaussian_smooth(tensor.reshape(b, 9, *shape), rho).reshape(b, 3, 3, *shape)
    return smoothed, gaussian_smooth(moment, rho)


def fixed_image_tensor(bank: LogGaborBank, image: torch.Tensor, rho: float = 2.5) -> torch.Tensor:
    """Registration-independent tensor of the fixed image in voxel units (Eq. 4).

    ``G_rho * sum Re(d d^H)`` with ``d`` the gradient of each response. It fixes
    the axes used to compare residual errors across methods. To express it in
    physical units use :func:`owr.analysis.directional.to_physical`.
    """
    total = 0.0
    for index in range(len(bank)):
        _, d = bank.respond(image, slice(index, index + 1))
        d = d[:, 0]
        total = total + torch.einsum("bidhw,bjdhw->bijdhw", d, d.conj()).real
    b, shape = image.shape[0], image.shape[2:]
    return gaussian_smooth(total.reshape(b, 9, *shape), rho).reshape(b, 3, 3, *shape)
