"""Grid, sampling and small linear-algebra helpers.

Conventions used throughout the package
---------------------------------------
* Images have shape ``(B, 1, D, H, W)``.
* Displacements have shape ``(B, 3, D, H, W)``. The channels are ordered
  ``(x, y, z)``, which correspond to the tensor axes ``(W, H, D)``.
* Displacements are in voxels and define a pull map on the fixed grid,
  ``phi(x) = x + u(x)``. The warped moving image is ``moving(phi(x))``.
* Voxel coordinates are zero based and ``grid_sample`` uses
  ``align_corners=True``, so integer coordinates are voxel centres.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F


def voxel_grid(shape: Sequence[int], device=None, dtype=torch.float32) -> torch.Tensor:
    """Voxel coordinates ``(1, D, H, W, 3)`` in ``(x, y, z)`` order."""
    d, h, w = shape
    z, y, x = torch.meshgrid(
        torch.arange(d, device=device, dtype=dtype),
        torch.arange(h, device=device, dtype=dtype),
        torch.arange(w, device=device, dtype=dtype),
        indexing="ij",
    )
    return torch.stack([x, y, z], dim=-1)[None]


def normalise_coords(points: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """Map voxel coordinates ``(..., 3)`` to the ``[-1, 1]`` range of ``grid_sample``."""
    d, h, w = shape
    extent = points.new_tensor([w - 1, h - 1, d - 1]).clamp_min(1)
    return 2.0 * points / extent - 1.0


def sample(volume: torch.Tensor, points: torch.Tensor, mode: str = "bilinear",
           padding_mode: str = "border") -> torch.Tensor:
    """Sample ``volume`` at voxel coordinates ``(B, D, H, W, 3)``."""
    grid = normalise_coords(points, volume.shape[2:])
    return F.grid_sample(volume, grid, mode=mode, padding_mode=padding_mode, align_corners=True)


def sample_at_points(volume: torch.Tensor, points: torch.Tensor,
                     padding_mode: str = "border") -> torch.Tensor:
    """Sample ``(1, C, D, H, W)`` at ``(N, 3)`` voxel coordinates; returns ``(N, C)``."""
    values = sample(volume, points[None, :, None, None, :], padding_mode=padding_mode)
    return values[0, :, :, 0, 0].T


def warp(volume: torch.Tensor, displacement: torch.Tensor, mode: str = "bilinear",
         padding_mode: str = "border") -> torch.Tensor:
    """Pull ``volume`` through ``x + displacement(x)``."""
    grid = voxel_grid(volume.shape[2:], volume.device, displacement.dtype)
    points = grid + displacement.permute(0, 2, 3, 4, 1)
    return sample(volume, points, mode=mode, padding_mode=padding_mode)


def compose(displacement: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
    """Displacement of ``phi o (Id + update)`` for ``phi = Id + displacement``."""
    return update + warp(displacement, update)


def exponential(velocity: torch.Tensor, squarings: int = 4) -> torch.Tensor:
    """Displacement of the exponential of a stationary velocity (scaling and squaring)."""
    u = velocity / 2**squarings
    for _ in range(squarings):
        u = compose(u, u)
    return u


def gaussian_smooth(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian smoothing of ``(B, C, D, H, W)`` with replicated borders.

    The kernel radius is ``ceil(3 * sigma)``.
    """
    if sigma <= 0:
        return x
    radius = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-t * t / (2 * sigma * sigma))
    kernel = kernel / kernel.sum()
    channels = x.shape[1]
    for axis in range(3):
        shape = [1, 1, 1]
        shape[axis] = 2 * radius + 1
        weight = kernel.view(1, 1, *shape).expand(channels, 1, *shape)
        # F.pad lists the last axis first.
        pad = [0] * 6
        pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = radius
        x = F.conv3d(F.pad(x, pad, mode="replicate"), weight, groups=channels)
    return x


def solve3(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve ``a x = b`` at every voxel with the closed-form 3x3 inverse.

    ``a`` has shape ``(B, 3, 3, ...)`` and ``b`` has shape ``(B, 3, ...)``.
    """
    a00, a01, a02 = a[:, 0, 0], a[:, 0, 1], a[:, 0, 2]
    a10, a11, a12 = a[:, 1, 0], a[:, 1, 1], a[:, 1, 2]
    a20, a21, a22 = a[:, 2, 0], a[:, 2, 1], a[:, 2, 2]
    c00, c01, c02 = a11 * a22 - a12 * a21, a12 * a20 - a10 * a22, a10 * a21 - a11 * a20
    c10, c11, c12 = a02 * a21 - a01 * a22, a00 * a22 - a02 * a20, a01 * a20 - a00 * a21
    c20, c21, c22 = a01 * a12 - a02 * a11, a02 * a10 - a00 * a12, a00 * a11 - a01 * a10
    det = a00 * c00 + a01 * c01 + a02 * c02
    b0, b1, b2 = b[:, 0], b[:, 1], b[:, 2]
    x = (c00 * b0 + c10 * b1 + c20 * b2) / det
    y = (c01 * b0 + c11 * b1 + c21 * b2) / det
    z = (c02 * b0 + c12 * b1 + c22 * b2) / det
    return torch.stack([x, y, z], dim=1)


def matvec3(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Voxelwise product of ``(B, 3, 3, D, H, W)`` and ``(B, 3, D, H, W)``."""
    return torch.einsum("bijdhw,bjdhw->bidhw", a, x)


def trace3(a: torch.Tensor) -> torch.Tensor:
    """Voxelwise trace of ``(B, 3, 3, ...)``."""
    return a[:, 0, 0] + a[:, 1, 1] + a[:, 2, 2]


def soft_limit(x: torch.Tensor, limit: float) -> torch.Tensor:
    """Smooth componentwise limiter ``c * tanh(x / c)``."""
    return limit * torch.tanh(x / limit)
