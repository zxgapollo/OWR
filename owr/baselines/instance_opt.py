"""Instance optimisation of a smoothed displacement residual with Adam."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..ops import gaussian_smooth, warp


@dataclass(frozen=True)
class IOConfig:
    """Settings of IO. ``steps=50`` with NCC gives IO-50."""

    steps: int = 50
    lr: float = 0.3
    diffusion: float = 10.0
    similarity: str = "ncc"   # "ncc" or "ngf"
    window: int = 9           # NCC window, voxels
    smooth: float = 1.0       # smoothing of the optimised residual, voxels


def ncc_loss(warped: torch.Tensor, fixed: torch.Tensor, window: int = 9) -> torch.Tensor:
    """Negative mean local normalised cross-correlation."""

    def mean(x):
        return F.avg_pool3d(x, window, 1, window // 2, count_include_pad=False)

    mf, mw = mean(fixed), mean(warped)
    vf = (mean(fixed * fixed) - mf * mf).clamp_min(0)
    vw = (mean(warped * warped) - mw * mw).clamp_min(0)
    cov = mean(fixed * warped) - mf * mw
    return -(cov / torch.sqrt(vf * vw + 1e-5)).mean()


def ngf_loss(warped: torch.Tensor, fixed: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalised gradient field distance with central differences."""

    def unit_gradient(x):
        p = F.pad(x, (1,) * 6)
        g = torch.cat([p[:, :, 1:-1, 1:-1, 2:] - p[:, :, 1:-1, 1:-1, :-2],
                       p[:, :, 1:-1, 2:, 1:-1] - p[:, :, 1:-1, :-2, 1:-1],
                       p[:, :, 2:, 1:-1, 1:-1] - p[:, :, :-2, 1:-1, 1:-1]], dim=1) / 2
        return g / torch.sqrt(g.square().sum(1, keepdim=True) + eps**2)

    return (1 - (unit_gradient(fixed) * unit_gradient(warped)).sum(1).square()).mean()


def diffusion(field: torch.Tensor) -> torch.Tensor:
    """Mean squared forward difference over the three axes."""
    return sum(field.diff(dim=axis).square().mean() for axis in (2, 3, 4)) / 3


SIMILARITIES = {"ncc": ncc_loss, "ngf": ngf_loss}


def instance_optimisation(fixed: torch.Tensor, moving: torch.Tensor, displacement: torch.Tensor,
                          config: IOConfig = IOConfig()) -> torch.Tensor:
    """Add an optimised residual ``G_s * w`` to the supplied displacement."""
    fixed, moving, initial = fixed.detach(), moving.detach(), displacement.detach()
    raw = torch.zeros_like(initial, requires_grad=True)
    optimiser = torch.optim.Adam([raw], lr=config.lr)
    similarity = SIMILARITIES[config.similarity]
    extra = (config.window,) if config.similarity == "ncc" else ()
    for _ in range(config.steps):
        with torch.enable_grad():
            residual = gaussian_smooth(raw, config.smooth)
            warped = warp(moving, initial + residual, padding_mode="reflection")
            loss = similarity(warped, fixed, *extra) + config.diffusion * diffusion(residual)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
    with torch.no_grad():
        return initial + gaussian_smooth(raw, config.smooth)
