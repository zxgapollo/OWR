"""Reproduction of Reg-TTR (Chen et al., ISBI 2026) for the comparison in the paper.

Reference implementation: https://github.com/VCL-HNU/Reg-TTR, commit 0fbbdc1.
The reference stores the displacement in the weights of an unused convolution.
Here it is a plain tensor on our grid. The loss terms, optimiser, schedule and
update order follow the reference, including one detail: the loss compared with
the running minimum belongs to the field before the step, and the field kept as
best is the one after that step.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..ops import warp


@dataclass(frozen=True)
class RegTTRConfig:
    """Published settings. The paper uses ``lr=0.025`` on ACDC and ``0.1`` elsewhere."""

    steps: int = 10
    lr: float = 0.1
    patience: int = 3


def _box_ncc_loss(fixed, warped, window):
    """One minus the mean squared local correlation with zero-padded box sums."""
    kernel = torch.ones(1, 1, window, window, window, device=fixed.device, dtype=fixed.dtype)
    pad, n = window // 2, float(window**3)
    f, w = F.conv3d(fixed, kernel, padding=pad), F.conv3d(warped, kernel, padding=pad)
    ff, ww = F.conv3d(fixed * fixed, kernel, padding=pad), F.conv3d(warped * warped, kernel, padding=pad)
    fw = F.conv3d(fixed * warped, kernel, padding=pad)
    mf, mw = f / n, w / n
    cross = fw - mw * f - mf * w + mf * mw * n
    var_f = ff - 2 * mf * f + mf * mf * n
    var_w = ww - 2 * mw * w + mw * mw * n
    return 1.0 - (cross * cross / (var_f * var_w + 1e-5)).mean()


def multiscale_ncc_loss(fixed, warped):
    return 0.5 * _box_ncc_loss(fixed, warped, 5) + 0.3 * _box_ncc_loss(fixed, warped, 9) \
        + 0.2 * _box_ncc_loss(fixed, warped, 13)


def smoothness_loss(displacement):
    """Mean absolute forward difference of the displacement in voxels."""
    return sum(displacement.diff(dim=axis).abs().mean() for axis in (2, 3, 4)) / 3.0


def ssim_loss(fixed, warped, window=11, sigma=1.5):
    g = torch.tensor([math.exp(-((i - window // 2) ** 2) / (2 * sigma**2)) for i in range(window)],
                     device=fixed.device, dtype=fixed.dtype)
    g = g / g.sum()
    kernel = (g[:, None, None] * g[None, :, None] * g[None, None, :])[None, None]
    pad = window // 2
    m1, m2 = F.conv3d(fixed, kernel, padding=pad), F.conv3d(warped, kernel, padding=pad)
    s1 = F.conv3d(fixed * fixed, kernel, padding=pad) - m1 * m1
    s2 = F.conv3d(warped * warped, kernel, padding=pad) - m2 * m2
    s12 = F.conv3d(fixed * warped, kernel, padding=pad) - m1 * m2
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2 * m1 * m2 + c1) * (2 * s12 + c2)) / ((m1 * m1 + m2 * m2 + c1) * (s1 + s2 + c2))
    return 1.0 - ssim.mean()


def objective(fixed, warped, displacement):
    return multiscale_ncc_loss(fixed, warped) + smoothness_loss(displacement) + 2.0 * ssim_loss(fixed, warped)


def reg_ttr(fixed: torch.Tensor, moving: torch.Tensor, displacement: torch.Tensor,
            config: RegTTRConfig = RegTTRConfig()) -> torch.Tensor:
    """Optimise the displacement directly and return the best iterate."""
    u = displacement.detach().clone().requires_grad_(True)
    optimiser = torch.optim.Adam([u], lr=config.lr, betas=(0.9, 0.999))
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, mode="min", factor=0.5, patience=2)
    best, best_field, stale = float("inf"), displacement.detach().clone(), 0
    for step in range(config.steps):
        with torch.enable_grad():
            loss = objective(fixed, warp(moving, u, padding_mode="reflection"), u)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([u], max_norm=1.0)
            optimiser.step()
        value = float(loss.detach())
        if value < best:
            best, best_field, stale = value, u.detach().clone(), 0
        else:
            stale += 1
            if stale >= config.patience:
                break
        if step % 2 == 0:
            schedule.step(value)
    return best_field
