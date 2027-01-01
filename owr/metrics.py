"""Evaluation metrics (Sec. 5.2 and Appendix F)."""
from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .ops import sample_at_points, voxel_grid, warp


# ------------------------------------------------------------------ landmarks
def landmark_errors(displacement: torch.Tensor, fixed_points: torch.Tensor, moving_points: torch.Tensor,
                    spacing: Sequence[float] = (1.0, 1.0, 1.0)) -> torch.Tensor:
    """Error vectors ``S (phi(f) - m)`` of shape ``(N, 3)``.

    Points are voxel coordinates in ``(x, y, z)`` order on the grid of the field
    and ``spacing`` uses the same order.
    """
    f = fixed_points.to(displacement)
    mapped = f + sample_at_points(displacement, f)
    return (mapped - moving_points.to(displacement)) * displacement.new_tensor(tuple(spacing))


def tre(displacement, fixed_points, moving_points, spacing=(1.0, 1.0, 1.0)) -> float:
    """Mean target registration error at the fixed landmarks."""
    return float(landmark_errors(displacement, fixed_points, moving_points, spacing).norm(dim=1).mean())


def tre_sgdir(displacement, fixed_points, moving_points) -> float:
    """LungCT score of the SGDIR evaluator, ``|f - m + u(m)|`` in voxels of the field."""
    m = moving_points.to(displacement)
    residual = fixed_points.to(displacement) - m + sample_at_points(displacement, m, padding_mode="zeros")
    return float(residual.norm(dim=1).mean())


# ------------------------------------------------------------------ deformation
def jacobian_determinant(displacement: torch.Tensor, scheme: str = "central") -> torch.Tensor:
    """Determinant of the map ``x + u(x)`` in voxel units.

    ``"central"`` uses central differences on the interior of the grid.
    ``"forward"`` uses forward differences, as in the SGDIR evaluator.
    """
    phi = voxel_grid(displacement.shape[2:], displacement.device, displacement.dtype)
    phi = phi + displacement.permute(0, 2, 3, 4, 1)
    if scheme == "central":
        dx = (phi[:, 1:-1, 1:-1, 2:] - phi[:, 1:-1, 1:-1, :-2]) / 2
        dy = (phi[:, 1:-1, 2:, 1:-1] - phi[:, 1:-1, :-2, 1:-1]) / 2
        dz = (phi[:, 2:, 1:-1, 1:-1] - phi[:, :-2, 1:-1, 1:-1]) / 2
    elif scheme == "forward":
        origin = phi[:, :-1, :-1, :-1]
        dx = phi[:, :-1, :-1, 1:] - origin
        dy = phi[:, :-1, 1:, :-1] - origin
        dz = phi[:, 1:, :-1, :-1] - origin
    else:
        raise ValueError("scheme must be 'central' or 'forward'")
    return (dx * torch.linalg.cross(dy, dz)).sum(-1)


def folding_percent(displacement: torch.Tensor, scheme: str = "central", inclusive: bool = False) -> float:
    """Percentage of grid points with a negative (or non-positive) determinant."""
    det = jacobian_determinant(displacement, scheme)
    return float((det <= 0 if inclusive else det < 0).double().mean() * 100)


def sdlogj(displacement: torch.Tensor) -> float:
    """Sample standard deviation of the log determinant, clipped to ``[1e-9, 1e9]``."""
    return float(jacobian_determinant(displacement).double().clamp(1e-9, 1e9).log().std())


# ------------------------------------------------------------------ intensity
def ssim(a: torch.Tensor, b: torch.Tensor, window: int = 11, sigma: float = 1.5) -> float:
    """Mean structural similarity in percent for images scaled to ``[0, 1]``."""
    t = torch.arange(window, device=a.device, dtype=a.dtype) - window // 2
    g = torch.exp(-t * t / (2 * sigma**2))
    g = g / g.sum()
    kernel = (g[:, None, None] * g[None, :, None] * g[None, None, :])[None, None]

    def mean(x):
        return F.conv3d(x, kernel, padding=window // 2)

    ma, mb = mean(a), mean(b)
    va, vb, cab = mean(a * a) - ma**2, mean(b * b) - mb**2, mean(a * b) - ma * mb
    c1, c2 = 0.01**2, 0.03**2
    value = ((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))
    return float(value.mean() * 100)


# ------------------------------------------------------------------ labels
def warp_labels(labels: torch.Tensor, displacement: torch.Tensor, rule: str = "nearest") -> torch.Tensor:
    """Warp an integer label volume ``(1, 1, D, H, W)``.

    ``"nearest"`` samples the nearest voxel and fills with background outside the
    image. ``"onehot"`` interpolates each label linearly and takes the maximum,
    which is the convention of the IXI benchmark.
    """
    if rule == "nearest":
        return warp(labels.float(), displacement, mode="nearest", padding_mode="zeros").round().long()
    if rule != "onehot":
        raise ValueError("rule must be 'nearest' or 'onehot'")
    best = winner = None
    for label in torch.unique(labels).tolist():
        score = warp((labels == label).float(), displacement, padding_mode="reflection")
        if best is None:
            best, winner = score, torch.full_like(labels, int(label), dtype=torch.long)
        else:
            better = score > best
            best = torch.where(better, score, best)
            winner = torch.where(better, torch.full_like(winner, int(label)), winner)
    return winner


def dice(fixed: np.ndarray, warped: np.ndarray, labels: Iterable[int], eps: float = 0.0) -> Dict[int, float]:
    """Dice per label in percent. A label lost after warping scores zero."""
    scores = {}
    for label in labels:
        a, b = fixed == label, warped == label
        total = a.sum() + b.sum() + eps
        scores[int(label)] = 100.0 * 2.0 * float(np.logical_and(a, b).sum()) / total if total > 0 else float("nan")
    return scores


def _surface(volume: np.ndarray, label: int, spacing: np.ndarray) -> np.ndarray:
    """Physical centres of the six-connected boundary voxels of one label."""
    from scipy.ndimage import binary_erosion

    mask = volume == label
    where = np.argwhere(mask)
    if len(where) == 0:
        return np.empty((0, 3))
    lo, hi = where.min(0), where.max(0) + 1
    crop = mask[tuple(slice(a, b) for a, b in zip(lo, hi))]
    return (np.argwhere(crop ^ binary_erosion(crop, border_value=0)) + lo) * spacing


def surface_distances(fixed: np.ndarray, warped: np.ndarray, labels: Iterable[int],
                      spacing_dhw: Sequence[float] = (1.0, 1.0, 1.0)) -> Dict[str, Optional[float]]:
    """Mean HD95 and ASSD over ``labels``, in the units of ``spacing_dhw``.

    HD95 is the larger of the two directed 95th percentiles and ASSD the mean of
    the two directed means. Both are ``None`` if a label has no surface, so that a
    lost structure cannot improve the average.
    """
    from scipy.spatial import cKDTree

    spacing = np.asarray(spacing_dhw, dtype=np.float64)
    hd95, assd = [], []
    for label in labels:
        a, b = _surface(fixed, label, spacing), _surface(warped, label, spacing)
        if len(a) == 0 or len(b) == 0:
            return {"hd95": None, "assd": None}
        ab, ba = cKDTree(b).query(a)[0], cKDTree(a).query(b)[0]
        hd95.append(max(np.percentile(ab, 95), np.percentile(ba, 95)))
        assd.append((ab.mean() + ba.mean()) / 2)
    return {"hd95": float(np.mean(hd95)), "assd": float(np.mean(assd))}


def relative_gain(baseline: float, refined: float, lower_is_better: bool) -> float:
    """Percentage of the remaining error removed; Dice is given in percent."""
    e0, e1 = (baseline, refined) if lower_is_better else (100 - baseline, 100 - refined)
    return 100.0 * (e0 - e1) / e0 if not math.isclose(e0, 0) else 0.0
