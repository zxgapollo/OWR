"""Preprocessing of the CT benchmarks and export of pairs for ``scripts/run_benchmark.py``.

Arrays keep the NIfTI axis order, so tensor axis ``D`` is the first array axis.
Landmark files list voxel indices along the array axes. Package coordinates are
``(x, y, z)`` along ``(W, H, D)``, which is the reverse order.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def scale_to_unit(volume: np.ndarray) -> np.ndarray:
    """Min-max scaling to ``[0, 1]``."""
    v = np.asarray(volume, dtype=np.float32)
    return (v - v.min()) / (v.max() - v.min() + 1e-8)


def pad_to_multiple(volume: np.ndarray, multiple: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """Centred zero padding. Returns the volume and the leading pad of each axis."""
    target = [int(np.ceil(n / multiple) * multiple) for n in volume.shape]
    front = [(t - n) // 2 for t, n in zip(target, volume.shape)]
    pads = [(f, t - n - f) for f, t, n in zip(front, target, volume.shape)]
    return np.pad(volume, pads), np.array(front)


def prepare_thoracic_ct(volume: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clip to ``[-800, 700]`` HU, halve the resolution, scale and pad.

    Returns the volume, the leading pad and the ``(3, 2)`` range of its content.
    """
    v = torch.from_numpy(np.clip(volume, -800, 700).astype(np.float32))[None, None]
    half = F.interpolate(v, scale_factor=0.5, mode="trilinear", align_corners=False)[0, 0].numpy()
    out, front = pad_to_multiple(scale_to_unit(half))
    return out, front, np.stack([front, front + np.array(half.shape)], axis=1)


def thoracic_landmarks(points: np.ndarray, front: np.ndarray) -> np.ndarray:
    """Native voxel centres along the array axes to ``(x, y, z)`` on the padded half-resolution grid."""
    return ((np.asarray(points, dtype=np.float64) - 0.5) / 2 + front)[:, ::-1].copy()


def centre_crop_or_pad(volume: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """Centred crop or zero padding to ``shape``."""
    out = np.zeros(tuple(shape), volume.dtype)
    source, target = [], []
    for n, m in zip(volume.shape, shape):
        if n >= m:
            source.append(slice((n - m) // 2, (n - m) // 2 + m))
            target.append(slice(0, m))
        else:
            source.append(slice(0, n))
            target.append(slice((m - n) // 2, (m - n) // 2 + n))
    out[tuple(target)] = volume[tuple(source)]
    return out


def save_pair(path, fixed: np.ndarray, moving: np.ndarray, displacement, subjects: Sequence[str],
              fixed_labels: Optional[np.ndarray] = None, moving_labels: Optional[np.ndarray] = None,
              fixed_landmarks: Optional[np.ndarray] = None, moving_landmarks: Optional[np.ndarray] = None,
              content: Optional[np.ndarray] = None) -> None:
    """Write one pair in the format of ``docs/DATA.md``.

    ``displacement`` has shape ``(3, D, H, W)`` in voxels with channels ``(x, y, z)``.
    """
    if isinstance(displacement, torch.Tensor):
        displacement = displacement.detach().cpu().numpy()
    displacement = np.asarray(displacement, dtype=np.float32)
    if displacement.ndim == 5:
        displacement = displacement[0]
    if displacement.shape != (3, *fixed.shape) or fixed.shape != moving.shape:
        raise ValueError("Images and displacement must share one grid")
    arrays = dict(fixed=fixed.astype(np.float32), moving=moving.astype(np.float32), displacement=displacement,
                  subjects=np.array(list(subjects), dtype=str))
    optional = dict(fixed_labels=fixed_labels, moving_labels=moving_labels, fixed_landmarks=fixed_landmarks,
                    moving_landmarks=moving_landmarks, content=content)
    arrays.update({k: np.asarray(v) for k, v in optional.items() if v is not None})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
