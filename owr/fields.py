"""Conversion between displacement conventions and NIfTI input/output.

The package uses displacements ``(B, 3, D, H, W)`` in voxels with channels
``(x, y, z)`` along ``(W, H, D)``. Registration networks use several other
conventions; the helpers below cover the baselines in the paper.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .ops import voxel_grid


def from_array_order(displacement: torch.Tensor) -> torch.Tensor:
    """Voxel displacement with channels along ``(D, H, W)``.

    VoxelMorph, TransMorph and SACB-Net return this order. The conversion is its
    own inverse.
    """
    return displacement.flip(1)


def from_normalised_map(grid: torch.Tensor) -> torch.Tensor:
    """Absolute ``grid_sample`` map ``(B, D, H, W, 3)`` in ``[-1, 1]`` with aligned corners."""
    d, h, w = grid.shape[1:4]
    extent = grid.new_tensor([w - 1, h - 1, d - 1])
    points = (grid + 1) * extent / 2
    return (points - voxel_grid((d, h, w), grid.device, grid.dtype)).permute(0, 4, 1, 2, 3).contiguous()


def from_unit_displacement(displacement: torch.Tensor) -> torch.Tensor:
    """Displacement in unit coordinates with channels along ``(D, H, W)``.

    GradICON and uniGradICON use coordinates in ``[0, 1]`` along every axis.
    """
    extent = displacement.new_tensor([n - 1 for n in displacement.shape[2:]]).view(1, 3, 1, 1, 1)
    return (displacement * extent).flip(1)


def resample(displacement: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """Resample a field to another grid with aligned corners and rescale its voxel units."""
    old = displacement.shape[2:]
    scale = displacement.new_tensor([(n - 1) / (o - 1) for n, o in zip(shape, old)]).flip(0)
    field = torch.nn.functional.interpolate(displacement, size=tuple(shape), mode="trilinear", align_corners=True)
    return field * scale.view(1, 3, 1, 1, 1)


def load_volume(path, device="cpu"):
    """Load a 3D NIfTI image as ``(1, 1, D, H, W)``; returns the tensor and the NIfTI object."""
    import nibabel as nib

    nii = nib.load(str(path))
    data = np.asarray(nii.dataobj, dtype=np.float32)
    data = data.reshape(data.shape[:3]) if data.ndim > 3 and data.size == np.prod(data.shape[:3]) else data
    if data.ndim != 3:
        raise ValueError(f"{path} is not a 3D volume")
    return torch.from_numpy(np.ascontiguousarray(data))[None, None].to(device), nii


def load_displacement(path, device="cpu") -> torch.Tensor:
    """Load a voxel displacement in the Learn2Reg layout ``(X, Y, Z, 3)``.

    Component ``i`` is the displacement along array axis ``i`` in voxels. A
    singleton fourth axis, as in ``(X, Y, Z, 1, 3)``, is accepted.
    """
    import nibabel as nib

    data = np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)
    if data.ndim == 5 and data.shape[3] == 1:
        data = data[:, :, :, 0]
    if data.ndim != 4 or data.shape[-1] != 3:
        raise ValueError(f"{path} must have shape (X, Y, Z, 3), got {data.shape}")
    field = torch.from_numpy(np.ascontiguousarray(data.transpose(3, 0, 1, 2)))[None].to(device)
    return from_array_order(field)


def save_displacement(path, displacement: torch.Tensor, affine) -> None:
    """Write a field in the layout read by :func:`load_displacement`."""
    import nibabel as nib

    data = from_array_order(displacement)[0].detach().cpu().numpy().transpose(1, 2, 3, 0)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data.astype(np.float32), affine), str(path))


def save_volume(path, volume: torch.Tensor, affine) -> None:
    """Write ``(1, 1, D, H, W)`` as NIfTI."""
    import nibabel as nib

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(volume[0, 0].detach().cpu().numpy(), affine), str(path))


def min_max(image: torch.Tensor, clip=None) -> torch.Tensor:
    """Optional intensity clipping followed by scaling to ``[0, 1]``."""
    if clip is not None:
        image = image.clamp(*clip)
    lo, hi = image.amin(), image.amax()
    return (image - lo) / (hi - lo).clamp_min(1e-8)
