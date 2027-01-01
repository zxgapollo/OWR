#!/usr/bin/env python3
"""Refine the displacement predicted by any registration network for one NIfTI pair.

Example
-------
python scripts/refine.py --fixed fixed.nii.gz --moving moving.nii.gz \
    --displacement predicted.nii.gz --output refined.nii.gz --warped warped.nii.gz

The displacement uses the Learn2Reg layout (X, Y, Z, 3) in voxels. Without
--displacement the refinement starts from the identity.
"""
import argparse
import time

import torch

from owr import Refiner, warp
from owr.fields import load_displacement, load_volume, min_max, save_displacement, save_volume
from owr.metrics import folding_percent, sdlogj, ssim


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixed", required=True)
    parser.add_argument("--moving", required=True)
    parser.add_argument("--displacement", help="predicted field; identity if omitted")
    parser.add_argument("--output", required=True, help="refined field")
    parser.add_argument("--warped", help="optional warped moving image")
    parser.add_argument("--method", default="owr", choices=["owr", "lpr"])
    parser.add_argument("--clip", type=float, nargs=2, metavar=("LOW", "HIGH"),
                        help="intensity window before scaling to [0, 1], for example -1000 1000 for abdominal CT")
    parser.add_argument("--chunk", type=int, help="filters per pass; 3 lowers peak memory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    fixed, nii = load_volume(args.fixed, args.device)
    moving, _ = load_volume(args.moving, args.device)
    if fixed.shape != moving.shape:
        raise SystemExit("Resample both images to one grid first")
    fixed, moving = min_max(fixed, args.clip), min_max(moving, args.clip)
    if args.displacement:
        initial = load_displacement(args.displacement, args.device)
    else:
        initial = torch.zeros(1, 3, *fixed.shape[2:], device=args.device)

    start = time.perf_counter()
    refined = Refiner(fixed, chunk=args.chunk)(moving, initial, args.method)
    if refined.is_cuda:
        torch.cuda.synchronize()
    print(f"{args.method.upper()} finished in {time.perf_counter() - start:.2f} s on {args.device}")
    for name, field in (("initial", initial), ("refined", refined)):
        similarity = ssim(fixed, warp(moving, field))
        print(f"{name:8s} SSIM {similarity:6.2f} %  folding {folding_percent(field):.4f} %  SDlogJ {sdlogj(field):.3f}")

    save_displacement(args.output, refined, nii.affine)
    if args.warped:
        save_volume(args.warped, warp(moving, refined), nii.affine)


if __name__ == "__main__":
    main()
