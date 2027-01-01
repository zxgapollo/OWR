#!/usr/bin/env python3
"""Gain from coupling under known motion (Sec. 5.4.4 and Figure 8a,b).

The input folder holds fixed images as ``.npz`` files with the key ``fixed``,
scaled to [0, 1]. For each image the script combines one field from the Fourier
subspace with one finer random field and varies the amplitude, the ratio of the
two parts and the image appearance. It writes one JSON row per condition.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from owr import Refiner, exponential, warp
from owr.analysis.gain import correction_by_axis, gain_decomposition
from owr.ops import gaussian_smooth

AMPLITUDES = (0.75, 1.5, 3.0)
RATIOS = (0.0, 0.25, 0.5, 1.0)
APPEARANCES = ("none", "noise", "blur", "gamma")
BORDER = 8


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device, rows = torch.device(args.device), []

    for index, path in enumerate(sorted(Path(args.images).glob("*.npz"))):
        fixed = torch.from_numpy(np.load(path)["fixed"].astype(np.float32))[None, None].to(device)
        shape = fixed.shape[2:]
        refiner = Refiner(fixed)
        inner = torch.zeros(shape, dtype=torch.bool, device=device)
        inner[(slice(BORDER, -BORDER),) * 3] = True

        def mse(field, inside=inner):
            return float(field.square().sum(1)[0][inside].mean())

        generator = torch.Generator(device).manual_seed(args.seed + index)
        coefficients = torch.randn(3, refiner.basis.size, generator=generator, device=device).double()
        smooth = refiner.basis.synthesise(coefficients.reshape(1, -1)).float()
        fine = gaussian_smooth(torch.randn(1, 3, *shape, generator=generator, device=device), 4.0)
        smooth, fine = smooth / mse(smooth) ** 0.5, fine / mse(fine) ** 0.5

        for amplitude in AMPLITUDES:
            for ratio in RATIOS:
                velocity = amplitude * (smooth + ratio * fine)
                truth = exponential(velocity, 7)
                clean = warp(fixed, exponential(-velocity, 7))
                for appearance in APPEARANCES:
                    moving = clean
                    if appearance == "noise":
                        moving = clean + 0.03 * torch.randn(clean.shape, generator=generator, device=device)
                    elif appearance == "blur":
                        moving = gaussian_smooth(clean, 1.0)
                    elif appearance == "gamma":
                        moving = clean.clamp_min(0) ** 1.5
                    identity = torch.zeros_like(truth)
                    measurement = refiner.measure(moving, identity, 3)
                    row = dict(image=path.stem, amplitude=amplitude, ratio=ratio, appearance=appearance)
                    row.update(gain_decomposition(measurement, refiner.basis, truth, mask=inner))
                    row["axis_share"] = correction_by_axis(measurement, refiner.basis, mask=inner).tolist()
                    row["gain_three_layers"] = (mse(refiner(moving, identity, "lpr") - truth)
                                                - mse(refiner(moving, identity, "owr") - truth))
                    one = [mse(refiner.apply(identity, refiner.solve(measurement, m), 3) - truth)
                           for m in ("lpr", "owr")]
                    row["gain_one_layer"] = one[0] - one[1]
                    rows.append(row)
        print(f"{path.stem}: {len(rows)} conditions so far", flush=True)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    from scipy.stats import spearmanr

    print("ratio  kappa      W     G0      G  one layer  three layers")
    columns = ("kappa", "W", "G0", "G", "gain_one_layer", "gain_three_layers")
    for ratio in RATIOS:
        part = [r for r in rows if r["ratio"] == ratio]
        means = [np.mean([r[k] for r in part]) for k in columns]
        print(f"{ratio:5.2f}  " + "  ".join(f"{v:+.2f}" for v in means))
    target = [r["gain_three_layers"] for r in rows]
    for key in ("W", "G0", "G"):
        print(f"Spearman with the three-layer gain, {key}: {spearmanr([r[key] for r in rows], target)[0]:+.2f}")
    print("Correction energy by axis, weak to strong (%):",
          np.round(100 * np.mean([r["axis_share"] for r in rows], axis=0), 1).tolist())


if __name__ == "__main__":
    main()
