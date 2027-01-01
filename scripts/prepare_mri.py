#!/usr/bin/env python3
"""Preprocess ACDC and LPBA40 as described in the paper.

python scripts/prepare_mri.py acdc   --source ACDC/database --output data/acdc
python scripts/prepare_mri.py lpba40 --source LPBA40/delineation_space --output data/lpba40

ACDC frames are resampled to 1.5 x 1.5 x 3.15 mm on a 128 x 128 x 32 grid.
LPBA40 volumes stay at 1 mm; the 54 regions are renumbered 1 to 54, and the
evaluation grid is the crop [10:170, 12:204, 10:170]. Both are scaled to [0, 1].
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

from owr.data import centre_crop_or_pad, scale_to_unit

ACDC_SPACING, ACDC_SHAPE = (1.5, 1.5, 3.15), (128, 128, 32)
# Original LPBA40 identifiers of regions 1 to 54. Cerebellum and brainstem are background.
LPBA40_REGIONS = [*range(21, 35), *range(41, 51), *range(61, 69), *range(81, 93), 101, 102, 121, 122,
                  *range(161, 167)]


def prepare_acdc(source: Path, output: Path):
    split = {"train": [], "val": [], "test": []}
    for folder in sorted(source.glob("*/patient*")):
        number = int(folder.name[-3:])
        lines = (folder / "Info.cfg").read_text().splitlines()
        info = dict(line.split(":", 1) for line in lines if ":" in line)
        arrays = {}
        for phase in ("ED", "ES"):
            stem = f"{folder.name}_frame{int(info[phase]):02d}"
            image, label = nib.load(folder / f"{stem}.nii.gz"), nib.load(folder / f"{stem}_gt.nii.gz")
            factor = [a / b for a, b in zip(image.header.get_zooms()[:3], ACDC_SPACING)]
            volume = zoom(image.get_fdata().astype(np.float32), factor, order=1)
            labels = zoom(np.asarray(label.dataobj).astype(np.uint8), factor, order=0)
            arrays[phase.lower()] = scale_to_unit(centre_crop_or_pad(volume, ACDC_SHAPE))
            arrays[f"{phase.lower()}_labels"] = centre_crop_or_pad(labels, ACDC_SHAPE)
        np.savez_compressed(output / f"{folder.name}.npz", **arrays)
        split["train" if number <= 90 else "val" if number <= 100 else "test"].append(folder.name)
    return split


def load_analyze(header: Path) -> np.ndarray:
    """Read an Analyze pair whose image file may be gzipped while the header is not."""
    image = nib.load(str(header))
    candidates = [p for p in (header.with_suffix(".img.gz"), header.with_suffix(".img")) if p.is_file()]
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected one image file for {header}")
    image.file_map["image"].filename = str(candidates[0])
    return np.asanyarray(type(image).from_file_map(image.file_map).dataobj)[..., 0]


def prepare_lpba40(source: Path, output: Path):
    names = [f"S{i:02d}" for i in range(1, 41)]
    for name in names:
        volume = load_analyze(source / name / f"{name}.delineation.skullstripped.hdr")
        original = load_analyze(source / name / f"{name}.delineation.structure.label.hdr")
        labels = np.zeros(original.shape, np.uint8)
        for index, region in enumerate(LPBA40_REGIONS, 1):
            labels[original == region] = index
        np.savez_compressed(output / f"{name}.npz", image=scale_to_unit(volume), labels=labels)
    return {"train": names[:25], "val": names[25:30], "test": names[30:]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["acdc", "lpba40"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    split = {"acdc": prepare_acdc, "lpba40": prepare_lpba40}[args.dataset](args.source, args.output)
    (args.output / "split.json").write_text(json.dumps(split, indent=2) + "\n")
    print({k: len(v) for k, v in split.items()})


if __name__ == "__main__":
    main()
