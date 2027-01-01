# Data and pair files

The refinements need the two images and the predicted displacement. Evaluation
therefore starts from exported pairs and does not depend on any network code.
No images, annotations or network weights are distributed here. Each dataset
keeps the terms of its provider.

## Pair format

`scripts/run_benchmark.py` reads one `.npz` file per pair.

| Key | Shape | Content |
|---|---|---|
| `fixed`, `moving` | `(D, H, W)` | images on one grid, scaled to `[0, 1]` as for the network |
| `displacement` | `(3, D, H, W)` | predicted pull map minus identity, in voxels, channels `(x, y, z)` |
| `subjects` | `(S,)` strings | subjects in the pair, used by the bootstrap; list a patient once when both images are theirs |
| `fixed_labels`, `moving_labels` | `(D, H, W)` | optional integer segmentations |
| `fixed_landmarks`, `moving_landmarks` | `(N, 3)` | optional row-paired voxel coordinates in `(x, y, z)` on the padded grid |
| `content` | `(3, 2)` | optional range of the unpadded image along `(D, H, W)` |

`owr.data.save_pair` writes this format:

```python
from owr.data import save_pair
from owr.fields import from_array_order

u = model(moving, fixed)                 # for example VoxelMorph: voxels, channels (D, H, W)
save_pair("exports/acdc/voxelmorph/patient101_ED-ES.npz", fixed_np, moving_np,
          from_array_order(u), subjects=["patient101"],
          fixed_labels=fixed_seg, moving_labels=moving_seg)
```

## Displacement conventions

All fields are pull maps: `warped(x) = moving(x + u(x))`. Coordinates are
zero-based voxel indices with aligned corners. Axis `x` runs along `W`, `y` along
`H` and `z` along `D`. `owr.fields` converts the usual alternatives.

| Source | Helper |
|---|---|
| voxel units, channels `(D, H, W)`: VoxelMorph, TransMorph, SACB-Net, Learn2Reg files | `from_array_order` |
| absolute `grid_sample` map in `[-1, 1]` | `from_normalised_map` |
| unit coordinates, channels `(D, H, W)`: GradICON, uniGradICON | `from_unit_displacement` |
| prediction on another grid | `resample` |

Check a new converter by warping the moving image with `owr.warp` and comparing it
with the warped image returned by the network.

## Datasets

| Protocol | Test pairs | Grid and intensity | Score |
|---|---|---|---|
| LungCT | 9 | half resolution, HU clipped to [-800, 700], padded to multiples of 16 | `tre_sgdir` (voxels) |
| Lung250M-4B | 15 | as LungCT, after resampling to 1.75 x 1.25 x 1.75 mm | TRE (mm) |
| NLST | 30 | as Lung250M-4B | TRE (mm) |
| AbdomenCTCT | 45 | HU clipped to [-1000, 1000], centre crop, padded to multiples of 16 | Dice, 13 organs |
| ACDC | 100 | 128 x 128 x 32 at 1.5 x 1.5 x 3.15 mm | Dice, 3 structures |
| IXI | 115 | arrays released with TransMorph, 160 x 192 x 224 | Dice, 30 structures |
| LPBA40 | 90 | crop `[10:170, 12:204, 10:170]` at 1 mm | Dice, 54 regions |
| OASIS-L2R | 19 | Learn2Reg Task 3 arrays, 160 x 192 x 224 | Dice, 35 structures |
| OASIS-Neurite | 98 atlas, 1000 inter-subject | aligned images, crop 160 x 144 x 192 | Dice, 35 structures |

`owr.data` contains the thoracic preprocessing and `scripts/prepare_mri.py` the
preprocessing of ACDC and LPBA40.

Details that change the numbers:

* **Landmarks at half resolution.** The downsampling maps a native voxel centre `p`
  to `(p - 0.5) / 2`, before padding (`owr.data.thoracic_landmarks`). This is used
  for Lung250M-4B and NLST.
* **LungCT.** The comparison with SGDIR follows its released evaluator. That loader
  treats the first landmark row as a header and divides coordinates by two. Export
  the landmarks in the same way to obtain `tre_sgdir` as in Table 2. Folding counts
  non-positive determinants of forward differences there, and negative determinants
  of central differences for all other protocols.
* **Labels.** IXI warps each label linearly and takes the maximum. The other
  protocols use nearest-neighbour sampling. `label_policy` in a config states
  which labels are averaged when a structure is missing from an image.
* **OASIS-Neurite.** Refinements run at 80 x 72 x 96. The baseline field on this grid
  is subtracted from the refined one, and the difference is upsampled with
  `owr.fields.resample` and added to the full-resolution prediction.
* **Foundation models.** uniGradICON predictions are converted from unit coordinates.
  On MRI, the correction is estimated on the grid of the refinement and added to
  the full-resolution field in the same way.
