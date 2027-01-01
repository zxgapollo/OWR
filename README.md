# Observability-weighted refinement (OWR)

Official PyTorch implementation of **Observability-weighted refinement for learned
deformable image registration**, Xiaoguang Zhu and Xianjin Dai, Department of
Radiation Oncology, Stanford University.

OWR refines the displacement predicted by a registration network for one image
pair. It needs the two images and the predicted field. There is no training, no
network gradient and no iterative optimiser.

Motion along a vessel wall or an organ surface hardly changes the local image, yet
a neighbouring branch may reveal it. OWR measures phase differences between the
fixed and the warped moving image and builds a 3 x 3 tensor at every voxel, which
tells how well each direction is observed. One closed-form solve then estimates a
smooth shared field together with local displacements:

```
LPR    r_loc = (T + ΛI)⁻¹ m                      weakly observed motion shrinks to zero
OWR    r     = r_loc + D Φa,  D = Λ(T + ΛI)⁻¹    shared motion enters where LPR lost it
```

Three coarse-to-fine layers of this solve are composed with the prediction. The
same settings are used for all datasets and networks.

## Installation

```bash
git clone https://github.com/zxgapollo/OWR.git
cd OWR
pip install -e .          # Python >= 3.9, PyTorch >= 2.0
```

## Usage

```python
from owr import refine, warp

# fixed, moving: (1, 1, D, H, W), scaled to [0, 1]
# predicted:     (1, 3, D, H, W), pull displacement in voxels, channels (x, y, z) along (W, H, D)
refined = refine(fixed, moving, predicted)
warped = warp(moving, refined)
```

Many networks order the channels along `(D, H, W)` or use normalised coordinates.
`owr.fields` converts these conventions:

```python
from owr.fields import from_array_order, from_normalised_map, from_unit_displacement

predicted = from_array_order(voxelmorph_flow)          # VoxelMorph, TransMorph
predicted = from_unit_displacement(icon_displacement)  # GradICON, uniGradICON
```

To refine several fields of one pair, keep the `Refiner`, which caches the filters
and the fixed-image responses:

```python
from owr import Refiner

refiner = Refiner(fixed)
owr = refiner(moving, predicted)             # K = 125 Fourier functions
lpr = refiner(moving, predicted, "lpr")      # local solves only
```

For NIfTI files with a Learn2Reg displacement `(X, Y, Z, 3)`:

```bash
python scripts/refine.py --fixed fixed.nii.gz --moving moving.nii.gz \
    --displacement predicted.nii.gz --output refined.nii.gz --warped warped.nii.gz
```

Two small examples run on a CPU: `examples/quickstart.py` and
`examples/two_sites.py` (Fig. 3).

**Memory.** In the timing runs of the paper, peak GPU memory was about 5.5 GB for
96 x 96 x 112 and 23.5 GB for 192 x 160 x 256. `Refiner(fixed, chunk=3)` or
`--chunk 3` processes three filters at a time, which lowers the peak at the cost of
some speed.

## Results

Mean over test pairs, from the paper. TRE and TRE_SG: lower is better. Dice: higher
is better.

| Dataset | Metric | Network | Prediction | + LPR | + OWR |
|---|---|---|---:|---:|---:|
| LungCT | TRE_SG (voxels) | U-Net | 2.45 | 2.23 | **2.13** |
| Lung250M-4B | TRE (mm) | U-Net | 7.89 | 6.81 | **6.34** |
| Lung250M-4B | TRE (mm) | GradICON, adapted | **5.00** | 5.03 | 5.51 |
| NLST | TRE (mm) | AutoFuse | 3.34 | 2.99 | **2.91** |
| AbdomenCTCT | Dice (%) | uniGradICON | 53.30 | 55.10 | **55.17** |
| ACDC | Dice (%) | VoxelMorph | 75.27 | 77.42 | **77.69** |
| IXI | Dice (%) | TransMorph-diff | 59.34 | 65.13 | **65.42** |
| LPBA40 | Dice (%) | VoxelMorph | 66.02 | 67.25 | **67.35** |
| OASIS-L2R | Dice (%) | VoxelMorph | 75.90 | 78.22 | **78.30** |
| OASIS-L2R | Dice (%) | TransMorph | **85.89** | 85.17 | 85.14 |

OWR improved the prediction in 43 of 58 configurations and LPR in 38 of 56. It can
reduce accuracy, as in the two rows above where the prediction is best. Starting Reg-TTR from the OWR result improved its
final accuracy in 34 of 40 matched comparisons. On an A100, one refinement takes
0.13 s on ACDC, 0.26 s on lung CT, 1.31 s on abdominal CT and 1.76 s on IXI.

## Reproducing the experiments

1. Obtain the datasets and network weights from their providers.
2. Run a network and export each pair with `owr.data.save_pair`.
   [docs/DATA.md](docs/DATA.md) describes the format, the preprocessing and the
   coordinate conventions of each benchmark.
3. Refine, score and summarise:

```bash
python scripts/run_benchmark.py --protocol configs/acdc.yaml --pairs exports/acdc/voxelmorph \
    --baseline VoxelMorph --methods lpr owr io50 regttr10 owr+regttr10 owr+regttr_after_owr \
    --output results/acdc_voxelmorph.jsonl

python scripts/summarize.py --protocol configs/acdc.yaml results/acdc_*.jsonl
```

`configs/` holds the scoring rules of each benchmark and the settings of every
comparison method, including those selected on development pairs for each network.
`a+b` starts method `b` from the result of `a`.

| Script | Purpose |
|---|---|
| `scripts/prepare_mri.py` | preprocessing of ACDC and LPBA40 |
| `scripts/run_benchmark.py` | LPR, OWR, controls, Morphon, IO and Reg-TTR with all metrics |
| `scripts/summarize.py` | tables and paired subject bootstrap |
| `scripts/synthetic_gain.py` | known-motion experiment (Fig. 8a,b) |
| `scripts/benchmark_runtime.py` | runtime and peak memory |

[docs/METHOD.md](docs/METHOD.md) maps the equations of the paper to the code.
Training code for the baseline networks is not included.

## Repository layout

```
owr/             solver, filters, bases, field conversions, metrics
owr/baselines/   instance optimisation, Morphon, Reg-TTR
owr/analysis/    directional errors, gain decomposition, uncertainty, bootstrap
configs/         protocols and settings
scripts/         command-line tools
examples/        small demonstrations
tests/           pytest suite, runs on a CPU in about a minute
```

## Citation

```bibtex
@unpublished{zhu2027owr,
  title   = {Observability-weighted refinement for learned deformable image registration},
  author  = {Zhu, Xiaoguang and Dai, Xianjin},
  year    = {2027},
  note    = {Manuscript}
}
```

## Acknowledgements

The Reg-TTR comparison follows the
[official implementation](https://github.com/VCL-HNU/Reg-TTR). The LungCT metrics
follow the evaluator released with SGDIR. We thank the organisers of Learn2Reg and the
providers of LungCT, AbdomenCTCT, NLST, Lung250M-4B, ACDC, IXI, LPBA40 and OASIS.

Contact: Xianjin Dai, xjdai@stanford.edu
