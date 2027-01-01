"""Refinement with known motion on a synthetic pair (CPU, under a minute).

The image has edges separated by flat regions, so many voxels observe the motion
in some directions only. The motion combines a field from the shared subspace
with a finer random field. Coupling helps while the smooth part dominates, and
its advantage over LPR shrinks or reverses as the finer part grows (Theorem 1).
"""
import torch

from owr import Refiner, exponential, warp
from owr.ops import gaussian_smooth

shape = (64, 64, 64)
torch.manual_seed(0)

fixed = gaussian_smooth(torch.randn(1, 1, *shape), 4.0)
fixed = gaussian_smooth(torch.sigmoid(7.5 * (fixed / fixed.std() - 1.0)), 0.7)
refiner = Refiner(fixed)


def unit_rms(field):
    return field / field.square().sum(1).mean().sqrt()


coefficients = torch.randn(1, 3 * refiner.basis.size).double()
smooth = unit_rms(refiner.basis.synthesise(coefficients).float())
fine = unit_rms(gaussian_smooth(torch.randn(1, 3, *shape), 4.0))

print("fine/smooth   mean error (voxels):  initial    LPR    OWR")
for ratio in (0.0, 0.5, 1.0):
    velocity = 1.5 * (smooth + ratio * fine)
    truth = exponential(velocity, 7)
    moving = warp(fixed, exponential(-velocity, 7))
    initial = torch.zeros_like(truth)              # replace with the prediction of a network
    fields = [initial, refiner(moving, initial, "lpr"), refiner(moving, initial, "owr")]
    errors = [(u - truth).norm(dim=1)[0, 8:-8, 8:-8, 8:-8].mean().item() for u in fields]
    print(f"{ratio:11.1f}{'':25s}" + "  ".join(f"{e:5.3f}" for e in errors))
