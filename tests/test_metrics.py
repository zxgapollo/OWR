"""Metrics and statistics on cases with known values."""
import numpy as np
import pytest
import torch

from owr import metrics
from owr.analysis.directional import axis_ratios, principal_axes, to_physical, weak_share
from owr.analysis.stats import paired_bootstrap

SHAPE = (10, 12, 14)


def translation(x, y, z):
    return torch.tensor([x, y, z], dtype=torch.float32).view(1, 3, 1, 1, 1).expand(1, 3, *SHAPE).clone()


def test_landmark_error_of_a_translation():
    fixed = torch.tensor([[3.0, 4.0, 5.0], [6.0, 2.0, 1.0]])
    moving = fixed + torch.tensor([1.0, 0.0, 2.0])
    assert metrics.tre(translation(1, 0, 2), fixed, moving) == pytest.approx(0, abs=1e-5)
    assert metrics.tre(translation(0, 0, 0), fixed, moving, (2, 1, 1)) == pytest.approx(8**0.5, rel=1e-5)
    assert metrics.tre_sgdir(translation(1, 0, 2), fixed, moving) == pytest.approx(0, abs=1e-5)


def test_jacobian_of_scaling_and_folding():
    grid = torch.arange(SHAPE[2], dtype=torch.float32).view(1, 1, 1, 1, -1).expand(1, 1, *SHAPE)
    u = torch.zeros(1, 3, *SHAPE)
    u[:, :1] = 0.5 * grid
    for scheme in ("central", "forward"):
        assert torch.allclose(metrics.jacobian_determinant(u, scheme), torch.tensor(1.5), atol=1e-4)
    assert metrics.sdlogj(u) == pytest.approx(0, abs=1e-5)
    u[:, :1] = -2 * grid
    assert metrics.folding_percent(u) == 100


def test_overlap_and_surface_distance():
    a = np.zeros((20, 20, 20), int)
    b = np.zeros_like(a)
    a[5:10, 5:10, 5:10] = 1
    b[7:12, 5:10, 5:10] = 1
    assert metrics.dice(a, b, [1])[1] == pytest.approx(60)
    same = metrics.surface_distances(a, a, [1])
    assert same == {"hd95": 0, "assd": 0}
    shifted = metrics.surface_distances(a, b, [1], (3, 1, 1))
    assert shifted["hd95"] == pytest.approx(6)
    assert metrics.surface_distances(a, b, [1, 2]) == {"hd95": None, "assd": None}


def test_label_warping_rules():
    labels = torch.zeros(1, 1, *SHAPE, dtype=torch.long)
    labels[..., 4:8] = 3
    for rule in ("nearest", "onehot"):
        warped = metrics.warp_labels(labels, translation(2, 0, 0), rule)
        assert torch.equal(warped[..., 2:6], torch.full_like(warped[..., 2:6], 3))
        assert warped[..., 6:12].sum() == 0


def test_ssim_and_relative_gain():
    x = torch.rand(1, 1, 16, 16, 16)
    assert metrics.ssim(x, x) == pytest.approx(100, abs=1e-3)
    assert metrics.relative_gain(4.0, 3.0, True) == pytest.approx(25)
    assert metrics.relative_gain(80.0, 85.0, False) == pytest.approx(25)


def test_directional_components():
    tensors = np.tile(np.diag([4.0, 1.0, 9.0]), (5, 1, 1))
    _, axes = principal_axes(tensors)
    errors = np.tile([0.0, 2.0, 0.0], (5, 1))          # weakest axis only
    assert weak_share(errors, axes) == pytest.approx(1)
    assert axis_ratios(np.full((5, 3), 1.0), np.full((5, 3), 2.0), axes) == pytest.approx([0.5] * 3)
    # J v is invariant when displacements and tensors change units together.
    spacing, v = np.array([3.5, 2.5, 3.5]), np.array([1.0, 2.0, 3.0])
    physical = to_physical(tensors, spacing)[0]
    assert (spacing * v) @ physical @ (spacing * v) == pytest.approx(v @ tensors[0] @ v)


def test_paired_bootstrap():
    d = np.array([1.0, 2.0, 3.0, -1.0])
    r = paired_bootstrap(d, [("a",), ("b",), ("c",), ("d",)], draws=4000)
    assert r["mean"] == pytest.approx(1.25) and r["wins"] == 3
    assert r["lo"] < r["mean"] < r["hi"]
    # Two directions of one subject are resampled together.
    clustered = paired_bootstrap(np.array([1.0, 1.0, 3.0, 3.0]), [("a",), ("a",), ("b",), ("b",)], draws=2000)
    assert (clustered["lo"], clustered["hi"]) == (1, 3)
