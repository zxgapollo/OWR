"""Closed-form identities of the solver."""
import itertools

import numpy as np
import pytest
import torch

from owr import FourierBasis, Refiner, SeparableBasis, exponential, warp
from owr.ops import compose, gaussian_smooth, matvec3, solve3
from owr.phase import Measurement, damping
from owr.refine import reduce_system, solve_lpr, solve_owr, solve_scalar, solve_sequential, transfer_weights

SHAPE = (12, 10, 14)


@pytest.fixture
def measurement():
    """Random positive semidefinite tensors, some of them rank one."""
    torch.manual_seed(0)
    j = torch.randn(1, 3, 3, *SHAPE, dtype=torch.float64)
    j[:, 1:, :, :6] = 0
    tensor = torch.einsum("bki...,bkj...->bij...", j, j)
    moment = torch.randn(1, 3, *SHAPE, dtype=torch.float64)
    return Measurement(tensor, moment, damping(tensor, 0.3, 0.010001))


@pytest.fixture
def pair():
    torch.manual_seed(1)
    fixed = gaussian_smooth(torch.randn(1, 1, 32, 28, 24), 1.5)
    fixed = (fixed - fixed.min()) / (fixed.max() - fixed.min())
    initial = gaussian_smooth(torch.randn(1, 3, 32, 28, 24), 5.0) * 5
    return fixed, warp(fixed, -0.5 * initial), initial


def dense_basis(shape, order):
    """Constant, cosine and sine plane waves on the full grid, built without the FFT."""
    z, y, x = torch.meshgrid(*[torch.arange(n, dtype=torch.float64) / n for n in shape], indexing="ij")
    rows, values = [torch.ones_like(x)], range(-order, order + 1)
    for k in itertools.product(values, repeat=3):
        if k > (0, 0, 0):
            angle = 2 * np.pi * (k[0] * x + k[1] * y + k[2] * z)
            rows += [torch.cos(angle), torch.sin(angle)]
    return torch.stack(rows)


def test_joint_solution_minimises_the_quadratic(measurement):
    """Gradients with respect to a and s vanish at the closed-form solution (without the ridge)."""
    m, basis = measurement, FourierBasis(SHAPE, 1, "cpu")
    update = solve_owr(m, basis, gamma=0.0)
    shared, local = update.shared.double(), update.local.double()
    residual = matvec3(m.tensor, shared + local) - m.moment
    grad_s = residual + m.damping[:, None] * local
    psi = dense_basis(SHAPE, 1)
    grad_a = torch.einsum("kdhw,bidhw->bik", psi, residual)
    assert grad_s.abs().max() < 1e-5 * m.moment.abs().max()
    assert grad_a.abs().max() < 1e-4 * torch.einsum("kdhw,bidhw->bik", psi.abs(), m.moment.abs()).max()


def test_owr_equals_lpr_plus_directional_transfer(measurement):
    m = measurement
    update = solve_owr(m, FourierBasis(SHAPE, 1, "cpu"))
    a, _, _ = reduce_system(m)
    transfer = m.damping[:, None] * solve3(a, update.shared.double())
    assert torch.allclose(update.total.double(), solve_lpr(m).total + transfer, atol=1e-5)


def test_shared_translation_is_recovered(measurement):
    """A motion inside the subspace is recovered when its axes are observed somewhere."""
    m = measurement
    motion = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64).view(1, 3, 1, 1, 1).expand_as(m.moment)
    update = solve_owr(m._replace(moment=matvec3(m.tensor, motion)), FourierBasis(SHAPE, 1, "cpu"), gamma=1e-10)
    assert torch.allclose(update.total.double(), motion, atol=1e-4)


def test_controls_share_the_fitted_field(measurement):
    m, basis = measurement, FourierBasis(SHAPE, 1, "cpu")
    assert torch.equal(solve_scalar(m, basis).shared, solve_owr(m, basis).shared)
    assert torch.allclose(solve_sequential(m, basis).local, solve_lpr(m).total)


def test_transfer_weights_are_complementary(measurement):
    weights = transfer_weights(measurement)
    a, _, _ = reduce_system(measurement)
    d = measurement.damping[..., None, None] * torch.linalg.inv(a.permute(0, 3, 4, 5, 1, 2))
    assert torch.allclose(weights.flip(-1), torch.linalg.eigvalsh(d), atol=1e-9)


@pytest.mark.parametrize("order", [1, 2])
def test_fft_assembly_matches_dense_products(measurement, order):
    m = measurement
    _, t_l, m_l = reduce_system(m)
    fast = FourierBasis(SHAPE, order, "cpu").solve(t_l, m_l, 1e-4)
    psi = dense_basis(SHAPE, order).reshape(-1, int(np.prod(SHAPE)))
    t, rhs = t_l[0].reshape(3, 3, -1), m_l[0].reshape(3, -1)
    k = psi.shape[0]
    h = torch.einsum("kn,ijn,ln->ikjl", psi, t, psi).reshape(3 * k, 3 * k)
    h = h + 1e-4 * h.trace() / (3 * k) * torch.eye(3 * k, dtype=h.dtype)
    a = torch.linalg.solve(h, (rhs @ psi.T).reshape(-1))
    assert torch.allclose(fast[0].double(), (a.view(3, k) @ psi).reshape(3, *SHAPE), atol=1e-4)


@pytest.mark.parametrize("family, per_axis", [("fourier", 5), ("bspline", 5), ("legendre", 5), ("wavelet", 4)])
def test_all_bases_refine(pair, family, per_axis):
    fixed, moving, initial = pair
    basis = SeparableBasis(fixed.shape[2:], family, per_axis, "cpu")
    refined = Refiner(fixed, basis=basis)(moving, initial)
    assert torch.isfinite(refined).all()
    if family == "fourier":
        assert torch.allclose(refined, Refiner(fixed)(moving, initial), atol=2e-2)


def test_chunked_processing_is_equivalent(pair):
    fixed, moving, initial = pair
    assert torch.allclose(Refiner(fixed, chunk=4)(moving, initial), Refiner(fixed)(moving, initial), atol=2e-2)


def test_aligned_images_are_left_unchanged(pair):
    fixed, _, _ = pair
    zero = torch.zeros(1, 3, *fixed.shape[2:])
    for method in Refiner.METHODS:
        assert Refiner(fixed)(fixed, zero, method).abs().max() < 1e-3


def test_exponential_of_a_translation():
    v = torch.ones(1, 3, 8, 8, 8) * torch.tensor([0.5, -0.25, 1.0]).view(1, 3, 1, 1, 1)
    assert torch.allclose(exponential(v, 4), v, atol=1e-5)
    assert torch.allclose(compose(v, v), 2 * v, atol=1e-5)


def test_invalid_inputs_are_rejected(pair):
    fixed, moving, initial = pair
    with pytest.raises(ValueError):
        Refiner(fixed)(moving, initial[..., :-1])
    with pytest.raises(ValueError):
        Refiner(fixed)(moving, initial, "unknown")
