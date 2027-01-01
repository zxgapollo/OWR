"""Smooth subspaces for the shared motion and the reduced normal equations (Sec. 4.2).

The shared field is ``u(x) = Phi(x) a`` with ``Phi(x) = I_3 (x) psi(x)^T``: the
same ``K`` scalar functions describe each of the three components. Given the
reduced tensor ``T_L = D T`` and moment ``m_L = D m``, both classes below solve

    (H + gamma * tr(H) / (3K) * I) a = g,
    H = sum_x Phi^T T_L Phi,    g = sum_x Phi^T m_L,

in double precision and return the field ``Phi a``.
"""
from __future__ import annotations

import itertools
import math
from typing import Sequence

import torch


def _ridge_solve(h: torch.Tensor, g: torch.Tensor, gamma: float) -> torch.Tensor:
    """Solve the symmetric system with a ridge relative to the mean diagonal."""
    n = h.shape[-1]
    h = 0.5 * (h + h.transpose(-1, -2))
    scale = h.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None] / n
    eye = torch.eye(n, dtype=h.dtype, device=h.device)
    return torch.linalg.solve(h + gamma * scale * eye, g[..., None])[..., 0]


class FourierBasis:
    """Constant plus one cosine and one sine per frequency pair ``{k, -k}``.

    With ``0 < max|k| <= order`` the basis has ``K = (2 * order + 1) ** 3``
    functions: 27, 125 and 343 for orders 1, 2 and 3. Every entry of ``H`` is a
    Fourier coefficient of ``T_L`` at a sum of two basis frequencies, so six
    transforms of ``T_L`` and three of ``m_L`` give the system in
    ``O(N log N)`` instead of ``O(K^2 N)`` (Appendix A.4).
    """

    def __init__(self, shape: Sequence[int], order: int = 2, device=None):
        self.shape = tuple(int(n) for n in shape)
        self.order = int(order)
        if min(self.shape) <= 4 * self.order:
            raise ValueError("Every axis must be longer than 4 * order voxels")
        exponents = sorted(itertools.product(range(-order, order + 1), repeat=3))  # (x, y, z)
        position = {p: i for i, p in enumerate(exponents)}
        half = [k for k in exponents if k > (0, 0, 0)]
        self.size = 1 + 2 * len(half)

        # Rows express the real functions in complex exponentials.
        change = torch.zeros(self.size, len(exponents), dtype=torch.complex128)
        change[0, position[(0, 0, 0)]] = 1.0
        for row, k in enumerate(half):
            minus = tuple(-v for v in k)
            change[1 + 2 * row, position[k]] = 0.5
            change[1 + 2 * row, position[minus]] = 0.5
            change[2 + 2 * row, position[k]] = -0.5j
            change[2 + 2 * row, position[minus]] = 0.5j
        self.change = change.to(device)

        p = torch.tensor(exponents, dtype=torch.long)
        self._pair = self._fft_index(-(p[:, None] + p[None, :]), device)
        self._minus = self._fft_index(-p, device)
        self._plus = self._fft_index(p, device)

    def _fft_index(self, frequency: torch.Tensor, device):
        d, h, w = self.shape
        return tuple((frequency[..., axis] % n).to(device) for axis, n in ((2, d), (1, h), (0, w)))

    def _coefficients(self, volume: torch.Tensor, index) -> torch.Tensor:
        spectrum = torch.fft.fftn(volume.double(), dim=(-3, -2, -1))
        return spectrum[(slice(None), *index)]

    def assemble(self, tensor: torch.Tensor, moment: torch.Tensor):
        """Return ``H`` of shape ``(B, 3K, 3K)`` and ``g`` of shape ``(B, 3K)``."""
        b, k, c = tensor.shape[0], self.size, self.change
        h = torch.zeros(b, 3, k, 3, k, dtype=torch.float64, device=tensor.device)
        for i in range(3):
            for j in range(i, 3):
                block = (c @ self._coefficients(tensor[:, i, j], self._pair) @ c.T).real
                h[:, i, :, j, :] = block
                if j != i:
                    h[:, j, :, i, :] = block.transpose(-1, -2)
        g = torch.cat([(self._coefficients(moment[:, i], self._minus) @ c.T).real for i in range(3)], dim=1)
        return h.reshape(b, 3 * k, 3 * k), g

    def synthesise(self, coefficients: torch.Tensor) -> torch.Tensor:
        """Evaluate ``Phi a`` on the grid for ``a`` of shape ``(B, 3K)``."""
        b = coefficients.shape[0]
        a = coefficients.reshape(b, 3, self.size).to(torch.complex128) @ self.change
        spectrum = torch.zeros(b, 3, *self.shape, dtype=torch.complex128, device=a.device)
        spectrum[(slice(None), slice(None), *self._plus)] = a
        field = torch.fft.ifftn(spectrum, dim=(-3, -2, -1)).real
        return field * math.prod(self.shape)

    def solve(self, tensor: torch.Tensor, moment: torch.Tensor, gamma: float) -> torch.Tensor:
        h, g = self.assemble(tensor, moment)
        return self.synthesise(_ridge_solve(h, g, gamma)).to(moment.dtype)


class SeparableBasis:
    """Dense tensor-product bases used in the ablation of Table 13.

    ``family`` is ``"bspline"``, ``"legendre"``, ``"wavelet"`` or ``"fourier"``
    and ``per_axis`` is the number of functions along each axis, which gives
    ``K = per_axis ** 3``. Assembly costs ``O(K^2 N)``.
    """

    FAMILIES = ("fourier", "bspline", "legendre", "wavelet")

    def __init__(self, shape: Sequence[int], family: str, per_axis: int, device=None):
        self.shape = tuple(int(n) for n in shape)
        self.family, self.size = family, per_axis**3
        z, y, x = (axis_functions(family, n, per_axis, device) for n in self.shape)
        self.psi = torch.einsum("ad,bh,cw->abcdhw", z, y, x).reshape(self.size, -1).double()

    def assemble(self, tensor: torch.Tensor, moment: torch.Tensor):
        b, k, psi = tensor.shape[0], self.size, self.psi
        t = tensor.reshape(b, 3, 3, -1).double()
        h = torch.zeros(b, 3, k, 3, k, dtype=torch.float64, device=tensor.device)
        for n in range(b):
            for i in range(3):
                for j in range(3):
                    h[n, i, :, j, :] = (psi * t[n, i, j]) @ psi.T
        g = moment.reshape(b, 3, -1).double() @ psi.T
        return h.reshape(b, 3 * k, 3 * k), g.reshape(b, 3 * k)

    def synthesise(self, coefficients: torch.Tensor) -> torch.Tensor:
        b = coefficients.shape[0]
        return (coefficients.reshape(b, 3, self.size) @ self.psi).reshape(b, 3, *self.shape)

    def solve(self, tensor: torch.Tensor, moment: torch.Tensor, gamma: float) -> torch.Tensor:
        h, g = self.assemble(tensor, moment)
        return self.synthesise(_ridge_solve(h, g, gamma)).to(moment.dtype)


def axis_functions(family: str, n: int, count: int, device=None) -> torch.Tensor:
    """``count`` one-dimensional functions sampled on ``n`` voxels, with unit RMS."""
    t = (torch.arange(n, device=device, dtype=torch.float32) + 0.5) / n
    if family == "fourier":
        if count < 3 or count % 2 == 0:
            raise ValueError("The Fourier family needs an odd number of functions per axis")
        rows = [torch.ones_like(t)]
        for k in range(1, (count - 1) // 2 + 1):
            rows += [torch.cos(2 * math.pi * k * t), torch.sin(2 * math.pi * k * t)]
    elif family == "bspline":
        # Uniform cubic B-splines. They keep their local support, so they are
        # normalised but not orthogonalised.
        knot = 1.0 / (count - 1)
        s = torch.linspace(0, 1, n, device=device)
        rows = torch.stack([_cubic_bspline((s - j * knot) / knot) for j in range(count)])
        return rows / rows.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-8)
    elif family == "legendre":
        s = torch.linspace(-1, 1, n, device=device)
        rows = [torch.ones_like(s), s]
        for degree in range(2, count):
            rows.append(((2 * degree - 1) * s * rows[-1] - (degree - 1) * rows[-2]) / degree)
        rows = rows[:count]
    elif family == "wavelet":
        if count not in (2, 4, 8):
            raise ValueError("The wavelet family needs 2, 4 or 8 functions per axis")
        rows, level = [torch.ones_like(t)], 0
        while len(rows) < count:
            for k in range(2**level):
                lo, hi = k / 2**level, (k + 1) / 2**level
                mid = (lo + hi) / 2
                haar = ((t >= lo) & (t < mid)).float() - ((t >= mid) & (t < hi)).float()
                rows.append(_blur(haar, n / 2**level / 8))
            level += 1
    else:
        raise ValueError(f"Unknown basis family {family!r}; choose from {SeparableBasis.FAMILIES}")
    return _orthonormalise(rows)


def _cubic_bspline(u: torch.Tensor) -> torch.Tensor:
    a = u.abs()
    outer = torch.where(a < 2, (2 - a) ** 3 / 6, torch.zeros_like(a))
    return torch.where(a < 1, 2 / 3 - a**2 + a**3 / 2, outer)


def _blur(f: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma < 0.5:
        return f
    radius = int(math.ceil(3 * sigma))
    x = torch.arange(-radius, radius + 1, device=f.device, dtype=f.dtype)
    kernel = torch.exp(-(x**2) / (2 * sigma**2))
    padded = torch.nn.functional.pad(f[None, None], (radius, radius), mode="replicate")
    return torch.nn.functional.conv1d(padded, (kernel / kernel.sum())[None, None])[0, 0]


def _orthonormalise(rows) -> torch.Tensor:
    """Gram-Schmidt from coarse to fine under the mean inner product."""
    done = []
    for row in rows:
        r = row.clone()
        for q in done:
            r = r - (r * q).mean() * q
        done.append(r / r.pow(2).mean().sqrt().clamp_min(1e-8))
    return torch.stack(done)
