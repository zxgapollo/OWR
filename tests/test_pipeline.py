"""Baselines, field conversions, uncertainty and the command-line tools."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from owr import Refiner, exponential, fields, warp
from owr.analysis.gain import correction_by_axis, gain_decomposition
from owr.analysis.uncertainty import ErrorModel, PointData, collect
from owr.baselines import (
    IOConfig,
    MorphonConfig,
    RegTTRConfig,
    coupled_morphon,
    instance_optimisation,
    morphon,
    reg_ttr,
)
from owr.benchmark import Protocol
from owr.data import pad_to_multiple, prepare_thoracic_ct, save_pair, thoracic_landmarks
from owr.ops import gaussian_smooth, sample_at_points, voxel_grid

ROOT = Path(__file__).resolve().parents[1]
SHAPE = (32, 32, 32)


@pytest.fixture(scope="module")
def problem():
    torch.manual_seed(2)
    fixed = gaussian_smooth(torch.randn(1, 1, *SHAPE), 1.5)
    fixed = (fixed - fixed.min()) / (fixed.max() - fixed.min())
    v = gaussian_smooth(torch.randn(1, 3, *SHAPE), 6.0)
    v = v / v.std()
    return fixed, warp(fixed, exponential(-v, 6)), exponential(v, 6)


def error(field, truth):
    return float((field - truth).norm(dim=1)[0, 4:-4, 4:-4, 4:-4].mean())


def test_every_refinement_reduces_the_error(problem):
    fixed, moving, truth = problem
    start = torch.zeros_like(truth)
    refiner = Refiner(fixed)
    results = {
        "lpr": refiner(moving, start, "lpr"),
        "owr": refiner(moving, start, "owr"),
        "morphon": morphon(refiner, moving, start, MorphonConfig(iterations=8)),
        "coupled": coupled_morphon(refiner, moving, start, MorphonConfig(iterations=5), folding_margin=5.0),
        "io": instance_optimisation(fixed, moving, start, IOConfig(steps=30, lr=0.1, diffusion=1.0)),
        "io_ngf": instance_optimisation(fixed, moving, start, IOConfig(30, 0.1, 1.0, "ngf")),
        "regttr": reg_ttr(fixed, moving, start, RegTTRConfig(steps=20, lr=0.1)),
    }
    for name, field in results.items():
        assert error(field, truth) < 0.9 * error(start, truth), name


def test_field_conversions(problem):
    _, _, u = problem
    d, h, w = SHAPE
    points = voxel_grid(SHAPE, "cpu", torch.float32) + u.permute(0, 2, 3, 4, 1)
    grid = 2 * points / torch.tensor([w - 1, h - 1, d - 1]) - 1
    assert torch.allclose(fields.from_normalised_map(grid), u, atol=1e-4)
    assert torch.allclose(fields.from_array_order(fields.from_array_order(u)), u)
    assert torch.allclose(fields.from_unit_displacement(u.flip(1) / 31), u, atol=1e-4)
    assert torch.allclose(fields.resample(torch.ones(1, 3, 9, 9, 9), (17, 17, 17)), torch.tensor(2.0))


def test_nifti_round_trip(problem, tmp_path):
    _, _, u = problem
    fields.save_displacement(tmp_path / "u.nii.gz", u, np.eye(4))
    assert torch.allclose(fields.load_displacement(tmp_path / "u.nii.gz"), u)


def test_thoracic_preprocessing_keeps_landmarks_aligned():
    """A bright 2-voxel cube stays under its landmark after resampling and padding."""
    volume = np.full((40, 44, 50), -800.0, np.float32)
    volume[10:12, 20:22, 30:32] = 700
    prepared, front, content = prepare_thoracic_ct(volume)
    point = torch.from_numpy(thoracic_landmarks(np.array([[10.5, 20.5, 30.5]]), front)).float()
    assert sample_at_points(torch.from_numpy(prepared)[None, None], point).item() == pytest.approx(1, abs=1e-5)
    assert (content[:, 1] - content[:, 0]).tolist() == [20, 22, 25]
    assert pad_to_multiple(np.zeros((17, 16, 30)))[0].shape == (32, 16, 32)


def test_gain_matches_its_identity(problem):
    fixed, moving, truth = problem
    refiner = Refiner(fixed)
    m = refiner.measure(moving, torch.zeros_like(truth), 3)
    g = gain_decomposition(m, refiner.basis, truth)
    assert g["G"] == pytest.approx(g["kappa"] * g["W"] - g["B"])
    assert correction_by_axis(m, refiner.basis).sum().item() == pytest.approx(1)


def test_uncertainty_model(problem):
    fixed, moving, truth = problem
    refiner = Refiner(fixed)
    m = refiner.measure(moving, torch.zeros_like(truth), 3)
    points = torch.rand(400, 3) * 31
    data = collect(m, refiner.basis, sample_at_points(-truth, points), points)
    assert np.linalg.eigvalsh(data.shared).min() > -1e-10
    # Errors drawn from a known model are covered at the nominal rates.
    model = ErrorModel((3.5, 2.5, 3.5), heavy_tailed=False)
    model.theta = np.log([2.0, 0.5, 1.0, 0.1])
    rng = np.random.default_rng(0)
    factor = np.linalg.cholesky(model.scale(data))
    data = PointData(np.einsum("nij,nj->ni", factor, rng.standard_normal((400, 3))), data.tensor, data.damping,
                     data.shared, data.update)
    fitted = ErrorModel((3.5, 2.5, 3.5), heavy_tailed=False).fit(data)
    assert fitted.nll(data) <= model.nll(data) + 1e-3
    assert np.abs(fitted.coverage(data) - [50, 68.27, 90, 95]).max() < 7
    student = ErrorModel((3.5, 2.5, 3.5)).fit(data)
    assert student.parameters["nu"] > 5


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.yaml")), ids=lambda p: p.stem)
def test_protocols_load(path):
    protocol = Protocol.load(path)
    groups = [protocol.methods, *protocol.tuned.values()]
    config = {"io": IOConfig, "regttr": RegTTRConfig, "morphon": MorphonConfig}
    for settings in (s for g in groups for s in g.values()):
        settings = dict(settings)
        method = settings.pop("method")
        if method in config:
            config[method](**settings)
        else:
            assert method in Refiner.METHODS


def test_benchmark_scripts(problem, tmp_path):
    fixed, moving, truth = problem
    labels = (fixed[0, 0].numpy() > 0.5).astype(np.uint8) + 1
    moved = (moving[0, 0].numpy() > 0.5).astype(np.uint8) + 1
    for i in range(2):
        save_pair(tmp_path / "pairs" / f"p{i}.npz", fixed[0, 0].numpy(), moving[0, 0].numpy(), 0.5 * truth, [f"s{i}"],
                  labels, moved)
    run = dict(cwd=ROOT, check=True, capture_output=True, text=True, env={"PYTHONPATH": str(ROOT), "PATH": ""})
    output = tmp_path / "rows.jsonl"
    command = [sys.executable, "scripts/run_benchmark.py", "--protocol", "configs/acdc.yaml", "--pairs",
               str(tmp_path / "pairs"), "--output", str(output), "--methods", "lpr", "owr", "owr+regttr_after_owr",
               "--baseline", "VoxelMorph", "--device", "cpu"]
    subprocess.run(command, **run)
    subprocess.run(command, **run)                     # a second call adds nothing
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 8
    dice = {r["method"]: r["dice"] for r in rows}
    assert dice["owr"] > dice["baseline"]
    table = subprocess.run([sys.executable, "scripts/summarize.py", "--protocol", "configs/acdc.yaml", str(output)],
                           **run).stdout
    assert "better on 2/2 pairs" in table


def test_refine_command(problem, tmp_path):
    import nibabel as nib

    fixed, moving, _ = problem
    for name, image in (("f", fixed), ("m", moving)):
        nib.save(nib.Nifti1Image(image[0, 0].numpy(), np.eye(4)), tmp_path / f"{name}.nii.gz")
    subprocess.run([sys.executable, "scripts/refine.py", "--fixed", str(tmp_path / "f.nii.gz"), "--moving",
                    str(tmp_path / "m.nii.gz"), "--output", str(tmp_path / "u.nii.gz"), "--device", "cpu"],
                   cwd=ROOT, check=True, env={"PYTHONPATH": str(ROOT), "PATH": ""}, capture_output=True)
    expected = Refiner(fields.min_max(fixed))(fields.min_max(moving), torch.zeros(1, 3, *SHAPE))
    assert torch.allclose(fields.load_displacement(tmp_path / "u.nii.gz"), expected, atol=2e-2)
