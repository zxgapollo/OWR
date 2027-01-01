"""Shared code for refining and scoring exported pairs.

Every pair is one ``.npz`` file, so that predictions of any network can be
evaluated without importing it. See ``docs/DATA.md`` for the format.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from . import metrics
from .baselines import IOConfig, MorphonConfig, RegTTRConfig, instance_optimisation, morphon, reg_ttr
from .ops import warp
from .refine import Refiner


@dataclass
class Protocol:
    """Scoring rules of one benchmark, read from ``configs/<name>.yaml``."""

    name: str
    score: str                                   # "tre", "tre_sgdir" or "dice"
    spacing: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])  # (x, y, z)
    labels: Optional[List[int]] = None           # evaluated foreground labels
    label_policy: str = "all"                    # labels counted per pair: "all", or those present in "either" / "both"
    label_warp: str = "nearest"
    dice_eps: float = 0.0
    folding: str = "central"                     # "central": negative; "forward": non-positive
    methods: Dict[str, dict] = field(default_factory=dict)
    tuned: Dict[str, Dict[str, dict]] = field(default_factory=dict)  # settings selected for each baseline

    @classmethod
    def load(cls, path) -> "Protocol":
        import yaml

        values = yaml.safe_load(Path(path).read_text())
        labels = values.get("labels")
        if isinstance(labels, dict):
            values["labels"] = list(range(labels["first"], labels["last"] + 1))
        return cls(**values)

    def use_baseline(self, name: str) -> None:
        """Add the settings selected on development pairs for one baseline."""
        if name not in self.tuned:
            raise KeyError(f"No tuned settings for {name!r}; available: {sorted(self.tuned)}")
        self.methods = {**self.methods, **self.tuned[name]}

    def active_labels(self, fixed: np.ndarray, moving: np.ndarray) -> List[int]:
        """Labels scored for one pair, decided from the unwarped segmentations."""
        a, b = set(np.unique(fixed).tolist()), set(np.unique(moving).tolist())
        if self.labels is None:
            return sorted((a & b) - {0})
        present = {"all": set(self.labels), "either": a | b, "both": a & b}[self.label_policy]
        return [label for label in self.labels if label in present]

    @property
    def lower_is_better(self) -> bool:
        return self.score != "dice"


@dataclass
class Pair:
    """Images, prediction and annotations of one registration."""

    name: str
    subjects: List[str]
    fixed: torch.Tensor
    moving: torch.Tensor
    displacement: torch.Tensor
    fixed_labels: Optional[torch.Tensor] = None
    moving_labels: Optional[torch.Tensor] = None
    fixed_landmarks: Optional[torch.Tensor] = None
    moving_landmarks: Optional[torch.Tensor] = None
    content: Optional[tuple] = None              # unpadded region as slices

    @classmethod
    def load(cls, path, device="cpu") -> "Pair":
        z = np.load(path, allow_pickle=False)

        def volume(key, dtype):
            return torch.from_numpy(z[key].astype(dtype))[None, None].to(device) if key in z else None

        def points(key):
            return torch.from_numpy(z[key].astype(np.float32)).to(device) if key in z else None

        content = tuple(slice(int(a), int(b)) for a, b in z["content"]) if "content" in z else None
        subjects = [str(s) for s in z["subjects"]] if "subjects" in z else [Path(path).stem]
        return cls(Path(path).stem, subjects, volume("fixed", np.float32), volume("moving", np.float32),
                   torch.from_numpy(z["displacement"].astype(np.float32))[None].to(device),
                   volume("fixed_labels", np.int64), volume("moving_labels", np.int64),
                   points("fixed_landmarks"), points("moving_landmarks"), content)


def run_method(method: str, settings: dict, pair: Pair, refiner: Refiner, start: torch.Tensor) -> torch.Tensor:
    """Apply one refinement to the supplied field."""
    if method in Refiner.METHODS:
        return refiner(pair.moving, start, method, **settings)
    if method == "morphon":
        return morphon(refiner, pair.moving, start, MorphonConfig(**settings))
    if method == "io":
        return instance_optimisation(pair.fixed, pair.moving, start, IOConfig(**settings))
    if method == "regttr":
        return reg_ttr(pair.fixed, pair.moving, start, RegTTRConfig(**settings))
    raise ValueError(f"Unknown method {method!r}")


@torch.no_grad()
def evaluate(pair: Pair, displacement: torch.Tensor, protocol: Protocol, surfaces: bool = True) -> Dict[str, float]:
    """Score one field on the unpadded fixed grid."""
    region = pair.content or (slice(None),) * 3
    inside = (slice(None), slice(None), *region)
    cropped = displacement[inside]
    # The Jacobian depends only on differences of the field, so cropping is exact.
    forward = protocol.folding == "forward"
    row = {"fold": metrics.folding_percent(cropped, protocol.folding, inclusive=forward),
           "sdlogj": metrics.sdlogj(cropped)}
    warped = warp(pair.moving, displacement, padding_mode="reflection")
    row["ssim"] = metrics.ssim(pair.fixed[inside], warped[inside])
    if pair.fixed_landmarks is not None:
        row["tre"] = metrics.tre(displacement, pair.fixed_landmarks, pair.moving_landmarks, protocol.spacing)
        row["tre_sgdir"] = metrics.tre_sgdir(displacement, pair.fixed_landmarks, pair.moving_landmarks)
    if pair.fixed_labels is not None:
        fixed = pair.fixed_labels[inside][0, 0].cpu().numpy()
        moving = pair.moving_labels[inside][0, 0].cpu().numpy()
        result = metrics.warp_labels(pair.moving_labels, displacement, protocol.label_warp)
        result = result[inside][0, 0].cpu().numpy()
        labels = protocol.active_labels(fixed, moving)
        row["dice"] = float(np.mean(list(metrics.dice(fixed, result, labels, protocol.dice_eps).values())))
        if surfaces:
            row.update(metrics.surface_distances(fixed, result, labels, protocol.spacing[::-1]))
    return row
