from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class FixedObjectiveScales:
    latency_ms: float = 5000.0
    peak_vram_gb: float = 16.0
    lpips_score: float = 1.0

    def as_mapping(self) -> dict[str, float]:
        return {
            "latency_ms": self.latency_ms,
            "peak_vram_gb": self.peak_vram_gb,
            "lpips_score": self.lpips_score,
        }


def normalize_minimization_values(
    values: Sequence[Sequence[float]] | np.ndarray,
    objectives: Sequence[str],
    scales: Mapping[str, float],
) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    scale = np.asarray([float(scales[name]) for name in objectives], dtype=float)
    if np.any(~np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("objective scales must be finite and positive")
    return matrix / scale


def fixed_acquisition_reference_max(
    objectives: Sequence[str],
    scales: Mapping[str, float],
) -> np.ndarray:
    physical_reference = np.asarray([float(scales[name]) for name in objectives], dtype=float)
    normalized = normalize_minimization_values([physical_reference], objectives, scales)[0]
    return -normalized


def standardize_reference(
    reference: Sequence[float] | np.ndarray,
    observed_max_values: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    observed = np.asarray(observed_max_values, dtype=float)
    ref = np.asarray(reference, dtype=float)
    mean = observed.mean(axis=0)
    std = observed.std(axis=0, ddof=1)
    std = np.where(std > 1e-8, std, 1e-8)
    return (ref - mean) / std


def post_hoc_evaluation_reference_max(
    complete_study_objectives: Sequence[Sequence[float]] | np.ndarray,
    epsilon: float = 1e-9,
) -> np.ndarray:
    values = np.asarray(complete_study_objectives, dtype=float)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("complete study objectives must be a non-empty matrix")
    if not np.isfinite(values).all():
        raise ValueError("complete study objectives contain non-finite values")
    return -(values.max(axis=0) + float(epsilon))
