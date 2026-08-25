from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def hypervolume_min_3d(points: np.ndarray, reference: np.ndarray) -> float:
    matrix = np.asarray(points, dtype=float)
    ref = np.asarray(reference, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != 3:
        raise ValueError("three-objective hypervolume requires an n-by-3 matrix")
    if ref.shape != (3,) or not np.isfinite(ref).all():
        raise ValueError("hypervolume reference must be a finite length-three vector")
    if len(matrix) == 0:
        return 0.0
    if not np.isfinite(matrix).all():
        raise ValueError("hypervolume points contain non-finite values")
    matrix = matrix[np.all(matrix < ref, axis=1)]
    if len(matrix) == 0:
        return 0.0
    matrix = matrix[_pareto_mask_min(matrix)]
    x_values = np.unique(matrix[:, 0])
    volume = 0.0
    for index, x_value in enumerate(x_values):
        next_x = x_values[index + 1] if index + 1 < len(x_values) else ref[0]
        width = float(next_x - x_value)
        if width <= 0:
            continue
        active = matrix[matrix[:, 0] <= x_value + 1e-15, 1:]
        volume += width * _union_area_min_2d(active, ref[1:])
    return float(volume)


def _union_area_min_2d(points: np.ndarray, reference: np.ndarray) -> float:
    matrix = np.asarray(points, dtype=float)
    ref = np.asarray(reference, dtype=float)
    matrix = matrix[np.all(matrix < ref, axis=1)]
    if len(matrix) == 0:
        return 0.0
    order = np.lexsort((matrix[:, 1], matrix[:, 0]))
    matrix = matrix[order]
    y_values = np.unique(matrix[:, 0])
    area = 0.0
    running_min_z = float("inf")
    cursor = 0
    for index, y_value in enumerate(y_values):
        while cursor < len(matrix) and matrix[cursor, 0] <= y_value + 1e-15:
            running_min_z = min(running_min_z, float(matrix[cursor, 1]))
            cursor += 1
        next_y = y_values[index + 1] if index + 1 < len(y_values) else ref[0]
        width = float(next_y - y_value)
        if width <= 0:
            continue
        height = float(ref[1] - running_min_z)
        if height > 0:
            area += width * height
    return float(area)


def _pareto_mask_min(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    less_equal = np.all(matrix[:, None, :] <= matrix[None, :, :], axis=2)
    strictly_less = np.any(matrix[:, None, :] < matrix[None, :, :], axis=2)
    dominated = np.any(less_equal & strictly_less, axis=0)
    return ~dominated


def study_reference_min(
    complete_study_values: np.ndarray,
    margin_fraction: float,
    zero_margin_epsilon: float = 1e-9,
) -> np.ndarray:
    values = np.asarray(complete_study_values, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or len(values) == 0:
        raise ValueError("study reference requires a non-empty n-by-3 matrix")
    if not np.isfinite(values).all():
        raise ValueError("study objectives contain non-finite values")
    if margin_fraction < 0:
        raise ValueError("reference margin must be non-negative")
    low = values.min(axis=0)
    high = values.max(axis=0)
    if margin_fraction == 0:
        return high + float(zero_margin_epsilon)
    return high + float(margin_fraction) * (high - low)


def hvr_at_prefixes(
    trace: pd.DataFrame,
    complete_study_grid: pd.DataFrame,
    objectives: Sequence[str],
    margin_fraction: float,
    prefixes: Sequence[int],
    zero_margin_epsilon: float = 1e-9,
) -> dict[int, float]:
    if len(objectives) != 3:
        raise ValueError("exact sensitivity implementation expects three objectives")
    grid = complete_study_grid[list(objectives)].astype(float).to_numpy()
    reference, grid_hv = prepare_study_hypervolume(
        grid, margin_fraction, zero_margin_epsilon
    )
    return hvr_at_prefixes_precomputed(trace, objectives, reference, grid_hv, prefixes)


def prepare_study_hypervolume(
    complete_study_values: np.ndarray,
    margin_fraction: float,
    zero_margin_epsilon: float = 1e-9,
) -> tuple[np.ndarray, float]:
    grid = np.asarray(complete_study_values, dtype=float)
    reference = study_reference_min(grid, margin_fraction, zero_margin_epsilon)
    grid_hv = hypervolume_min_3d(grid, reference)
    if grid_hv <= 0:
        raise ValueError("complete study grid has zero hypervolume")
    return reference, grid_hv


def hvr_at_prefixes_precomputed(
    trace: pd.DataFrame,
    objectives: Sequence[str],
    reference: np.ndarray,
    grid_hv: float,
    prefixes: Sequence[int],
) -> dict[int, float]:
    if len(objectives) != 3:
        raise ValueError("exact sensitivity implementation expects three objectives")
    if grid_hv <= 0 or not np.isfinite(grid_hv):
        raise ValueError("precomputed study hypervolume must be finite and positive")
    observed = trace.sort_values("eval_id")[list(objectives)].astype(float).to_numpy()
    result: dict[int, float] = {}
    for prefix in prefixes:
        if prefix <= 0 or prefix > len(observed):
            raise ValueError(f"invalid trace prefix: {prefix}")
        result[int(prefix)] = hypervolume_min_3d(observed[:prefix], reference) / grid_hv
    return result


def normalized_auc(values_by_prefix: dict[int, float]) -> float:
    if len(values_by_prefix) < 2:
        raise ValueError("normalized AUC requires at least two prefixes")
    x = np.asarray(sorted(values_by_prefix), dtype=float)
    y = np.asarray([values_by_prefix[int(value)] for value in x], dtype=float)
    if not np.array_equal(x, np.arange(int(x[0]), int(x[-1]) + 1, dtype=float)):
        raise ValueError("normalized AUC prefixes must be contiguous integers")
    return float(np.trapz(y, x) / (x[-1] - x[0]))
