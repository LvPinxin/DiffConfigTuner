from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from diffconfig.acquisition_reference import post_hoc_evaluation_reference_max


@dataclass(frozen=True)
class PostHocEvaluation:
    metrics: dict[str, float | int]
    curve: pd.DataFrame
    pareto: pd.DataFrame
    grid_pareto: pd.DataFrame
    evaluation_reference_max: np.ndarray


def pareto_min(frame: pd.DataFrame, objectives: Sequence[str]) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    values = frame[list(objectives)].astype(float).to_numpy()
    keep = pareto_mask_min(values)
    return frame.loc[keep].sort_values(list(objectives)).reset_index(drop=True)


def pareto_mask_min(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    keep = np.ones(len(matrix), dtype=bool)
    for index in range(len(matrix)):
        dominates = np.all(matrix <= matrix[index], axis=1) & np.any(matrix < matrix[index], axis=1)
        if np.any(dominates):
            keep[index] = False
    return keep


def hypervolume_min(
    frame: pd.DataFrame,
    objectives: Sequence[str],
    reference_max: np.ndarray,
) -> float:
    if frame.empty:
        return 0.0
    points = -frame[list(objectives)].astype(float).to_numpy()
    return hypervolume_max(points, reference_max)


def hypervolume_max(points: np.ndarray, reference_max: np.ndarray) -> float:
    import torch
    from botorch.utils.multi_objective.hypervolume import Hypervolume

    matrix = np.asarray(points, dtype=float)
    reference = np.asarray(reference_max, dtype=float)
    if matrix.size == 0:
        return 0.0
    matrix = matrix[pareto_mask_max(matrix)]
    matrix = matrix[np.all(matrix > reference, axis=1)]
    if matrix.size == 0:
        return 0.0
    calculator = Hypervolume(ref_point=torch.tensor(reference, dtype=torch.double))
    return float(calculator.compute(torch.tensor(matrix, dtype=torch.double)))


def pareto_mask_max(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    keep = np.ones(len(matrix), dtype=bool)
    for index in range(len(matrix)):
        dominates = np.all(matrix >= matrix[index], axis=1) & np.any(matrix > matrix[index], axis=1)
        if np.any(dominates):
            keep[index] = False
    return keep


def evaluate_trace_post_hoc(
    trace: pd.DataFrame,
    complete_study_grid: pd.DataFrame,
    objectives: Sequence[str],
    epsilon: float = 1e-9,
) -> PostHocEvaluation:
    _validate_objectives(trace, objectives, "trace")
    _validate_objectives(complete_study_grid, objectives, "complete study grid")
    grid = _feasible(complete_study_grid, objectives)
    observed = _feasible(trace, objectives)
    reference = post_hoc_evaluation_reference_max(grid[list(objectives)].to_numpy(), epsilon)
    grid_pareto = pareto_min(grid, objectives)
    grid_hv = hypervolume_min(grid_pareto, objectives, reference)
    curve_rows = []
    ordered = trace.sort_values("eval_id").reset_index(drop=True)
    for count in range(1, len(ordered) + 1):
        prefix = _feasible(ordered.iloc[:count], objectives)
        prefix_pareto = pareto_min(prefix, objectives)
        hypervolume = hypervolume_min(prefix_pareto, objectives, reference)
        curve_rows.append(
            {
                "n_evals": count,
                "hypervolume": hypervolume,
                "hvr": hypervolume / grid_hv if grid_hv > 0 else 0.0,
            }
        )
    curve = pd.DataFrame(curve_rows)
    result_pareto = pareto_min(observed, objectives)
    result_hv = hypervolume_min(result_pareto, objectives, reference)
    hvr_at_20 = _curve_value(curve, 20)
    hvr_at_50 = _curve_value(curve, 50)
    metrics: dict[str, float | int] = {
        "n_evals": int(len(trace)),
        "n_unique_evals": int(trace["config_key"].astype(str).nunique()),
        "n_pareto": int(len(result_pareto)),
        "grid_pareto_size": int(len(grid_pareto)),
        "grid_hv": grid_hv,
        "result_hv": result_hv,
        "hvr_at_20": hvr_at_20,
        "hvr_at_50": hvr_at_50,
        "igd_at_50": igd_with_study_normalization(result_pareto, grid_pareto, grid, objectives),
        "normalized_hvr_auc_1_to_50": normalized_hvr_auc(curve),
        "normalized_hvr_auc_21_to_50": normalized_hvr_auc_window(curve, 21, 50),
    }
    return PostHocEvaluation(metrics, curve, result_pareto, grid_pareto, reference)


def igd_with_study_normalization(
    approximation: pd.DataFrame,
    reference_front: pd.DataFrame,
    complete_study_grid: pd.DataFrame,
    objectives: Sequence[str],
) -> float:
    if approximation.empty or reference_front.empty:
        return float("inf")
    study = complete_study_grid[list(objectives)].astype(float).to_numpy()
    low = study.min(axis=0)
    high = study.max(axis=0)
    width = np.where(high > low, high - low, 1.0)
    approx = (approximation[list(objectives)].astype(float).to_numpy() - low) / width
    reference = (reference_front[list(objectives)].astype(float).to_numpy() - low) / width
    distances = [np.linalg.norm(approx - point, axis=1).min() for point in reference]
    return float(np.mean(distances))


def normalized_hvr_auc(curve: pd.DataFrame) -> float:
    if len(curve) < 2:
        return float(curve["hvr"].iloc[0]) if len(curve) else 0.0
    x = curve["n_evals"].to_numpy(dtype=float)
    y = curve["hvr"].to_numpy(dtype=float)
    return float(np.trapz(y, x) / (x[-1] - x[0]))


def normalized_hvr_auc_window(curve: pd.DataFrame, start: int, end: int) -> float:
    if start >= end:
        raise ValueError("AUC window start must be smaller than end")
    window = curve[curve["n_evals"].between(start, end)].sort_values("n_evals")
    expected = list(range(start, end + 1))
    if window["n_evals"].astype(int).tolist() != expected:
        return float("nan")
    x = window["n_evals"].to_numpy(dtype=float)
    y = window["hvr"].to_numpy(dtype=float)
    return float(np.trapz(y, x) / (end - start))


def _curve_value(curve: pd.DataFrame, count: int) -> float:
    row = curve[curve["n_evals"].eq(count)]
    return float(row["hvr"].iloc[0]) if not row.empty else float("nan")


def _feasible(frame: pd.DataFrame, objectives: Sequence[str]) -> pd.DataFrame:
    result = frame.copy()
    if "status" in result:
        result = result[result["status"].fillna("ok").astype(str).str.lower().eq("ok")]
    for objective in objectives:
        values = pd.to_numeric(result[objective], errors="coerce")
        result = result[np.isfinite(values)]
    return result.copy()


def _validate_objectives(frame: pd.DataFrame, objectives: Sequence[str], label: str) -> None:
    missing = [objective for objective in objectives if objective not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing objective columns: {missing}")
