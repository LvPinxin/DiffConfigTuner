import math

import pandas as pd

from diffconfig.primary_metrics import evaluate_trace_post_hoc, pareto_min


OBJECTIVES = ("latency_ms", "peak_vram_gb", "lpips_score")


def make_grid() -> pd.DataFrame:
    rows = []
    for index in range(12):
        rows.append(
            {
                "eval_id": index,
                "config_key": f"cfg-{index:02d}",
                "latency_ms": 80.0 + 7.0 * index,
                "peak_vram_gb": 10.0 - 0.35 * index,
                "lpips_score": 0.04 + 0.012 * abs(index - 5),
                "status": "ok",
            }
        )
    return pd.DataFrame(rows)


def test_post_hoc_metrics_use_complete_study_grid():
    grid = make_grid()
    trace = grid.iloc[[0, 2, 4, 6, 8, 10]].copy()
    trace["eval_id"] = range(len(trace))
    result = evaluate_trace_post_hoc(trace, grid, OBJECTIVES)

    assert result.metrics["n_evals"] == 6
    assert result.metrics["n_unique_evals"] == 6
    assert 0.0 < result.metrics["result_hv"] <= result.metrics["grid_hv"]
    assert 0.0 < result.curve["hvr"].iloc[-1] <= 1.0
    assert result.curve["hvr"].is_monotonic_increasing
    assert math.isnan(result.metrics["hvr_at_20"])
    assert math.isfinite(result.metrics["igd_at_50"])
    assert 0.0 <= result.metrics["normalized_hvr_auc_1_to_50"] <= 1.0
    assert math.isnan(result.metrics["normalized_hvr_auc_21_to_50"])


def test_pareto_min_removes_dominated_rows():
    frame = pd.DataFrame(
        [
            {"config_key": "a", "latency_ms": 1.0, "peak_vram_gb": 2.0, "lpips_score": 3.0},
            {"config_key": "b", "latency_ms": 2.0, "peak_vram_gb": 3.0, "lpips_score": 4.0},
            {"config_key": "c", "latency_ms": 3.0, "peak_vram_gb": 1.0, "lpips_score": 2.0},
        ]
    )
    pareto = pareto_min(frame, OBJECTIVES)
    assert set(pareto["config_key"]) == {"a", "c"}
