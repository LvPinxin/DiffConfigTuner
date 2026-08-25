from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cmmd_distance(
    x: np.ndarray,
    y: np.ndarray,
    sigma: float = 10.0,
    scale: float = 1000.0,
) -> float:
    """Official CMMD biased/minimum-variance RBF MMD estimator."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("x and y must be 2D arrays with the same feature width")
    if len(x) == 0 or len(y) == 0:
        raise ValueError("x and y must be non-empty")
    gamma = 1.0 / (2.0 * sigma**2)

    def kernel(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        left_sq = np.sum(left * left, axis=1, keepdims=True)
        right_sq = np.sum(right * right, axis=1, keepdims=True).T
        distances = np.maximum(left_sq + right_sq - 2.0 * left @ right.T, 0.0)
        return np.exp(-gamma * distances)

    return float(scale * (kernel(x, x).mean() + kernel(y, y).mean() - 2.0 * kernel(x, y).mean()))


def bootstrap_correlation_ci(
    x: np.ndarray,
    y: np.ndarray,
    method: str = "spearman",
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) != len(y) or len(x) < 3:
        raise ValueError("correlation bootstrap requires equally sized arrays with at least 3 rows")
    correlation = stats.spearmanr if method == "spearman" else stats.pearsonr
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_bootstrap):
        indices = rng.integers(0, len(x), size=len(x))
        if np.unique(x[indices]).size < 2 or np.unique(y[indices]).size < 2:
            continue
        values.append(float(correlation(x[indices], y[indices]).statistic))
    if not values:
        return float("nan"), float("nan")
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def correlation_table(
    data: pd.DataFrame,
    predictors: list[str],
    targets: list[str],
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> pd.DataFrame:
    rows = []
    for predictor in predictors:
        for target in targets:
            subset = data[[predictor, target]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(subset) < 3 or subset[predictor].nunique() < 2 or subset[target].nunique() < 2:
                continue
            x = subset[predictor].to_numpy(dtype=float)
            y = subset[target].to_numpy(dtype=float)
            pearson = stats.pearsonr(x, y)
            spearman = stats.spearmanr(x, y)
            low, high = bootstrap_correlation_ci(
                x,
                y,
                method="spearman",
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            rows.append(
                {
                    "predictor": predictor,
                    "target": target,
                    "n": len(subset),
                    "pearson_r": float(pearson.statistic),
                    "pearson_p": float(pearson.pvalue),
                    "spearman_rho": float(spearman.statistic),
                    "spearman_p": float(spearman.pvalue),
                    "spearman_ci95_low": low,
                    "spearman_ci95_high": high,
                }
            )
    return pd.DataFrame(rows)
