from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


FACTORIAL_CELLS = (
    "random_source_random",
    "random_source_qehvi",
    "hybrid_source_random",
    "ca_hapt",
)


def paired_cell_matrix(
    frame: pd.DataFrame,
    *,
    direction: str,
    metric: str,
    seed_column: str = "seed",
    cell_column: str = "arm",
) -> pd.DataFrame:
    subset = frame.loc[frame["direction"].eq(direction), [seed_column, cell_column, metric]]
    if subset.duplicated([seed_column, cell_column]).any():
        raise ValueError("factorial input contains duplicate seed-cell observations")
    wide = subset.pivot(index=seed_column, columns=cell_column, values=metric).sort_index()
    missing = [cell for cell in FACTORIAL_CELLS if cell not in wide.columns]
    if missing:
        raise ValueError(f"factorial input is missing cells: {missing}")
    wide = wide.loc[:, list(FACTORIAL_CELLS)]
    if wide.isna().any().any():
        raise ValueError("factorial input is not seed-matched across all four cells")
    return wide


def factorial_contrast_vectors(
    cells: pd.DataFrame | Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    values = {cell: _as_vector(cells[cell]) for cell in FACTORIAL_CELLS}
    lengths = {len(vector) for vector in values.values()}
    if len(lengths) != 1 or not lengths or next(iter(lengths)) == 0:
        raise ValueError("factorial cell vectors must be non-empty and equally sized")

    rr = values["random_source_random"]
    rq = values["random_source_qehvi"]
    hr = values["hybrid_source_random"]
    hq = values["ca_hapt"]
    return {
        "anchor_marginal_main_effect": 0.5 * ((hr + hq) - (rr + rq)),
        "continuation_marginal_main_effect": 0.5 * ((rq + hq) - (rr + hr)),
        "anchor_by_continuation_interaction": hq - hr - rq + rr,
        "anchor_simple_effect_given_qehvi": hq - rq,
        "anchor_simple_effect_given_random": hr - rr,
        "continuation_simple_effect_given_hybrid": hq - hr,
        "continuation_simple_effect_given_random": rq - rr,
    }


def _as_vector(values: object) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    if vector.ndim != 1 or not np.isfinite(vector).all():
        raise ValueError("factorial cell values must be finite one-dimensional vectors")
    return vector
