from __future__ import annotations

import numpy as np
import pandas as pd


DEFAULT_STRATA = ("low_clip", "mid_clip", "high_clip")


def select_lpips_distribution_candidates(
    grid: pd.DataFrame,
    n_configs: int = 30,
    n_strata: int = 10,
) -> pd.DataFrame:
    """Select deterministic, configuration-diverse LPIPS strata.

    The selected rows span the observed LPIPS range while avoiding a sample
    made entirely of near-identical inference configurations. This is intended
    for an expensive external-validity audit, not optimizer training.
    """
    if n_configs < n_strata or n_configs % n_strata:
        raise ValueError("n_configs must be a positive multiple of n_strata")
    required = {
        "config_key",
        "num_steps",
        "cfg_scale",
        "scheduler",
        "dtype",
        "attn_impl",
        "lpips_score",
        "latency_ms",
        "peak_vram_gb",
    }
    missing = sorted(required - set(grid.columns))
    if missing:
        raise ValueError(f"grid is missing required columns: {missing}")

    df = grid.copy()
    if "status" in df.columns:
        df = df[df["status"].astype(str).str.lower().eq("ok")]
    lpips = pd.to_numeric(df["lpips_score"], errors="coerce")
    df = df[np.isfinite(lpips)].copy()
    if len(df) < n_configs:
        raise ValueError(f"need at least {n_configs} valid rows, found {len(df)}")

    df = df.sort_values(["lpips_score", "config_key"]).reset_index(drop=True)
    df["selection_stratum"] = pd.qcut(
        df["lpips_score"].rank(method="first"),
        q=n_strata,
        labels=False,
    ).astype(int)
    per_stratum = n_configs // n_strata
    selected = []
    for stratum, part in df.groupby("selection_stratum", sort=True):
        indices = _maxmin_config_indices(part.reset_index(drop=True), per_stratum)
        chosen = part.reset_index(drop=True).iloc[indices].copy()
        chosen["selection_rank_in_stratum"] = np.arange(len(chosen), dtype=int)
        chosen["stratum_lpips_min"] = float(part["lpips_score"].min())
        chosen["stratum_lpips_max"] = float(part["lpips_score"].max())
        selected.append(chosen)

    out = pd.concat(selected, ignore_index=True)
    out["config_id"] = out["config_key"].astype(str)
    out["selection_method"] = "lpips_decile_config_maxmin"
    leading = [
        "selection_stratum",
        "selection_rank_in_stratum",
        "selection_method",
        "config_id",
    ]
    middle = [column for column in out.columns if column not in leading]
    return out[leading + middle].sort_values(
        ["selection_stratum", "selection_rank_in_stratum"]
    ).reset_index(drop=True)


def _maxmin_config_indices(part: pd.DataFrame, count: int) -> list[int]:
    if count >= len(part):
        return list(range(len(part)))

    numeric = []
    for column in ("num_steps", "cfg_scale"):
        values = pd.to_numeric(part[column], errors="raise").to_numpy(dtype=float)
        width = float(values.max() - values.min())
        numeric.append((values - values.min()) / width if width else np.zeros_like(values))
    categorical = pd.get_dummies(
        part[["scheduler", "dtype", "attn_impl"]].astype(str),
        dtype=float,
    ).to_numpy(dtype=float)
    encoded = np.column_stack([*numeric, categorical])

    median_lpips = float(pd.to_numeric(part["lpips_score"]).median())
    start = min(
        range(len(part)),
        key=lambda idx: (
            abs(float(part.iloc[idx]["lpips_score"]) - median_lpips),
            str(part.iloc[idx]["config_key"]),
        ),
    )
    chosen = [start]
    while len(chosen) < count:
        candidates = []
        for idx in range(len(part)):
            if idx in chosen:
                continue
            distance = min(float(np.linalg.norm(encoded[idx] - encoded[pick])) for pick in chosen)
            candidates.append((distance, str(part.iloc[idx]["config_key"]), idx))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        chosen.append(candidates[0][2])
    return chosen


def select_clip_fid_candidates(
    grid: pd.DataFrame,
    n_per_stratum: int = 4,
    strata: tuple[str, ...] = DEFAULT_STRATA,
) -> pd.DataFrame:
    """Select representative Grid configs for CLIP-FID rank validation.

    The proposal uses CLIP score as the online quality proxy and FID as an
    offline validation metric. This helper picks deterministic high/mid/low
    CLIP representatives from successful Grid rows so the expensive FID step is
    reproducible.
    """
    if n_per_stratum < 1:
        raise ValueError("n_per_stratum must be >= 1")
    required = {"clip_score", "latency_ms", "peak_vram_gb"}
    missing = sorted(required - set(grid.columns))
    if missing:
        raise ValueError(f"grid is missing required columns: {missing}")

    df = grid.copy()
    if "status" in df.columns:
        df = df[df["status"].astype(str).str.lower().eq("ok")]
    df = df[np.isfinite(df["clip_score"].astype(float))]
    df = df.sort_values(["clip_score", "latency_ms", "peak_vram_gb"], ascending=[True, True, True])
    if df.empty:
        return pd.DataFrame(columns=["selection_group", "selection_index"])

    indexed = df.reset_index(drop=True)
    parts = [indexed.iloc[idxs].copy() for idxs in np.array_split(np.arange(len(indexed)), len(strata))]
    rows = []
    for group, part in zip(strata, parts):
        if part.empty:
            continue
        take = min(n_per_stratum, len(part))
        positions = np.linspace(0, len(part) - 1, num=take, dtype=int)
        for rank, pos in enumerate(dict.fromkeys(int(x) for x in positions)):
            row = part.iloc[pos].to_dict()
            row["selection_group"] = group
            row["selection_index"] = rank
            row["config_id"] = row.get("config_key", "")
            row["fid_image_dir"] = ""
            row["reference_dir"] = ""
            row["fid"] = ""
            rows.append(row)

    out = pd.DataFrame(rows)
    leading = ["selection_group", "selection_index", "config_id"]
    trailing = ["fid_image_dir", "reference_dir", "fid"]
    middle = [c for c in out.columns if c not in set(leading + trailing)]
    return out[leading + middle + trailing].reset_index(drop=True)
