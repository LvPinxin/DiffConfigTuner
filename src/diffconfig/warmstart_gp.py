from __future__ import annotations

import pandas as pd


def select_anchor_configs(source_df: pd.DataFrame, k: int, clip_threshold: float = 0.0) -> pd.DataFrame:
    valid = source_df[source_df["clip_score"].astype(float) >= clip_threshold].copy()
    if "status" in valid.columns:
        valid = valid[valid["status"].astype(str).eq("ok")]
    valid = valid.sort_values(["latency_ms", "peak_vram_gb", "clip_score"], ascending=[True, True, False])
    return valid.head(k).copy()


def sample_warm_start(source_df: pd.DataFrame, k: int, seed: int = 42, clip_threshold: float = 0.0) -> pd.DataFrame:
    valid = source_df[source_df["clip_score"].astype(float) >= clip_threshold].copy()
    if "status" in valid.columns:
        valid = valid[valid["status"].astype(str).eq("ok")]
    if len(valid) <= k:
        return valid
    return valid.sample(n=k, random_state=seed).reset_index(drop=True)
