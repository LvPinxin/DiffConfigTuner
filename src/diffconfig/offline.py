from __future__ import annotations

from typing import Iterable

import pandas as pd

from diffconfig.config_space import InferenceConfig, config_key


NON_SEARCHABLE_STATUSES = {"unsupported", "missing"}


class OfflineGridEvaluator:
    def __init__(self, grid_df: pd.DataFrame) -> None:
        self.grid_df = grid_df.copy()
        if "config_key" not in self.grid_df.columns:
            self.grid_df["config_key"] = self.grid_df.apply(lambda r: config_key(r.to_dict()), axis=1)
        self._by_key = {str(row["config_key"]): row.to_dict() for _, row in self.grid_df.iterrows()}

    def evaluate(self, cfg: InferenceConfig) -> dict:
        key = config_key(cfg)
        if key not in self._by_key:
            return {
                "latency_ms": float("inf"),
                "latency_std_ms": float("inf"),
                "peak_vram_gb": float("inf"),
                "clip_score": 0.0,
                "lpips_score": float("inf"),
                "status": "missing",
                "error_type": "MissingConfig",
                "error_message": f"{key} not found in grid",
            }
        row = dict(self._by_key[key])
        out = {
            "latency_ms": float(row.get("latency_ms", float("inf"))),
            "latency_std_ms": float(row.get("latency_std_ms", 0.0)),
            "peak_vram_gb": float(row.get("peak_vram_gb", row.get("peak_mem_gb", float("inf")))),
            "clip_score": float(row.get("clip_score", 0.0)),
            "status": str(row.get("status", "ok")),
            "error_type": str(row.get("error_type", "")),
            "error_message": str(row.get("error_message", "")),
        }
        for name in ("lpips_score", "pick_score", "clip_iqa_score"):
            if name in row and pd.notna(row[name]):
                out[name] = float(row[name])
        for name in ("v2_metrics", "prompt_limit", "reference_dir"):
            if name in row and pd.notna(row[name]):
                out[name] = row[name]
        return out


def searchable_config_keys(grid_df: pd.DataFrame) -> set[str]:
    """Return configs that belong to the deterministic legal search space."""
    df = grid_df.copy()
    if "config_key" not in df.columns:
        df["config_key"] = df.apply(lambda r: config_key(r.to_dict()), axis=1)
    if "status" not in df.columns:
        return set(df["config_key"].dropna().astype(str))
    status = df["status"].fillna("ok").astype(str).str.lower()
    searchable = df.loc[~status.isin(NON_SEARCHABLE_STATUSES), "config_key"]
    return set(searchable.dropna().astype(str))


def records_to_df(configs: Iterable[InferenceConfig], metrics: Iterable[dict]) -> pd.DataFrame:
    rows = []
    for i, (cfg, met) in enumerate(zip(configs, metrics)):
        rows.append({"eval_id": i, "config_key": cfg.key, **cfg.to_dict(), **met})
    columns = [
        "eval_id",
        "config_key",
        "num_steps",
        "cfg_scale",
        "scheduler",
        "dtype",
        "attn_impl",
        "latency_ms",
        "latency_std_ms",
        "peak_vram_gb",
        "clip_score",
        "status",
        "error_type",
        "error_message",
    ]
    return pd.DataFrame(rows, columns=columns if not rows else None)
