from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from diffconfig.config_space import InferenceConfig, config_key


RESULT_COLUMNS = [
    "eval_id",
    "config_key",
    "num_steps",
    "cfg_scale",
    "scheduler",
    "dtype",
    "attn_impl",
    "image_size",
    "latency_ms",
    "latency_std_ms",
    "peak_vram_gb",
    "clip_score",
    "lpips_score",
    "pick_score",
    "clip_iqa_score",
    "status",
    "error_type",
    "error_message",
]


class CsvTrialStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            pd.DataFrame(columns=RESULT_COLUMNS).to_csv(self.path, index=False)

    def load(self) -> pd.DataFrame:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return pd.DataFrame(columns=RESULT_COLUMNS)
        return pd.read_csv(self.path)

    def completed_keys(self) -> set[str]:
        df = self.load()
        if "config_key" not in df.columns:
            return set()
        return set(df["config_key"].dropna().astype(str))

    def append(self, cfg: InferenceConfig, metrics: dict[str, Any]) -> None:
        df = self.load()
        columns = list(dict.fromkeys(RESULT_COLUMNS + list(metrics.keys())))
        for col in columns:
            if col not in df.columns:
                df[col] = None
        row = {col: None for col in columns}
        row.update(cfg.to_dict())
        row.update(metrics)
        row["config_key"] = config_key(cfg)
        row["eval_id"] = int(len(df))
        out = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        out.to_csv(self.path, index=False)


def load_grid(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "config_key" not in df.columns:
        df["config_key"] = df.apply(lambda r: config_key(r.to_dict()), axis=1)
    return df
