from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffconfig.config_space import ConfigSpace
from diffconfig.storage import RESULT_COLUMNS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--search-space", default="configs/search_space.yaml")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    frames = []
    for raw in args.inputs:
        path = Path(raw)
        if not path.exists() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
        frames.append(pd.read_csv(path))
    df = pd.concat(frames, ignore_index=True)
    if "config_key" not in df.columns:
        raise ValueError("all shard CSVs must contain config_key")
    duplicates = df.loc[df["config_key"].duplicated(), "config_key"].astype(str).tolist()
    if duplicates:
        raise ValueError(f"duplicate config_key values across shards: {duplicates[:10]}")

    space = ConfigSpace.from_yaml(args.search_space)
    expected = [cfg.key for cfg in space.all_configs()]
    expected_set = set(expected)
    actual_set = set(df["config_key"].astype(str))
    missing = sorted(expected_set - actual_set)
    extra = sorted(actual_set - expected_set)
    if missing or extra:
        raise ValueError(
            f"shard coverage mismatch: missing={missing[:10]} ({len(missing)} total), "
            f"extra={extra[:10]} ({len(extra)} total)"
        )

    order = {key: i for i, key in enumerate(expected)}
    out = df.copy()
    out["__order"] = out["config_key"].astype(str).map(order)
    out = out.sort_values("__order").drop(columns=["__order"]).reset_index(drop=True)
    out["eval_id"] = range(len(out))
    missing_columns = [col for col in RESULT_COLUMNS if col not in out.columns]
    if missing_columns:
        raise ValueError(f"merged grid is missing columns: {missing_columns}")
    ordered_columns = [col for col in RESULT_COLUMNS if col in out.columns]
    extra_columns = [col for col in out.columns if col not in ordered_columns]
    out = out[ordered_columns + extra_columns]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False)
    print(f"merged {len(out)} rows into {output}")


if __name__ == "__main__":
    main()
