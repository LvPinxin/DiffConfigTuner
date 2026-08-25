from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import yaml

from diffconfig.config_space import ConfigSpace, InferenceConfig
from diffconfig.mixed_design import DesignDiagnostics
from diffconfig.observation_cost_ledger import ObservationCostLedger


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.is_absolute():
        source = PROJECT_ROOT / source
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{source} must contain a YAML mapping")
    return data


def verify_protocol_checksums() -> None:
    result = subprocess.run(
        ["sha256sum", "-c", "protocols/protocol_checksums.txt", "--quiet"],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stdout + result.stderr).strip()
        raise RuntimeError(f"frozen protocol checksum verification failed: {detail}")


def load_study_context(
    protocol: Mapping[str, Any], context_id: str
) -> tuple[pd.DataFrame, ConfigSpace, list[InferenceConfig]]:
    context = protocol["contexts"][context_id]
    grid_path = PROJECT_ROOT / context["grid"]
    space_path = PROJECT_ROOT / context["search_space"]
    grid = pd.read_csv(grid_path)
    space = ConfigSpace.from_yaml(space_path)
    grid_keys = set(grid["config_key"].astype(str))
    configs = [config for config in space.all_configs() if config.key in grid_keys]
    config_keys = {config.key for config in configs}
    if config_keys != grid_keys:
        missing = sorted(grid_keys - config_keys)[:5]
        extra = sorted(config_keys - grid_keys)[:5]
        raise ValueError(f"study space mismatch for {context_id}: missing={missing}, extra={extra}")
    expected = int(protocol["candidate_space"]["expected_keys_per_context"])
    if len(configs) != expected:
        raise ValueError(f"{context_id} contains {len(configs)} study keys; expected {expected}")
    return grid, space, sorted(configs, key=lambda item: item.key)


def append_post_hoc_grid_accesses(
    ledger: ObservationCostLedger,
    grid: pd.DataFrame,
    objectives: Sequence[str],
    visible_observation_count: int,
) -> None:
    ordered = grid.sort_values("config_key")
    for row in ordered.to_dict(orient="records"):
        ledger.append(
            event_type="post_hoc_scoring",
            phase="scoring",
            configuration_key=str(row["config_key"]),
            proposal_source="complete_frozen_study_grid",
            selection_visible=False,
            target_feedback_counted=False,
            post_hoc_access=True,
            source_history_access=False,
            recovery_event=False,
            duplicate=False,
            visible_observation_count_before=visible_observation_count,
            visible_observation_count_after=visible_observation_count,
            objective_values={name: float(row[name]) for name in objectives},
        )


def write_optimizer_artifacts(
    run_directory: Path,
    trace: pd.DataFrame,
    curve: pd.DataFrame,
    pareto: pd.DataFrame,
    grid_pareto: pd.DataFrame,
    metrics: Mapping[str, Any],
    ledger: ObservationCostLedger,
    recovery: Sequence[Mapping[str, Any]],
    initial_design: Sequence[InferenceConfig],
    diagnostics: DesignDiagnostics,
    protocol_path: Path,
    metadata: Mapping[str, Any],
    initial_filename: str = "initial_design.csv",
) -> None:
    run_directory.mkdir(parents=True, exist_ok=False)
    trace.to_csv(run_directory / "trace.csv", index=False)
    curve.to_csv(run_directory / "hv_curve.csv", index=False)
    pareto.to_csv(run_directory / "pareto.csv", index=False)
    grid_pareto.to_csv(run_directory / "grid_pareto.csv", index=False)
    pd.DataFrame([config.to_dict() | {"config_key": config.key} for config in initial_design]).to_csv(
        run_directory / initial_filename, index=False
    )
    (run_directory / "metrics.json").write_text(
        json.dumps(_json_ready(dict(metrics)), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (run_directory / "recovery.jsonl").write_text(
        "".join(json.dumps(_json_ready(dict(row)), sort_keys=True) + "\n" for row in recovery),
        encoding="utf-8",
    )
    (run_directory / "design_diagnostics.json").write_text(
        json.dumps(_json_ready(asdict(diagnostics)), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (run_directory / "run_metadata.json").write_text(
        json.dumps(_json_ready(dict(metadata)), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    ledger.write_jsonl(run_directory / "ledger.jsonl")
    shutil.copy2(protocol_path, run_directory / "protocol_snapshot.yaml")
    write_checksums(run_directory)


def write_checksums(directory: Path) -> None:
    files = sorted(path for path in directory.iterdir() if path.is_file() and path.name != "checksums.txt")
    lines = [f"{sha256(path)}  {path.name}" for path in files]
    (directory / "checksums.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_run_checksums(directory: Path) -> None:
    result = subprocess.run(
        ["sha256sum", "-c", "checksums.txt", "--quiet"],
        cwd=directory,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stdout + result.stderr).strip()
        raise RuntimeError(f"run checksum verification failed in {directory}: {detail}")


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if hasattr(value, "item"):
        return _json_ready(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
