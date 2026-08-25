from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from jsonschema import Draft202012Validator

from diffconfig.capability_contract import matched_capability_rules
from diffconfig.config_space import HardwareCapability, InferenceConfig, ModelCapability


MEASUREMENT_STATUSES = {
    "not_attempted",
    "ok",
    "unsupported",
    "oom",
    "error",
    "missing",
}
OBJECTIVE_COLUMNS = ("latency_ms", "peak_vram_gb", "lpips_score")


@dataclass(frozen=True)
class CapabilityContractRecordV2:
    schema_version: int
    context_id: str
    configuration_key: str
    raw_configuration: dict[str, Any]
    matched_capability_rules: list[str]
    primary_exclusion_rule: str | None
    capability_legal: bool
    study_candidate: bool
    study_selection_basis: str
    study_exclusion_reason: str | None
    evidence_record_available: bool
    measurement_attempted: bool
    measurement_status: str
    execution_failure_type: str | None
    execution_failure_message: str | None
    objective_complete: bool
    offline_replay_eligible: bool
    observed_objectives: dict[str, float] | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_contract_records_v2(
    context_id: str,
    raw_configs: Iterable[InferenceConfig],
    model: ModelCapability,
    hardware: HardwareCapability,
    declared_study_keys: set[str],
    execution_grid: pd.DataFrame | None = None,
) -> list[CapabilityContractRecordV2]:
    rows_by_key: dict[str, dict[str, Any]] = {}
    if execution_grid is not None:
        rows_by_key = {
            str(row["config_key"]): row.to_dict()
            for _, row in execution_grid.iterrows()
        }

    records = []
    for config in sorted(raw_configs, key=lambda item: item.key):
        rules = matched_capability_rules(config, model, hardware)
        capability_legal = not rules
        study_candidate = capability_legal and config.key in declared_study_keys
        row = rows_by_key.get(config.key)
        status = _measurement_status(row, rules)
        objectives = _finite_objectives(row) if status == "ok" else None
        objective_complete = objectives is not None
        records.append(
            CapabilityContractRecordV2(
                schema_version=2,
                context_id=context_id,
                configuration_key=config.key,
                raw_configuration={**config.to_dict(), "image_size": config.image_size},
                matched_capability_rules=rules,
                primary_exclusion_rule=rules[0] if rules else None,
                capability_legal=capability_legal,
                study_candidate=study_candidate,
                study_selection_basis="declared_configuration_key_set_without_objective_values",
                study_exclusion_reason=_study_exclusion_reason(
                    capability_legal, config.key in declared_study_keys
                ),
                evidence_record_available=row is not None,
                measurement_attempted=status in {"ok", "oom", "error"},
                measurement_status=status,
                execution_failure_type=_optional_string(row, "error_type"),
                execution_failure_message=_optional_string(row, "error_message"),
                objective_complete=objective_complete,
                offline_replay_eligible=study_candidate and status == "ok" and objective_complete,
                observed_objectives=objectives,
            )
        )
    return records


def validate_contract_records_v2(
    records: Iterable[CapabilityContractRecordV2],
    schema_path: str | Path,
) -> None:
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    for record in records:
        validator.validate(record.to_dict())
        if record.study_candidate and not record.capability_legal:
            raise ValueError("study candidate is not capability-legal")
        if record.offline_replay_eligible and not record.study_candidate:
            raise ValueError("replay-eligible record is outside the study-candidate set")
        if record.offline_replay_eligible and (
            record.measurement_status != "ok" or not record.objective_complete
        ):
            raise ValueError("replay eligibility requires a complete successful observation")
        if record.objective_complete != (record.observed_objectives is not None):
            raise ValueError("objective completeness and observed objectives disagree")


def write_contract_jsonl_v2(
    records: Iterable[CapabilityContractRecordV2], path: str | Path
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record.to_dict(), sort_keys=True) for record in records]
    destination.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _measurement_status(row: dict[str, Any] | None, rules: list[str]) -> str:
    if rules:
        return "unsupported"
    if row is None:
        return "not_attempted"
    status = str(row.get("status", "ok")).strip().lower()
    return status if status in MEASUREMENT_STATUSES else "error"


def _finite_objectives(row: dict[str, Any] | None) -> dict[str, float] | None:
    if row is None:
        return None
    values = {name: float(row.get(name, float("nan"))) for name in OBJECTIVE_COLUMNS}
    return values if all(math.isfinite(value) for value in values.values()) else None


def _study_exclusion_reason(capability_legal: bool, key_declared: bool) -> str | None:
    if not capability_legal:
        return "capability_rule"
    if not key_declared:
        return "outside_declared_study_key_set"
    return None


def _optional_string(row: dict[str, Any] | None, key: str) -> str | None:
    if row is None or key not in row or pd.isna(row[key]):
        return None
    value = str(row[key])
    return value if value else None
