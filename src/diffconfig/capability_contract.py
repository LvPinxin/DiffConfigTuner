from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from jsonschema import Draft202012Validator

from diffconfig.config_space import HardwareCapability, InferenceConfig, ModelCapability


RULE_ORDER = (
    "hardware_no_bf16",
    "model_no_bf16",
    "xformers_unavailable",
    "flash_attn_unavailable",
    "hardware_no_flash_attn",
    "model_no_flash_attn",
    "model_no_lcm",
)


@dataclass(frozen=True)
class CapabilityContractRecord:
    schema_version: int
    context_id: str
    configuration_key: str
    raw_configuration: dict[str, Any]
    matched_capability_rules: list[str]
    primary_exclusion_rule: str | None
    capability_legal: bool
    execution_status: str
    execution_failure_type: str | None
    execution_failure_message: str | None
    study_included: bool
    study_exclusion_reason: str | None
    observed_objectives: dict[str, float] | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def matched_capability_rules(
    config: InferenceConfig,
    model: ModelCapability,
    hardware: HardwareCapability,
) -> list[str]:
    matched = []
    if config.dtype == "bf16" and not hardware.supports_bf16:
        matched.append("hardware_no_bf16")
    if config.dtype == "bf16" and not model.supports_bf16:
        matched.append("model_no_bf16")
    if config.attn_impl == "xformers" and not hardware.has_xformers:
        matched.append("xformers_unavailable")
    if config.attn_impl == "flash_attn" and not hardware.has_flash_attn:
        matched.append("flash_attn_unavailable")
    if config.attn_impl == "flash_attn" and not hardware.supports_flash_attn:
        matched.append("hardware_no_flash_attn")
    if config.attn_impl == "flash_attn" and not model.supports_flash_attn:
        matched.append("model_no_flash_attn")
    if config.scheduler == "lcm" and not model.supports_lcm:
        matched.append("model_no_lcm")
    return [rule for rule in RULE_ORDER if rule in matched]


def build_contract_records(
    context_id: str,
    raw_configs: Iterable[InferenceConfig],
    model: ModelCapability,
    hardware: HardwareCapability,
    study_keys: set[str],
    execution_grid: pd.DataFrame | None = None,
) -> list[CapabilityContractRecord]:
    rows_by_key: dict[str, dict[str, Any]] = {}
    if execution_grid is not None:
        rows_by_key = {
            str(row["config_key"]): row.to_dict()
            for _, row in execution_grid.iterrows()
        }
    records = []
    for config in sorted(raw_configs, key=lambda item: item.key):
        rules = matched_capability_rules(config, model, hardware)
        row = rows_by_key.get(config.key)
        status = _execution_status(row, rules)
        capability_legal = not rules
        study_included = capability_legal and config.key in study_keys
        exclusion = None
        if not capability_legal:
            exclusion = "capability_rule"
        elif config.key not in study_keys:
            exclusion = "outside_frozen_study_space"
        objectives = _objectives(row) if row is not None and status == "ok" else None
        records.append(
            CapabilityContractRecord(
                schema_version=1,
                context_id=context_id,
                configuration_key=config.key,
                raw_configuration={**config.to_dict(), "image_size": config.image_size},
                matched_capability_rules=rules,
                primary_exclusion_rule=rules[0] if rules else None,
                capability_legal=capability_legal,
                execution_status=status,
                execution_failure_type=_optional_string(row, "error_type"),
                execution_failure_message=_optional_string(row, "error_message"),
                study_included=study_included,
                study_exclusion_reason=exclusion,
                observed_objectives=objectives,
            )
        )
    return records


def validate_contract_records(
    records: Iterable[CapabilityContractRecord],
    schema_path: str | Path,
) -> None:
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    for record in records:
        validator.validate(record.to_dict())
        if record.study_included and not record.capability_legal:
            raise ValueError("study-included configuration is not capability-legal")
        if record.study_included and record.execution_status != "ok":
            raise ValueError("study-included configuration does not have ok execution status")


def write_contract_jsonl(records: Iterable[CapabilityContractRecord], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record.to_dict(), sort_keys=True) for record in records]
    destination.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _execution_status(row: dict[str, Any] | None, rules: list[str]) -> str:
    if row is None:
        return "unsupported" if rules else "not_attempted"
    status = str(row.get("status", "ok")).lower()
    return status if status in {"ok", "unsupported", "oom", "error", "missing"} else "error"


def _objectives(row: dict[str, Any]) -> dict[str, float] | None:
    values = {
        name: float(row.get(name, float("nan")))
        for name in ("latency_ms", "peak_vram_gb", "lpips_score")
    }
    return values if all(math.isfinite(value) for value in values.values()) else None


def _optional_string(row: dict[str, Any] | None, key: str) -> str | None:
    if row is None or key not in row or pd.isna(row[key]):
        return None
    value = str(row[key])
    return value if value else None
