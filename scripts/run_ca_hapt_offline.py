from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffconfig.ca_hapt import AnchorQuotas, select_ca_hapt_anchors
from diffconfig.config_space import ConfigSpace, InferenceConfig, config_key
from diffconfig.observation_cost_ledger import ObservationCostLedger
from diffconfig.offline import OfflineGridEvaluator
from diffconfig.primary_metrics import pareto_min
from diffconfig.primary_optimizers import run_primary_optimizer
from diffconfig.source_aware_transfer import (
    append_source_history_accesses,
    eligible_source_archive,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CA-HAPT against user-supplied source and target grid CSV files."
    )
    parser.add_argument("--source-grid", type=Path, required=True)
    parser.add_argument("--target-grid", type=Path, required=True)
    parser.add_argument("--search-space", type=Path, required=True)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("protocols/ca_hapt_default.yaml"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _load_protocol(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    required = {"protocol_id", "objectives", "budget", "anchors", "continuation"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"protocol is missing sections: {sorted(missing)}")
    supported_continuation = {
        "method": "qehvi",
        "batch_size": 1,
        "qmc_samples": 128,
        "duplicate_policy": "reject_and_reask",
        "recovery_proposal_consumes_budget": True,
    }
    configured_continuation = payload["continuation"]
    mismatches = {
        key: configured_continuation.get(key)
        for key, expected in supported_continuation.items()
        if configured_continuation.get(key) != expected
    }
    if mismatches:
        raise ValueError(
            "unsupported continuation settings; this release requires "
            f"{supported_continuation}, received mismatches {mismatches}"
        )
    return payload


def _prepare_grid(
    frame: pd.DataFrame,
    objectives: tuple[str, ...],
    label: str,
) -> pd.DataFrame:
    required = {
        "num_steps",
        "cfg_scale",
        "scheduler",
        "dtype",
        "attn_impl",
        *objectives,
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{label} grid is missing columns: {sorted(missing)}")
    prepared = frame.copy()
    if "config_key" not in prepared:
        prepared["config_key"] = prepared.apply(
            lambda row: config_key(row.to_dict()),
            axis=1,
        )
    if "status" not in prepared:
        prepared["status"] = "ok"
    prepared = prepared[
        prepared["status"].fillna("ok").astype(str).str.lower().eq("ok")
    ]
    for objective in objectives:
        values = pd.to_numeric(prepared[objective], errors="coerce")
        prepared = prepared[values.map(math.isfinite)]
    prepared = (
        prepared.drop_duplicates("config_key")
        .sort_values("config_key")
        .reset_index(drop=True)
    )
    if prepared.empty:
        raise ValueError(f"{label} grid contains no successful finite observations")
    return prepared


def main() -> None:
    args = parse_args()
    protocol = _load_protocol(args.protocol)
    objectives = tuple(protocol["objectives"]["columns"])
    scales = {
        name: float(value)
        for name, value in protocol["objectives"]["fixed_physical_scales"].items()
    }
    budget = int(protocol["budget"]["total_unique_target_observations"])
    initial_size = int(protocol["budget"]["initial_target_observations"])
    continuation = int(protocol["budget"]["continuation_observations"])
    if initial_size + continuation != budget:
        raise ValueError(
            "protocol budget does not equal initial plus continuation observations"
        )

    quotas = AnchorQuotas(
        ranked=int(protocol["anchors"]["ranked"]),
        objective_diverse=int(protocol["anchors"]["objective_diverse"]),
        configuration_diverse=int(protocol["anchors"]["configuration_diverse"]),
    )
    if quotas.total != initial_size:
        raise ValueError("anchor quotas must sum to the initial target-observation budget")

    source = _prepare_grid(pd.read_csv(args.source_grid), objectives, "source")
    target = _prepare_grid(pd.read_csv(args.target_grid), objectives, "target")
    space = ConfigSpace.from_yaml(args.search_space)
    space_by_key = {config.key: config for config in space.all_configs()}
    target_keys = set(target["config_key"].astype(str)) & set(space_by_key)
    target_configs = [space_by_key[key] for key in sorted(target_keys)]
    if len(target_configs) < budget:
        raise ValueError(
            f"target grid provides {len(target_configs)} compatible candidates; "
            f"at least {budget} are required"
        )

    source_archive = eligible_source_archive(source, target_keys, objectives)
    selection = select_ca_hapt_anchors(
        source_archive=source_archive,
        target_configs=target_configs,
        space=space,
        quotas=quotas,
        objectives=objectives,
        target_initial_size=initial_size,
        seed=args.seed,
    )
    initial_design = [
        InferenceConfig.from_mapping(row)
        for row in selection.anchors.to_dict(orient="records")
    ]

    ledger = ObservationCostLedger(
        run_id=f"public-ca-hapt-seed-{args.seed}",
        protocol_id=str(protocol["protocol_id"]),
        context_id="user-supplied-source-to-target",
        method_id="ca_hapt",
        seed=args.seed,
    )
    append_source_history_accesses(ledger, source_archive, objectives)
    result = run_primary_optimizer(
        method_id="qehvi",
        context_id="user-supplied-source-to-target",
        protocol_id=str(protocol["protocol_id"]),
        space=space,
        configs=target_configs,
        evaluator=OfflineGridEvaluator(target),
        initial_design=initial_design,
        objectives=objectives,
        scales=scales,
        budget=budget,
        seed=args.seed,
        run_method_id="ca_hapt",
        initial_source="ca_hapt_target_observation",
        ledger=ledger,
    )

    schema = (
        Path(__file__).resolve().parents[1]
        / "schemas/observation_cost_ledger.schema.json"
    )
    result.ledger.validate(schema, expected_target_budget=budget)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    configuration_columns = [
        "config_key",
        "num_steps",
        "cfg_scale",
        "scheduler",
        "dtype",
        "attn_impl",
        "image_size",
    ]
    anchor_columns = [
        name for name in configuration_columns if name in selection.anchors.columns
    ] + [*objectives, "anchor_type"]
    anchor_output = selection.anchors.loc[:, anchor_columns].rename(
        columns={name: f"source_{name}" for name in objectives}
    )
    anchor_output.to_csv(output / "anchors.csv", index=False)
    result.trace.to_csv(output / "trace.csv", index=False)
    pareto_min(result.trace, objectives).to_csv(
        output / "observed_pareto.csv",
        index=False,
    )
    result.ledger.write_jsonl(output / "observation_cost_ledger.jsonl")
    summary = {
        "protocol_id": protocol["protocol_id"],
        "seed": args.seed,
        "candidate_count": len(target_configs),
        "eligible_source_count": len(source_archive),
        "target_observation_budget": budget,
        "anchor_counts": (
            selection.anchors["anchor_type"].value_counts().sort_index().to_dict()
        ),
        "costs": result.ledger.cost_summary(),
        "recovery_events": len(result.recovery),
    }
    (output / "run_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
