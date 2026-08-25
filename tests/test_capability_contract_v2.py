from pathlib import Path

import pandas as pd

from diffconfig.capability_contract_v2 import (
    build_contract_records_v2,
    validate_contract_records_v2,
)
from diffconfig.config_space import HardwareCapability, InferenceConfig, ModelCapability


SCHEMA = Path(__file__).resolve().parents[1] / "schemas/capability_contract_v2.schema.json"


def test_study_candidate_membership_is_independent_of_measurement_success():
    failed = InferenceConfig(10, 5.0, "ddim", "fp16", "sdpa")
    outside = InferenceConfig(10, 4.0, "ddim", "fp16", "sdpa")
    grid = pd.DataFrame(
        [
            {
                **failed.to_dict(),
                "config_key": failed.key,
                "status": "oom",
                "error_type": "OutOfMemoryError",
            },
            {
                **outside.to_dict(),
                "config_key": outside.key,
                "status": "ok",
                "latency_ms": 100.0,
                "peak_vram_gb": 4.0,
                "lpips_score": 0.1,
            },
        ]
    )
    records = build_contract_records_v2(
        "context",
        [failed, outside],
        ModelCapability(),
        HardwareCapability(),
        {failed.key},
        grid,
    )
    validate_contract_records_v2(records, SCHEMA)
    by_key = {record.configuration_key: record for record in records}
    assert by_key[failed.key].study_candidate is True
    assert by_key[failed.key].offline_replay_eligible is False
    assert by_key[failed.key].measurement_attempted is True
    assert by_key[outside.key].objective_complete is True
    assert by_key[outside.key].study_candidate is False
    assert by_key[outside.key].offline_replay_eligible is False
