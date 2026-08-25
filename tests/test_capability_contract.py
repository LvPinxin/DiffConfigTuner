from pathlib import Path

import pandas as pd

from diffconfig.capability_contract import build_contract_records, validate_contract_records
from diffconfig.config_space import ConfigSpace, HardwareCapability, ModelCapability


SCHEMA = Path(__file__).resolve().parents[1] / "schemas/capability_contract.schema.json"


def test_contract_retains_all_matched_rules_and_study_boundary():
    space = ConfigSpace(
        {
            "num_steps": [10],
            "cfg_scale": [4.0, 5.0],
            "scheduler": ["ddim", "lcm"],
            "dtype": ["fp16"],
            "attn_impl": ["sdpa", "flash_attn"],
        }
    )
    model = ModelCapability(supports_lcm=False, supports_flash_attn=False)
    hardware = HardwareCapability(has_flash_attn=False, supports_flash_attn=False)
    legal_study = next(
        cfg
        for cfg in space.all_configs()
        if cfg.cfg_scale == 5.0 and cfg.scheduler == "ddim" and cfg.attn_impl == "sdpa"
    )
    grid = pd.DataFrame(
        [
            {
                **legal_study.to_dict(),
                "config_key": legal_study.key,
                "status": "ok",
                "latency_ms": 100.0,
                "peak_vram_gb": 4.0,
                "lpips_score": 0.1,
            }
        ]
    )
    records = build_contract_records(
        "context",
        space.all_configs(),
        model,
        hardware,
        {legal_study.key},
        grid,
    )
    validate_contract_records(records, SCHEMA)
    assert sum(record.study_included for record in records) == 1
    multi_rule = next(
        record
        for record in records
        if record.raw_configuration["scheduler"] == "lcm"
        and record.raw_configuration["attn_impl"] == "flash_attn"
    )
    assert multi_rule.matched_capability_rules == [
        "flash_attn_unavailable",
        "hardware_no_flash_attn",
        "model_no_flash_attn",
        "model_no_lcm",
    ]
