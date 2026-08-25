from pathlib import Path

import pandas as pd
import pytest

from diffconfig.config_space import ConfigSpace
from diffconfig.mixed_design import mixed_maximin_design
from diffconfig.offline import OfflineGridEvaluator
from diffconfig.primary_optimizers import run_primary_optimizer


OBJECTIVES = ("latency_ms", "peak_vram_gb", "lpips_score")
SCALES = {"latency_ms": 5000.0, "peak_vram_gb": 16.0, "lpips_score": 1.0}


def make_problem():
    space = ConfigSpace(
        {
            "num_steps": [10, 20],
            "cfg_scale": [5.0, 7.0],
            "scheduler": ["ddim", "euler"],
            "dtype": ["fp16"],
            "attn_impl": ["sdpa", "vanilla"],
        }
    )
    rows = []
    for index, config in enumerate(space.all_configs()):
        rows.append(
            {
                **config.to_dict(),
                "config_key": config.key,
                "latency_ms": 90.0 + 8.0 * index,
                "latency_std_ms": 1.0,
                "peak_vram_gb": 9.0 - 0.2 * (index % 8),
                "lpips_score": 0.05 + 0.01 * abs(7 - index),
                "clip_score": 0.3,
                "status": "ok",
                "error_type": "",
                "error_message": "",
            }
        )
    configs = space.all_configs()
    initial = mixed_maximin_design(configs, space, n=6, seed=42)
    return space, configs, initial, OfflineGridEvaluator(pd.DataFrame(rows))


@pytest.mark.parametrize(
    "method_id",
    [
        "random",
        "structured_tpe",
        "structured_nsga2",
        pytest.param("finite_gp_ei", marks=pytest.mark.requires_numeric_backend),
        pytest.param("parego", marks=pytest.mark.requires_numeric_backend),
        pytest.param("qehvi", marks=pytest.mark.requires_numeric_backend),
    ],
)
def test_primary_optimizer_respects_common_design_and_unique_budget(method_id):
    space, configs, initial, evaluator = make_problem()
    run = run_primary_optimizer(
        method_id=method_id,
        context_id="synthetic",
        protocol_id="test-primary",
        space=space,
        configs=configs,
        evaluator=evaluator,
        initial_design=initial,
        objectives=OBJECTIVES,
        scales=SCALES,
        budget=7,
        seed=42,
    )

    assert len(run.trace) == 7
    assert run.trace["config_key"].nunique() == 7
    assert run.trace.iloc[:6]["config_key"].tolist() == [config.key for config in initial]
    assert run.trace.iloc[:6]["selection_source"].eq("common_mixed_maximin").all()
    run.ledger.validate(
        Path(__file__).parents[1] / "schemas" / "observation_cost_ledger.schema.json",
        expected_target_budget=7,
    )
    assert run.ledger.cost_summary()["selection_time_target_observations"] == 7
