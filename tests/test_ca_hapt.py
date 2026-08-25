import pandas as pd

from diffconfig.ca_hapt import (
    AnchorQuotas,
    select_ca_hapt_anchors,
    select_random_source_anchors,
    select_single_view_source_anchors,
    source_only_recommendations,
)
from diffconfig.config_space import ConfigSpace


def make_source():
    space = ConfigSpace(
        {
            "num_steps": [10, 20],
            "cfg_scale": [5.0, 7.0],
            "scheduler": ["ddim", "euler"],
            "dtype": ["fp16", "bf16"],
            "attn_impl": ["sdpa", "vanilla"],
        }
    )
    rows = []
    for index, config in enumerate(space.all_configs()):
        rows.append(
            {
                **config.to_dict(),
                "config_key": config.key,
                "latency_ms": 100.0 + index * 3.0,
                "peak_vram_gb": 8.0 - (index % 8) * 0.25,
                "lpips_score": 0.05 + ((index * 7) % 31) * 0.01,
                "status": "ok",
            }
        )
    return space, pd.DataFrame(rows)


def test_ca_hapt_is_deterministic_unique_and_parameterized():
    space, source = make_source()
    configs = space.all_configs()
    quotas = AnchorQuotas(ranked=2, objective_diverse=2, configuration_diverse=2)
    first = select_ca_hapt_anchors(source, configs, space, quotas, target_initial_size=6, seed=42)
    second = select_ca_hapt_anchors(source.sample(frac=1.0, random_state=7), configs, space, quotas, target_initial_size=6, seed=42)
    assert first.anchors["config_key"].tolist() == second.anchors["config_key"].tolist()
    assert len(first.anchors) == 6
    assert first.anchors["config_key"].nunique() == 6
    assert set(first.anchors["anchor_type"]) <= {
        "ranked",
        "objective_diverse",
        "configuration_diverse",
        "ranked_replenishment",
    }


def test_source_archive_can_be_partial_and_random_is_seeded():
    space, source = make_source()
    partial = source.iloc[:12].copy()
    target_keys = {config.key for config in space.all_configs()}
    random_first = select_random_source_anchors(partial, target_keys, 6, seed=9)
    random_second = select_random_source_anchors(partial, target_keys, 6, seed=9)
    assert random_first["config_key"].tolist() == random_second["config_key"].tolist()
    ranked = source_only_recommendations(partial, target_keys, 6)
    assert len(ranked) == 6


def test_single_view_anchors_are_deterministic_and_distinct():
    space, source = make_source()
    configs = space.all_configs()
    outputs = {
        view: select_single_view_source_anchors(source, configs, space, view, n=8)
        for view in ("ranked", "objective_diverse", "configuration_diverse")
    }
    for view, frame in outputs.items():
        assert len(frame) == 8
        assert frame["config_key"].nunique() == 8
        assert frame["anchor_type"].eq(view).all()
    assert outputs["ranked"]["config_key"].tolist() != outputs["configuration_diverse"][
        "config_key"
    ].tolist()
