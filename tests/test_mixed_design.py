import math

from diffconfig.config_space import ConfigSpace
from diffconfig.mixed_design import design_diagnostics, gower_distance, mixed_maximin_design


def make_space() -> ConfigSpace:
    return ConfigSpace(
        {
            "num_steps": [10, 20, 30],
            "cfg_scale": [5.0, 7.0],
            "scheduler": ["ddim", "euler"],
            "dtype": ["fp16", "bf16"],
            "attn_impl": ["sdpa", "vanilla"],
        }
    )


def test_gower_gives_equal_weight_to_original_variables():
    space = make_space()
    base = space.all_configs()[0]
    scheduler_changed = next(
        cfg
        for cfg in space.all_configs()
        if cfg.num_steps == base.num_steps
        and cfg.cfg_scale == base.cfg_scale
        and cfg.scheduler != base.scheduler
        and cfg.dtype == base.dtype
        and cfg.attn_impl == base.attn_impl
    )
    dtype_changed = next(
        cfg
        for cfg in space.all_configs()
        if cfg.num_steps == base.num_steps
        and cfg.cfg_scale == base.cfg_scale
        and cfg.scheduler == base.scheduler
        and cfg.dtype != base.dtype
        and cfg.attn_impl == base.attn_impl
    )
    assert math.isclose(gower_distance(base, scheduler_changed, space), 0.2)
    assert math.isclose(gower_distance(base, dtype_changed, space), 0.2)


def test_mixed_maximin_is_deterministic_and_unique():
    space = make_space()
    first = mixed_maximin_design(space.all_configs(), space, n=20, seed=42)
    second = mixed_maximin_design(reversed(space.all_configs()), space, n=20, seed=42)
    assert [cfg.key for cfg in first] == [cfg.key for cfg in second]
    assert len({cfg.key for cfg in first}) == 20

    diagnostics = design_diagnostics(first, space, space.all_configs(), seed=42, random_replicates=10)
    assert diagnostics.minimum_pairwise_distance > 0
    assert set(diagnostics.categorical_level_counts) == {"scheduler", "dtype", "attn_impl"}
