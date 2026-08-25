import pandas as pd

from diffconfig.config_space import InferenceConfig
from diffconfig.offline import OfflineGridEvaluator, searchable_config_keys


def test_offline_grid_evaluator_lookup():
    cfg = InferenceConfig(10, 4.0, "ddim", "fp16", "sdpa")
    df = pd.DataFrame(
        [{**cfg.to_dict(), "latency_ms": 1.0, "peak_vram_gb": 2.0, "clip_score": 0.3, "status": "ok"}]
    )
    ev = OfflineGridEvaluator(df)
    out = ev.evaluate(cfg)
    assert out["latency_ms"] == 1.0
    assert out["status"] == "ok"


def test_searchable_config_keys_excludes_deterministic_unsupported():
    ok = InferenceConfig(10, 4.0, "ddim", "fp16", "sdpa")
    unsupported = InferenceConfig(10, 4.0, "ddim", "fp16", "xformers")
    oom = InferenceConfig(10, 4.0, "ddim", "bf16", "sdpa")
    df = pd.DataFrame(
        [
            {**ok.to_dict(), "config_key": ok.key, "status": "ok"},
            {**unsupported.to_dict(), "config_key": unsupported.key, "status": "unsupported"},
            {**oom.to_dict(), "config_key": oom.key, "status": "oom"},
        ]
    )
    keys = searchable_config_keys(df)
    assert ok.key in keys
    assert oom.key in keys
    assert unsupported.key not in keys
