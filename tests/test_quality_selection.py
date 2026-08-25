import pandas as pd

from diffconfig.quality_selection import select_clip_fid_candidates, select_lpips_distribution_candidates


def test_select_clip_fid_candidates_stratifies_ok_rows():
    rows = []
    for i in range(9):
        rows.append(
            {
                "config_key": f"cfg{i}",
                "num_steps": 10,
                "cfg_scale": 4.0,
                "scheduler": "ddim",
                "dtype": "fp16",
                "attn_impl": "sdpa",
                "latency_ms": 100 + i,
                "peak_vram_gb": 2.0,
                "clip_score": 0.30 + i * 0.001,
                "status": "ok",
            }
        )
    rows.append({**rows[0], "config_key": "bad", "clip_score": 1.0, "status": "unsupported"})
    out = select_clip_fid_candidates(pd.DataFrame(rows), n_per_stratum=2)
    assert len(out) == 6
    assert set(out["selection_group"]) == {"low_clip", "mid_clip", "high_clip"}
    assert "bad" not in set(out["config_key"])
    assert set(out["config_id"]) == set(out["config_key"])
    assert {"fid_image_dir", "reference_dir", "fid"}.issubset(out.columns)


def test_select_lpips_distribution_candidates_is_deterministic_and_stratified():
    rows = []
    for i in range(40):
        rows.append(
            {
                "config_key": f"{10 + i}|{4 + i % 3}|ddim|fp16|sdpa",
                "num_steps": 10 + i,
                "cfg_scale": 4 + i % 3,
                "scheduler": ["ddim", "euler"][i % 2],
                "dtype": ["fp16", "bf16"][i % 2],
                "attn_impl": "sdpa",
                "latency_ms": 100 + i,
                "peak_vram_gb": 2 + i / 100,
                "lpips_score": i / 100,
                "status": "ok",
            }
        )
    grid = pd.DataFrame(rows)
    first = select_lpips_distribution_candidates(grid, n_configs=20, n_strata=10)
    second = select_lpips_distribution_candidates(grid, n_configs=20, n_strata=10)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 20
    assert first["config_key"].is_unique
    assert first.groupby("selection_stratum").size().eq(2).all()
