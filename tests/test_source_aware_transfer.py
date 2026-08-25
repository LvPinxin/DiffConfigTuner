from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from diffconfig.config_space import ConfigSpace
from diffconfig.mixed_design import mixed_maximin_design
from diffconfig.observation_cost_ledger import ObservationCostLedger
from diffconfig.offline import OfflineGridEvaluator
from diffconfig.primary_optimizers import CandidateProposal
from diffconfig import source_aware_transfer
from diffconfig.source_aware_transfer import (
    _finite_candidate_qehvi,
    run_source_prior_residual_qehvi,
    source_prior_frame,
)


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
    configs = space.all_configs()
    source_rows = []
    target_rows = []
    for index, config in enumerate(configs):
        common = {**config.to_dict(), "config_key": config.key, "status": "ok"}
        source_rows.append(
            common
            | {
                "latency_ms": 80.0 + 6.0 * index,
                "peak_vram_gb": 8.5 - 0.1 * (index % 6),
                "lpips_score": 0.04 + 0.008 * abs(6 - index),
            }
        )
        target_rows.append(
            common
            | {
                "latency_ms": 95.0 + 7.0 * index,
                "latency_std_ms": 1.0,
                "peak_vram_gb": 9.0 - 0.08 * (index % 6),
                "lpips_score": 0.05 + 0.009 * abs(7 - index),
                "clip_score": 0.3,
                "error_type": "",
                "error_message": "",
            }
        )
    initial = mixed_maximin_design(configs, space, n=6, seed=42)
    return space, configs, pd.DataFrame(source_rows), OfflineGridEvaluator(pd.DataFrame(target_rows)), initial


def test_finite_candidate_qehvi_is_seeded_and_prefers_better_mean() -> None:
    observed = np.asarray([[0.2, 0.2, 0.2], [0.5, 0.1, 0.1]], dtype=float)
    reference = np.asarray([-1.0, -1.0, -1.0], dtype=float)
    means = np.asarray([[0.3, 0.3, 0.3], [0.8, 0.8, 0.8]], dtype=float)
    std = np.full_like(means, 1.0e-6)
    first = _finite_candidate_qehvi(observed, reference, means, std, seed=7)
    second = _finite_candidate_qehvi(observed, reference, means, std, seed=7)
    assert first.tolist() == second.tolist()
    assert first[1] > first[0]


def test_finite_candidate_qehvi_rejects_nonpositive_uncertainty() -> None:
    observed = np.asarray([[0.2, 0.2, 0.2]], dtype=float)
    reference = np.asarray([-1.0, -1.0, -1.0], dtype=float)
    means = np.asarray([[0.3, 0.3, 0.3]], dtype=float)
    with pytest.raises(ValueError, match="standard deviations must be positive"):
        _finite_candidate_qehvi(observed, reference, means, np.zeros_like(means), seed=7)


def test_source_prior_requires_every_target_key() -> None:
    space, configs, source, _, _ = make_problem()
    with pytest.raises(ValueError, match="source prior is missing"):
        source_prior_frame(source.iloc[:-1], configs, OBJECTIVES)


def test_source_aware_run_has_exact_budget_and_ledger(monkeypatch) -> None:
    space, configs, source, evaluator, initial = make_problem()

    def deterministic_proposal(**kwargs):
        pending = kwargs["pending"]
        return CandidateProposal(pending[0], "source_prior_residual_gp_qehvi", None, ())

    monkeypatch.setattr(
        source_aware_transfer, "_propose_source_prior_candidate", deterministic_proposal
    )
    ledger = ObservationCostLedger(
        run_id="synthetic-source-aware",
        protocol_id="synthetic-protocol",
        context_id="source-to-target",
        method_id="source_prior_residual_gp_qehvi",
        seed=42,
    )
    run = run_source_prior_residual_qehvi(
        context_id="source-to-target",
        protocol_id="synthetic-protocol",
        space=space,
        target_configs=configs,
        source_archive=source,
        target_evaluator=evaluator,
        initial_design=initial,
        objectives=OBJECTIVES,
        scales=SCALES,
        budget=8,
        seed=42,
        ledger=ledger,
    )
    assert len(run.trace) == 8
    assert run.trace["config_key"].nunique() == 8
    assert run.trace.iloc[:6]["config_key"].tolist() == [config.key for config in initial]
    assert len(run.model_diagnostics) == 2
    costs = run.ledger.cost_summary()
    assert costs["source_history_observations"] == len(configs)
    assert costs["selection_time_target_observations"] == 8
    assert costs["post_hoc_scoring_accesses"] == 0
    run.ledger.validate(
        Path(__file__).parents[1] / "schemas/observation_cost_ledger.schema.json",
        expected_target_budget=8,
    )


def test_failed_fit_uses_seeded_pending_recovery(monkeypatch) -> None:
    space, configs, source, evaluator, initial = make_problem()

    def fail_selection(*args, **kwargs):
        raise RuntimeError("forced fit failure")

    monkeypatch.setattr(source_aware_transfer, "_select_source_prior_acquisition", fail_selection)
    run = run_source_prior_residual_qehvi(
        context_id="source-to-target",
        protocol_id="synthetic-protocol",
        space=space,
        target_configs=configs,
        source_archive=source,
        target_evaluator=evaluator,
        initial_design=initial,
        objectives=OBJECTIVES,
        scales=SCALES,
        budget=7,
        seed=42,
    )
    assert len(run.recovery) == 1
    assert run.recovery[0]["recovery_kind"] == "uniform_pending_fallback"
    assert len(run.recovery[0]["errors"]) == 2
    assert run.trace["config_key"].nunique() == 7


def test_source_aware_recovery_is_deterministic(monkeypatch) -> None:
    space, configs, source, evaluator, initial = make_problem()
    monkeypatch.setattr(
        source_aware_transfer,
        "_select_source_prior_acquisition",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("forced")),
    )
    runs = []
    for _ in range(2):
        run = run_source_prior_residual_qehvi(
            context_id="source-to-target",
            protocol_id="synthetic-protocol",
            space=space,
            target_configs=configs,
            source_archive=source,
            target_evaluator=evaluator,
            initial_design=initial,
            objectives=OBJECTIVES,
            scales=SCALES,
            budget=7,
            seed=42,
        )
        runs.append(run.trace["config_key"].tolist())
    assert runs[0] == runs[1]
