from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from diffconfig.config_space import ConfigSpace, InferenceConfig
from diffconfig.primary_optimizers import CandidateProposal
from diffconfig.system_interfaces import (
    ProposalContext,
    ReferenceAsset,
    RunArtifactState,
    StrategyRegistry,
    inspect_run_artifact,
    require_pending_proposal,
    run_registered_strategy,
    verify_reference_asset,
)


def context() -> ProposalContext:
    space = ConfigSpace(
        {
            "num_steps": [10],
            "cfg_scale": [5.0],
            "scheduler": ["ddim"],
            "dtype": ["fp16"],
            "attn_impl": ["sdpa"],
        }
    )
    return ProposalContext(
        space=space,
        pending=tuple(space.all_configs()),
        observed_configs=(),
        observed_metrics=(),
        objectives=("latency_ms", "peak_vram_gb", "lpips_score"),
        scales={"latency_ms": 5000.0, "peak_vram_gb": 16.0, "lpips_score": 1.0},
        run_seed=42,
        visible_target_observation_count=0,
    )


def write_valid_artifact(directory: Path) -> None:
    directory.mkdir()
    payload = directory / "payload.txt"
    payload.write_text("evidence\n", encoding="utf-8")
    (directory / "RUN_COMPLETE.json").write_text(
        json.dumps({"status": "complete"}) + "\n", encoding="utf-8"
    )
    rows = []
    for path in sorted(directory.iterdir()):
        if path.name != "checksums.txt":
            rows.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
    (directory / "checksums.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_strategy_registry_supports_external_registration() -> None:
    registry = StrategyRegistry()

    class FirstPending:
        def __init__(self, seed: int) -> None:
            self.seed = seed

        def propose(self, proposal_context: ProposalContext) -> CandidateProposal:
            return CandidateProposal(proposal_context.pending[0], "extension", None, ())

    registry.register("extension", FirstPending)
    proposal = registry.create("extension", 42).propose(context())
    require_pending_proposal(proposal, context().pending)
    assert registry.method_ids() == ("extension",)
    with pytest.raises(ValueError, match="already registered"):
        registry.register("extension", FirstPending)


def test_registered_strategy_runs_without_core_dispatch_changes() -> None:
    strategy_context = context()
    expanded_space = ConfigSpace(
        {
            "num_steps": [10, 20],
            "cfg_scale": [5.0, 7.0],
            "scheduler": ["ddim"],
            "dtype": ["fp16"],
            "attn_impl": ["sdpa"],
        }
    )
    configs = expanded_space.all_configs()

    class Evaluator:
        def evaluate(self, config: InferenceConfig) -> dict[str, float]:
            return {
                "latency_ms": float(config.num_steps),
                "peak_vram_gb": float(config.cfg_scale),
                "lpips_score": 1.0 / float(config.num_steps),
            }

    class FirstPending:
        def __init__(self, seed: int) -> None:
            self.seed = seed

        def propose(self, proposal_context: ProposalContext) -> CandidateProposal:
            return CandidateProposal(proposal_context.pending[0], "extension", None, ())

    registry = StrategyRegistry()
    registry.register("extension", FirstPending)
    run = run_registered_strategy(
        registry,
        "extension",
        "context",
        "protocol",
        expanded_space,
        configs,
        Evaluator(),
        [configs[-1]],
        strategy_context.objectives,
        strategy_context.scales,
        budget=3,
        seed=42,
    )
    assert len(run.trace) == 3
    assert run.trace["config_key"].nunique() == 3
    assert run.ledger.cost_summary()["selection_time_target_observations"] == 3


def test_illegal_strategy_key_fails_closed() -> None:
    illegal = InferenceConfig(20, 7.0, "euler", "fp16", "vanilla")
    proposal = CandidateProposal(illegal, "fault_injection", None, ())
    with pytest.raises(ValueError, match="outside the pending target domain"):
        require_pending_proposal(proposal, context().pending)


def test_artifact_state_distinguishes_absent_interrupted_valid_and_corrupt(tmp_path) -> None:
    absent = inspect_run_artifact(tmp_path / "absent")
    assert absent.state is RunArtifactState.ABSENT and absent.requires_reexecution

    interrupted_dir = tmp_path / "interrupted"
    interrupted_dir.mkdir()
    (interrupted_dir / "partial.log").write_text("started\n", encoding="utf-8")
    interrupted = inspect_run_artifact(interrupted_dir)
    assert interrupted.state is RunArtifactState.INTERRUPTED
    assert interrupted.requires_reexecution and not interrupted.may_skip

    complete_dir = tmp_path / "complete"
    write_valid_artifact(complete_dir)
    complete = inspect_run_artifact(complete_dir)
    assert complete.state is RunArtifactState.COMPLETE_VALID and complete.may_skip

    (complete_dir / "payload.txt").write_text("corrupted\n", encoding="utf-8")
    corrupt = inspect_run_artifact(complete_dir)
    assert corrupt.state is RunArtifactState.COMPLETE_INVALID
    assert not corrupt.may_skip and not corrupt.requires_reexecution


def test_reference_asset_fails_closed_on_missing_or_changed_content(tmp_path) -> None:
    path = tmp_path / "reference.bin"
    missing = ReferenceAsset("sd15-reference", path, "0" * 64)
    with pytest.raises(FileNotFoundError, match="reference asset is missing"):
        verify_reference_asset(missing)

    path.write_bytes(b"fixed-reference")
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    verify_reference_asset(ReferenceAsset("sd15-reference", path, expected))
    path.write_bytes(b"changed-reference")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_reference_asset(ReferenceAsset("sd15-reference", path, expected))
