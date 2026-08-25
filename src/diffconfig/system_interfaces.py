from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import math

from diffconfig.config_space import ConfigSpace, InferenceConfig
from diffconfig.observation_cost_ledger import ObservationCostLedger
from diffconfig.offline import records_to_df
from diffconfig.primary_optimizers import CandidateProposal, OptimizerRun
from diffconfig.protocol_runtime import verify_run_checksums


@dataclass(frozen=True)
class ProposalContext:
    space: ConfigSpace
    pending: tuple[InferenceConfig, ...]
    observed_configs: tuple[InferenceConfig, ...]
    observed_metrics: tuple[Mapping[str, Any], ...]
    objectives: tuple[str, ...]
    scales: Mapping[str, float]
    run_seed: int
    visible_target_observation_count: int


class SearchStrategy(Protocol):
    def propose(self, context: ProposalContext) -> CandidateProposal:
        """Return one pending target configuration without evaluating it."""


class TargetEvaluator(Protocol):
    def evaluate(self, config: InferenceConfig) -> Mapping[str, Any]:
        """Measure one target configuration and return typed metric values."""


StrategyFactory = Callable[[int], SearchStrategy]


class StrategyRegistry:
    def __init__(self) -> None:
        self._factories: dict[str, StrategyFactory] = {}

    def register(self, method_id: str, factory: StrategyFactory) -> None:
        normalized = method_id.strip()
        if not normalized:
            raise ValueError("strategy method ID must be non-empty")
        if normalized in self._factories:
            raise ValueError(f"strategy is already registered: {normalized}")
        self._factories[normalized] = factory

    def create(self, method_id: str, seed: int) -> SearchStrategy:
        try:
            return self._factories[method_id](seed)
        except KeyError as error:
            raise ValueError(f"strategy is not registered: {method_id}") from error

    def method_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))


class RunArtifactState(str, Enum):
    ABSENT = "absent"
    INTERRUPTED = "interrupted"
    COMPLETE_VALID = "complete_valid"
    COMPLETE_INVALID = "complete_invalid"


@dataclass(frozen=True)
class RunArtifactInspection:
    state: RunArtifactState
    directory: Path
    detail: str

    @property
    def may_skip(self) -> bool:
        return self.state is RunArtifactState.COMPLETE_VALID

    @property
    def requires_reexecution(self) -> bool:
        return self.state in {RunArtifactState.ABSENT, RunArtifactState.INTERRUPTED}


@dataclass(frozen=True)
class ReferenceAsset:
    asset_id: str
    path: Path
    sha256: str


def verify_reference_asset(asset: ReferenceAsset) -> None:
    if not asset.path.is_file():
        raise FileNotFoundError(f"reference asset is missing: {asset.asset_id}: {asset.path}")
    digest = hashlib.sha256(asset.path.read_bytes()).hexdigest()
    if digest != asset.sha256:
        raise ValueError(f"reference asset checksum mismatch: {asset.asset_id}")


def inspect_run_artifact(directory: str | Path) -> RunArtifactInspection:
    run_directory = Path(directory)
    if not run_directory.exists():
        return RunArtifactInspection(RunArtifactState.ABSENT, run_directory, "directory absent")
    if not run_directory.is_dir():
        return RunArtifactInspection(
            RunArtifactState.COMPLETE_INVALID,
            run_directory,
            "artifact path is not a directory",
        )
    marker = run_directory / "RUN_COMPLETE.json"
    checksums = run_directory / "checksums.txt"
    if not marker.is_file():
        return RunArtifactInspection(
            RunArtifactState.INTERRUPTED,
            run_directory,
            "completion marker absent",
        )
    if not checksums.is_file():
        return RunArtifactInspection(
            RunArtifactState.COMPLETE_INVALID,
            run_directory,
            "checksum manifest absent",
        )
    try:
        verify_run_checksums(run_directory)
    except RuntimeError as error:
        return RunArtifactInspection(
            RunArtifactState.COMPLETE_INVALID,
            run_directory,
            str(error),
        )
    return RunArtifactInspection(
        RunArtifactState.COMPLETE_VALID,
        run_directory,
        "completion marker and checksums verified",
    )


def require_pending_proposal(
    proposal: CandidateProposal,
    pending: Sequence[InferenceConfig],
) -> None:
    pending_keys = {config.key for config in pending}
    if proposal.config.key not in pending_keys:
        raise ValueError(
            f"strategy proposed a key outside the pending target domain: {proposal.config.key}"
        )


def run_registered_strategy(
    registry: StrategyRegistry,
    method_id: str,
    context_id: str,
    protocol_id: str,
    space: ConfigSpace,
    configs: Sequence[InferenceConfig],
    evaluator: TargetEvaluator,
    initial_design: Sequence[InferenceConfig],
    objectives: Sequence[str],
    scales: Mapping[str, float],
    budget: int,
    seed: int,
) -> OptimizerRun:
    candidates = sorted({config.key: config for config in configs}.values(), key=lambda item: item.key)
    if not 0 < len(initial_design) < budget <= len(candidates):
        raise ValueError("registered strategy requires 0 < initial size < budget <= candidates")
    pending = {config.key: config for config in candidates}
    if len({config.key for config in initial_design}) != len(initial_design):
        raise ValueError("registered strategy initial design contains duplicate keys")
    if any(config.key not in pending for config in initial_design):
        raise ValueError("registered strategy initial design is outside the candidate domain")

    strategy = registry.create(method_id, seed)
    ledger = ObservationCostLedger(
        run_id=f"{context_id}-{method_id}-seed{seed}",
        protocol_id=protocol_id,
        context_id=context_id,
        method_id=method_id,
        seed=seed,
    )
    observed_configs: list[InferenceConfig] = []
    observed_metrics: list[dict[str, Any]] = []
    sources: list[str] = []
    errors: list[str] = []

    for config in initial_design:
        _observe_registered(
            config,
            "registered_initial_design",
            "initialization",
            evaluator,
            objectives,
            ledger,
            observed_configs,
            observed_metrics,
            sources,
            errors,
        )
        pending.pop(config.key)

    while len(observed_configs) < budget:
        proposal_context = ProposalContext(
            space=space,
            pending=tuple(sorted(pending.values(), key=lambda item: item.key)),
            observed_configs=tuple(observed_configs),
            observed_metrics=tuple(observed_metrics),
            objectives=tuple(objectives),
            scales=dict(scales),
            run_seed=seed,
            visible_target_observation_count=len(observed_configs),
        )
        proposal = strategy.propose(proposal_context)
        require_pending_proposal(proposal, proposal_context.pending)
        _observe_registered(
            proposal.config,
            proposal.source,
            "continuation",
            evaluator,
            objectives,
            ledger,
            observed_configs,
            observed_metrics,
            sources,
            errors,
        )
        pending.pop(proposal.config.key)

    trace = records_to_df(observed_configs, observed_metrics)
    trace["selection_source"] = sources
    trace["recovery_errors"] = errors
    if len(trace) != budget or trace["config_key"].astype(str).nunique() != budget:
        raise RuntimeError("registered strategy did not produce the exact unique target budget")
    return OptimizerRun(trace=trace, ledger=ledger, recovery=())


def _observe_registered(
    config: InferenceConfig,
    source: str,
    phase: str,
    evaluator: TargetEvaluator,
    objectives: Sequence[str],
    ledger: ObservationCostLedger,
    observed_configs: list[InferenceConfig],
    observed_metrics: list[dict[str, Any]],
    sources: list[str],
    errors: list[str],
) -> None:
    before = len(observed_configs)
    ledger.append(
        event_type="proposal",
        phase=phase,
        configuration_key=config.key,
        proposal_source=source,
        selection_visible=True,
        target_feedback_counted=False,
        post_hoc_access=False,
        source_history_access=False,
        recovery_event=False,
        duplicate=False,
        visible_observation_count_before=before,
        visible_observation_count_after=before,
    )
    metrics = dict(evaluator.evaluate(config))
    objective_values = {name: float(metrics[name]) for name in objectives}
    if not all(math.isfinite(value) for value in objective_values.values()):
        raise ValueError("registered evaluator returned a non-finite objective")
    ledger.append(
        event_type="target_observation",
        phase=phase,
        configuration_key=config.key,
        proposal_source=source,
        selection_visible=True,
        target_feedback_counted=True,
        post_hoc_access=False,
        source_history_access=False,
        recovery_event=False,
        duplicate=False,
        visible_observation_count_before=before,
        visible_observation_count_after=before + 1,
        objective_values=objective_values,
    )
    observed_configs.append(config)
    observed_metrics.append(metrics)
    sources.append(source)
    errors.append("")
