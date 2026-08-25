from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from diffconfig.acquisition_reference import (
    fixed_acquisition_reference_max,
    normalize_minimization_values,
)
from diffconfig.config_space import ConfigSpace, InferenceConfig
from diffconfig.observation_cost_ledger import ObservationCostLedger
from diffconfig.offline import records_to_df


GP_METHODS = {"finite_gp_ei", "parego", "qehvi"}
GP_FIT_MAXITER = 50
GP_FIT_TIMEOUT_SECONDS = 20.0


@dataclass(frozen=True)
class OptimizerRun:
    trace: pd.DataFrame
    ledger: ObservationCostLedger
    recovery: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class CandidateProposal:
    config: InferenceConfig
    source: str
    recovery_kind: str | None
    errors: tuple[dict[str, str], ...]


def run_primary_optimizer(
    method_id: str,
    context_id: str,
    protocol_id: str,
    space: ConfigSpace,
    configs: Sequence[InferenceConfig],
    evaluator: Any,
    initial_design: Sequence[InferenceConfig],
    objectives: Sequence[str],
    scales: Mapping[str, float],
    budget: int,
    seed: int,
    run_method_id: str | None = None,
    initial_source: str = "common_mixed_maximin",
    ledger: ObservationCostLedger | None = None,
) -> OptimizerRun:
    candidates = sorted({config.key: config for config in configs}.values(), key=lambda item: item.key)
    if method_id not in {"random", "structured_tpe", "structured_nsga2", *GP_METHODS}:
        raise ValueError(f"unknown primary optimizer: {method_id}")
    if len(initial_design) >= budget:
        raise ValueError("initial design must be smaller than the total budget")
    candidate_keys = {config.key for config in candidates}
    initial = list(initial_design)
    if len({config.key for config in initial}) != len(initial):
        raise ValueError("initial design contains duplicate keys")
    if any(config.key not in candidate_keys for config in initial):
        raise ValueError("initial design contains a key outside the candidate space")

    artifact_method_id = run_method_id or method_id
    if ledger is None:
        ledger = ObservationCostLedger(
            run_id=f"{context_id}-{artifact_method_id}-seed{seed}",
            protocol_id=protocol_id,
            context_id=context_id,
            method_id=artifact_method_id,
            seed=seed,
        )
    if method_id == "random":
        trace, recovery = _run_random(
            candidates, evaluator, initial, objectives, budget, seed, ledger, initial_source
        )
    elif method_id in {"structured_tpe", "structured_nsga2"}:
        trace, recovery = _run_optuna(
            method_id,
            space,
            candidates,
            evaluator,
            initial,
            objectives,
            scales,
            budget,
            seed,
            ledger,
            initial_source,
        )
    else:
        trace, recovery = _run_gp_method(
            method_id,
            space,
            candidates,
            evaluator,
            initial,
            objectives,
            scales,
            budget,
            seed,
            ledger,
            initial_source,
        )
    if len(trace) != budget or trace["config_key"].astype(str).nunique() != budget:
        raise RuntimeError(f"{method_id} did not produce {budget} unique target observations")
    return OptimizerRun(trace=trace, ledger=ledger, recovery=tuple(recovery))


def _run_random(
    candidates: list[InferenceConfig],
    evaluator: Any,
    initial: list[InferenceConfig],
    objectives: Sequence[str],
    budget: int,
    seed: int,
    ledger: ObservationCostLedger,
    initial_source: str,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    observed_configs: list[InferenceConfig] = []
    observed_metrics: list[dict[str, Any]] = []
    sources: list[str] = []
    errors: list[str] = []
    pending = {config.key: config for config in candidates}
    for config in initial:
        _observe(
            config,
            initial_source,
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
    rng = random.Random(seed + 17_000_003)
    while len(observed_configs) < budget:
        config = rng.choice(sorted(pending.values(), key=lambda item: item.key))
        _observe(
            config,
            "random",
            "continuation",
            evaluator,
            objectives,
            ledger,
            observed_configs,
            observed_metrics,
            sources,
            errors,
        )
        pending.pop(config.key)
    return _trace(observed_configs, observed_metrics, sources, errors), []


def _run_optuna(
    method_id: str,
    space: ConfigSpace,
    candidates: list[InferenceConfig],
    evaluator: Any,
    initial: list[InferenceConfig],
    objectives: Sequence[str],
    scales: Mapping[str, float],
    budget: int,
    seed: int,
    ledger: ObservationCostLedger,
    initial_source: str,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    import optuna
    from optuna.trial import TrialState

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if method_id == "structured_tpe":
        sampler = optuna.samplers.TPESampler(seed=seed)
        study = optuna.create_study(direction="minimize", sampler=sampler)
    else:
        sampler = optuna.samplers.NSGAIISampler(seed=seed, population_size=len(initial))
        study = optuna.create_study(directions=["minimize"] * len(objectives), sampler=sampler)
    for config in initial:
        study.enqueue_trial(_structured_trial_params(space, config))

    by_key = {config.key: config for config in candidates}
    pending = dict(by_key)
    observed_configs: list[InferenceConfig] = []
    observed_metrics: list[dict[str, Any]] = []
    sources: list[str] = []
    errors: list[str] = []
    recovery_rows: list[dict[str, Any]] = []
    rng = random.Random(seed + 23_000_009)
    duplicate_attempts = 0

    while len(observed_configs) < budget:
        trial = study.ask()
        config = _suggest_structured_config(trial, space)
        if config.key not in by_key or config.key not in pending:
            duplicate_attempts += 1
            ledger.append(
                event_type="duplicate_proposal",
                phase="initialization" if len(observed_configs) < len(initial) else "continuation",
                configuration_key=config.key,
                proposal_source=method_id,
                selection_visible=True,
                target_feedback_counted=False,
                post_hoc_access=False,
                source_history_access=False,
                recovery_event=False,
                duplicate=True,
                visible_observation_count_before=len(observed_configs),
                visible_observation_count_after=len(observed_configs),
            )
            study.tell(trial, state=TrialState.PRUNED)
            if duplicate_attempts >= 100:
                fallback = rng.choice(sorted(pending.values(), key=lambda item: item.key))
                study.enqueue_trial(_structured_trial_params(space, fallback))
                recovery = {
                    "iteration": len(observed_configs),
                    "recovery_kind": "duplicate_reask_exhaustion",
                    "exception_type": "DuplicateProposalLimit",
                    "exception_message": "100 duplicate or invalid Optuna proposals",
                    "selected_configuration_key": fallback.key,
                }
                recovery_rows.append(recovery)
                ledger.append(
                    event_type="recovery",
                    phase="continuation",
                    configuration_key=fallback.key,
                    proposal_source="seed_controlled_uniform_pending_key",
                    selection_visible=True,
                    target_feedback_counted=False,
                    post_hoc_access=False,
                    source_history_access=False,
                    recovery_event=True,
                    duplicate=False,
                    visible_observation_count_before=len(observed_configs),
                    visible_observation_count_after=len(observed_configs),
                    exception_type="DuplicateProposalLimit",
                    exception_message="100 duplicate or invalid Optuna proposals",
                )
                duplicate_attempts = 0
            continue

        duplicate_attempts = 0
        source = initial_source if len(observed_configs) < len(initial) else method_id
        metrics = _observe(
            config,
            source,
            "initialization" if len(observed_configs) < len(initial) else "continuation",
            evaluator,
            objectives,
            ledger,
            observed_configs,
            observed_metrics,
            sources,
            errors,
        )
        pending.pop(config.key)
        if method_id == "structured_tpe":
            study.tell(trial, _scalar_min(metrics, objectives, scales))
        else:
            study.tell(trial, [_metric(metrics, objective) for objective in objectives])
    return _trace(observed_configs, observed_metrics, sources, errors), recovery_rows


def _run_gp_method(
    method_id: str,
    space: ConfigSpace,
    candidates: list[InferenceConfig],
    evaluator: Any,
    initial: list[InferenceConfig],
    objectives: Sequence[str],
    scales: Mapping[str, float],
    budget: int,
    seed: int,
    ledger: ObservationCostLedger,
    initial_source: str,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    observed_configs: list[InferenceConfig] = []
    observed_metrics: list[dict[str, Any]] = []
    sources: list[str] = []
    error_columns: list[str] = []
    recovery_rows: list[dict[str, Any]] = []
    pending = {config.key: config for config in candidates}
    rng = random.Random(seed + 31_000_013)
    for config in initial:
        _observe(
            config,
            initial_source,
            "initialization",
            evaluator,
            objectives,
            ledger,
            observed_configs,
            observed_metrics,
            sources,
            error_columns,
        )
        pending.pop(config.key)

    while len(observed_configs) < budget:
        proposal = _propose_gp_candidate(
            method_id,
            space,
            observed_configs,
            observed_metrics,
            sorted(pending.values(), key=lambda item: item.key),
            objectives,
            scales,
            seed * 1000 + len(observed_configs),
            rng,
        )
        if proposal.recovery_kind is not None:
            row = {
                "iteration": len(observed_configs),
                "recovery_kind": proposal.recovery_kind,
                "errors": list(proposal.errors),
                "selected_configuration_key": proposal.config.key,
            }
            recovery_rows.append(row)
            last_error = proposal.errors[-1] if proposal.errors else {}
            ledger.append(
                event_type="recovery",
                phase="continuation",
                configuration_key=proposal.config.key,
                proposal_source=proposal.source,
                selection_visible=True,
                target_feedback_counted=False,
                post_hoc_access=False,
                source_history_access=False,
                recovery_event=True,
                duplicate=False,
                visible_observation_count_before=len(observed_configs),
                visible_observation_count_after=len(observed_configs),
                exception_type=last_error.get("exception_type"),
                exception_message=last_error.get("exception_message"),
                metadata={"recovery_kind": proposal.recovery_kind, "errors": list(proposal.errors)},
            )
        error_text = " | ".join(
            f"{item['exception_type']}: {item['exception_message']}" for item in proposal.errors
        )
        _observe(
            proposal.config,
            proposal.source,
            "continuation",
            evaluator,
            objectives,
            ledger,
            observed_configs,
            observed_metrics,
            sources,
            error_columns,
            error_text=error_text,
        )
        pending.pop(proposal.config.key)
    return _trace(observed_configs, observed_metrics, sources, error_columns), recovery_rows


def _propose_gp_candidate(
    method_id: str,
    space: ConfigSpace,
    observed_configs: list[InferenceConfig],
    observed_metrics: list[dict[str, Any]],
    pending: list[InferenceConfig],
    objectives: Sequence[str],
    scales: Mapping[str, float],
    acquisition_seed: int,
    rng: random.Random,
) -> CandidateProposal:
    errors: list[dict[str, str]] = []
    for attempt, jitter in enumerate((None, 1.0e-4)):
        try:
            config = _select_gp_acquisition(
                method_id,
                space,
                observed_configs,
                observed_metrics,
                pending,
                objectives,
                scales,
                acquisition_seed,
                jitter,
            )
            recovery_kind = "jitter_retry_success" if attempt else None
            return CandidateProposal(config, method_id, recovery_kind, tuple(errors))
        except Exception as error:
            errors.append(
                {
                    "exception_type": type(error).__name__,
                    "exception_message": str(error)[:500],
                    "failed_stage": "primary_fit" if attempt == 0 else "jitter_retry",
                }
            )
    config = rng.choice(pending)
    return CandidateProposal(config, "random_recovery", "uniform_pending_fallback", tuple(errors))


def _select_gp_acquisition(
    method_id: str,
    space: ConfigSpace,
    observed_configs: list[InferenceConfig],
    observed_metrics: list[dict[str, Any]],
    pending: list[InferenceConfig],
    objectives: Sequence[str],
    scales: Mapping[str, float],
    acquisition_seed: int,
    jitter: float | None,
) -> InferenceConfig:
    import torch

    torch.manual_seed(acquisition_seed)
    x_observed = torch.tensor([space.encode(config) for config in observed_configs], dtype=torch.double)
    raw_min = np.asarray(
        [[_metric(metrics, objective) for objective in objectives] for metrics in observed_metrics],
        dtype=float,
    )
    normalized_min = normalize_minimization_values(raw_min, objectives, scales)
    y_max = torch.tensor(-normalized_min, dtype=torch.double)
    y_mean = y_max.mean(dim=0, keepdim=True)
    y_stddev = y_max.std(dim=0, keepdim=True).clamp_min(1e-8)
    y_standardized = (y_max - y_mean) / y_stddev
    x_pending = torch.tensor([space.encode(config) for config in pending], dtype=torch.double)

    if method_id == "finite_gp_ei":
        fixed_scale_scalar = y_max.mean(dim=1, keepdim=True)
        scalar_mean = fixed_scale_scalar.mean(dim=0, keepdim=True)
        scalar_stddev = fixed_scale_scalar.std(dim=0, keepdim=True).clamp_min(1e-8)
        scalar = (fixed_scale_scalar - scalar_mean) / scalar_stddev
        model = _fit_single_gp(x_observed, scalar, jitter)
        acquisition = _single_output_ei(model, scalar.max(), acquisition_seed)
    else:
        model = _fit_model_list(x_observed, y_standardized, jitter)
        if method_id == "parego":
            acquisition = _parego_acquisition(model, y_standardized, acquisition_seed)
        elif method_id == "qehvi":
            raw_reference = fixed_acquisition_reference_max(objectives, scales)
            standardized_reference = (
                torch.tensor(raw_reference, dtype=torch.double) - y_mean.squeeze(0)
            ) / y_stddev.squeeze(0)
            acquisition = _qehvi_acquisition(
                model, y_standardized, standardized_reference, acquisition_seed
            )
        else:
            raise ValueError(f"unsupported GP method: {method_id}")
    with torch.no_grad():
        values = acquisition(x_pending.unsqueeze(1)).reshape(-1)
    if not torch.isfinite(values).any():
        raise RuntimeError("acquisition returned no finite values")
    finite = torch.where(torch.isfinite(values), values, torch.tensor(float("-inf"), dtype=values.dtype))
    index = int(torch.argmax(finite).item())
    return pending[index]


def _fit_single_gp(train_x, train_y, jitter: float | None):
    from botorch.models import SingleTaskGP
    from gpytorch import settings
    from gpytorch.kernels import MaternKernel, ScaleKernel
    from gpytorch.mlls import ExactMarginalLogLikelihood

    covariance = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=train_x.shape[-1]))
    model = SingleTaskGP(train_x, train_y, covar_module=covariance)
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    if jitter is None:
        _fit_mll_once(mll)
    else:
        with settings.cholesky_jitter(jitter):
            _fit_mll_once(mll)
    return model


def _fit_model_list(train_x, train_y, jitter: float | None):
    from botorch.models import ModelListGP, SingleTaskGP
    from gpytorch import settings
    from gpytorch.kernels import MaternKernel, ScaleKernel
    from gpytorch.mlls import SumMarginalLogLikelihood

    models = []
    for index in range(train_y.shape[-1]):
        covariance = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=train_x.shape[-1]))
        models.append(SingleTaskGP(train_x, train_y[:, index : index + 1], covar_module=covariance))
    model = ModelListGP(*models)
    mll = SumMarginalLogLikelihood(model.likelihood, model)
    if jitter is None:
        _fit_mll_once(mll)
    else:
        with settings.cholesky_jitter(jitter):
            _fit_mll_once(mll)
    return model


def _fit_mll_once(mll) -> None:
    from botorch.optim.fit import fit_gpytorch_mll_scipy

    result = fit_gpytorch_mll_scipy(
        mll,
        options={"maxiter": GP_FIT_MAXITER},
        timeout_sec=GP_FIT_TIMEOUT_SECONDS,
    )
    if not math.isfinite(float(result.fval)):
        raise RuntimeError(f"GP fitting returned a non-finite objective with status {result.status}")
    mll.eval()


def _single_output_ei(model, best_f, seed: int):
    import torch
    from botorch.acquisition.monte_carlo import qExpectedImprovement
    from botorch.sampling.normal import SobolQMCNormalSampler

    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([128]), seed=seed)
    return qExpectedImprovement(model=model, best_f=best_f, sampler=sampler)


def _parego_acquisition(model, observed_y, seed: int):
    import torch
    from botorch.acquisition.monte_carlo import qExpectedImprovement
    from botorch.acquisition.objective import GenericMCObjective
    from botorch.sampling.normal import SobolQMCNormalSampler
    from botorch.utils.multi_objective.scalarization import get_chebyshev_scalarization

    weights = np.random.default_rng(seed).dirichlet(np.ones(observed_y.shape[-1]))
    scalarization = get_chebyshev_scalarization(
        weights=torch.tensor(weights, dtype=torch.double),
        Y=observed_y,
    )
    objective = GenericMCObjective(lambda samples, X=None: scalarization(samples))
    best_f = scalarization(observed_y).max()
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([128]), seed=seed)
    return qExpectedImprovement(model=model, best_f=best_f, sampler=sampler, objective=objective)


def _qehvi_acquisition(model, observed_y, reference, seed: int):
    import torch
    from botorch.acquisition.multi_objective.monte_carlo import qExpectedHypervolumeImprovement
    from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
    from botorch.sampling.normal import SobolQMCNormalSampler
    from botorch.utils.multi_objective.box_decompositions import FastNondominatedPartitioning

    partitioning = FastNondominatedPartitioning(ref_point=reference, Y=observed_y)
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([128]), seed=seed)
    return qExpectedHypervolumeImprovement(
        model=model,
        ref_point=reference.tolist(),
        partitioning=partitioning,
        sampler=sampler,
        objective=IdentityMCMultiOutputObjective(outcomes=list(range(observed_y.shape[-1]))),
    )


def _observe(
    config: InferenceConfig,
    source: str,
    phase: str,
    evaluator: Any,
    objectives: Sequence[str],
    ledger: ObservationCostLedger,
    observed_configs: list[InferenceConfig],
    observed_metrics: list[dict[str, Any]],
    sources: list[str],
    errors: list[str],
    error_text: str = "",
) -> dict[str, Any]:
    count_before = len(observed_configs)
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
        visible_observation_count_before=count_before,
        visible_observation_count_after=count_before,
    )
    metrics = evaluator.evaluate(config)
    objective_values = {objective: _metric(metrics, objective) for objective in objectives}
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
        visible_observation_count_before=count_before,
        visible_observation_count_after=count_before + 1,
        objective_values=objective_values,
    )
    observed_configs.append(config)
    observed_metrics.append(metrics)
    sources.append(source)
    errors.append(error_text)
    return metrics


def _trace(
    configs: list[InferenceConfig],
    metrics: list[dict[str, Any]],
    sources: list[str],
    errors: list[str],
) -> pd.DataFrame:
    frame = records_to_df(configs, metrics)
    frame["selection_source"] = sources
    frame["recovery_errors"] = errors
    return frame


def _metric(metrics: Mapping[str, Any], objective: str) -> float:
    value = float(metrics.get(objective, float("inf")))
    if not math.isfinite(value):
        raise ValueError(f"non-finite objective {objective}")
    return value


def _scalar_min(
    metrics: Mapping[str, Any],
    objectives: Sequence[str],
    scales: Mapping[str, float],
) -> float:
    return float(np.mean([_metric(metrics, objective) / float(scales[objective]) for objective in objectives]))


def _structured_trial_params(space: ConfigSpace, config: InferenceConfig) -> dict[str, int | str]:
    params: dict[str, int | str] = {
        "num_steps_index": space.values["num_steps"].index(config.num_steps),
        "cfg_scale_index": space.values["cfg_scale"].index(config.cfg_scale),
        "scheduler": config.scheduler,
        "dtype": config.dtype,
        "attn_impl": config.attn_impl,
    }
    if "image_size" in space.values:
        params["image_size_index"] = space.values["image_size"].index(config.image_size)
    return params


def _suggest_structured_config(trial, space: ConfigSpace) -> InferenceConfig:
    values = space.values
    mapping: dict[str, Any] = {
        "num_steps": values["num_steps"][
            trial.suggest_int("num_steps_index", 0, len(values["num_steps"]) - 1)
        ],
        "cfg_scale": values["cfg_scale"][
            trial.suggest_int("cfg_scale_index", 0, len(values["cfg_scale"]) - 1)
        ],
        "scheduler": trial.suggest_categorical("scheduler", values["scheduler"]),
        "dtype": trial.suggest_categorical("dtype", values["dtype"]),
        "attn_impl": trial.suggest_categorical("attn_impl", values["attn_impl"]),
    }
    if "image_size" in values:
        mapping["image_size"] = values["image_size"][
            trial.suggest_int("image_size_index", 0, len(values["image_size"]) - 1)
        ]
    return InferenceConfig.from_mapping(mapping)
