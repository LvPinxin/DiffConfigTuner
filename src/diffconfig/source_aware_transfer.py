from __future__ import annotations

import math
import random
import time
import warnings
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
from diffconfig.primary_optimizers import CandidateProposal


GP_FIT_MAXITER = 50
GP_FIT_ELAPSED_LIMIT_SECONDS = 20.0
QEHVI_MONTE_CARLO_SAMPLES = 128


@dataclass(frozen=True)
class SourceAwareRun:
    trace: pd.DataFrame
    ledger: ObservationCostLedger
    recovery: tuple[dict[str, Any], ...]
    model_diagnostics: tuple[dict[str, Any], ...]


def eligible_source_archive(
    source_grid: pd.DataFrame,
    target_keys: set[str],
    objectives: Sequence[str],
) -> pd.DataFrame:
    required = {"config_key", *objectives}
    missing = required - set(source_grid.columns)
    if missing:
        raise ValueError(f"source archive is missing columns: {sorted(missing)}")
    frame = source_grid[source_grid["config_key"].astype(str).isin(target_keys)].copy()
    if "status" in frame:
        frame = frame[frame["status"].fillna("ok").astype(str).str.lower().eq("ok")]
    for objective in objectives:
        values = pd.to_numeric(frame[objective], errors="coerce")
        frame = frame[values.map(math.isfinite)]
    return frame.drop_duplicates("config_key").sort_values("config_key").reset_index(drop=True)


def append_source_history_accesses(
    ledger: ObservationCostLedger,
    source_archive: pd.DataFrame,
    objectives: Sequence[str],
) -> None:
    if any(event.source_history_access for event in ledger.events):
        raise ValueError("source history has already been appended to this ledger")
    for row in source_archive.sort_values("config_key").to_dict(orient="records"):
        ledger.append(
            event_type="source_archive_read",
            phase="initialization",
            configuration_key=str(row["config_key"]),
            proposal_source="source_prior_exact_key_lookup",
            selection_visible=True,
            target_feedback_counted=False,
            post_hoc_access=False,
            source_history_access=True,
            recovery_event=False,
            duplicate=False,
            visible_observation_count_before=0,
            visible_observation_count_after=0,
            objective_values={name: float(row[name]) for name in objectives},
        )


def source_prior_frame(
    source_archive: pd.DataFrame,
    target_configs: Sequence[InferenceConfig],
    objectives: Sequence[str],
) -> pd.DataFrame:
    source = eligible_source_archive(
        source_archive,
        {config.key for config in target_configs},
        objectives,
    )
    by_key = source.set_index(source["config_key"].astype(str), drop=False)
    missing = sorted(config.key for config in target_configs if config.key not in by_key.index)
    if missing:
        raise ValueError(f"source prior is missing {len(missing)} target keys: {missing[:5]}")
    rows = []
    for config in sorted(target_configs, key=lambda item: item.key):
        row = by_key.loc[config.key]
        rows.append(
            {
                "config_key": config.key,
                **config.to_dict(),
                **{f"source_{name}": float(row[name]) for name in objectives},
            }
        )
    return pd.DataFrame(rows)


def run_source_prior_residual_qehvi(
    context_id: str,
    protocol_id: str,
    space: ConfigSpace,
    target_configs: Sequence[InferenceConfig],
    source_archive: pd.DataFrame,
    target_evaluator: Any,
    initial_design: Sequence[InferenceConfig],
    objectives: Sequence[str],
    scales: Mapping[str, float],
    budget: int,
    seed: int,
    ledger: ObservationCostLedger | None = None,
) -> SourceAwareRun:
    candidates = sorted(
        {config.key: config for config in target_configs}.values(), key=lambda item: item.key
    )
    if len(initial_design) >= budget:
        raise ValueError("initial design must be smaller than the target budget")
    if len({config.key for config in initial_design}) != len(initial_design):
        raise ValueError("initial design contains duplicate keys")
    candidate_keys = {config.key for config in candidates}
    if any(config.key not in candidate_keys for config in initial_design):
        raise ValueError("initial design contains a key outside the target candidate set")

    prior = source_prior_frame(source_archive, candidates, objectives)
    if len(prior) != len(candidates):
        raise ValueError("source prior and target candidate counts differ")
    if ledger is None:
        ledger = ObservationCostLedger(
            run_id=f"{context_id}-source-prior-residual-gp-qehvi-seed{seed}",
            protocol_id=protocol_id,
            context_id=context_id,
            method_id="source_prior_residual_gp_qehvi",
            seed=seed,
        )
    append_source_history_accesses(ledger, source_archive, objectives)

    observed_configs: list[InferenceConfig] = []
    observed_metrics: list[dict[str, Any]] = []
    selection_sources: list[str] = []
    error_columns: list[str] = []
    recovery_rows: list[dict[str, Any]] = []
    model_diagnostics: list[dict[str, Any]] = []
    pending = {config.key: config for config in candidates}
    rng = random.Random(seed + 41_000_021)

    for config in initial_design:
        _observe_target(
            config,
            "target_mixed_maximin",
            "initialization",
            target_evaluator,
            objectives,
            ledger,
            observed_configs,
            observed_metrics,
            selection_sources,
            error_columns,
        )
        pending.pop(config.key)

    while len(observed_configs) < budget:
        proposal = _propose_source_prior_candidate(
            space=space,
            all_candidates=candidates,
            source_prior=prior,
            observed_configs=observed_configs,
            observed_metrics=observed_metrics,
            pending=sorted(pending.values(), key=lambda item: item.key),
            objectives=objectives,
            scales=scales,
            acquisition_seed=seed * 1000 + len(observed_configs),
            rng=rng,
        )
        diagnostic = {
            "target_observation_count_before": len(observed_configs),
            "selected_configuration_key": proposal.config.key,
            "proposal_source": proposal.source,
            "recovery_kind": proposal.recovery_kind,
            "errors": list(proposal.errors),
        }
        model_diagnostics.append(diagnostic)
        if proposal.config.key not in pending:
            raise RuntimeError("source-aware proposer returned a non-pending target key")
        if proposal.recovery_kind is not None:
            recovery_rows.append(diagnostic)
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
            f"{row['exception_type']}: {row['exception_message']}" for row in proposal.errors
        )
        _observe_target(
            proposal.config,
            proposal.source,
            "continuation",
            target_evaluator,
            objectives,
            ledger,
            observed_configs,
            observed_metrics,
            selection_sources,
            error_columns,
            error_text,
        )
        pending.pop(proposal.config.key)

    trace = _trace(observed_configs, observed_metrics, selection_sources, error_columns)
    if len(trace) != budget or trace["config_key"].astype(str).nunique() != budget:
        raise RuntimeError("source-aware transfer did not reach the exact unique target budget")
    return SourceAwareRun(
        trace=trace,
        ledger=ledger,
        recovery=tuple(recovery_rows),
        model_diagnostics=tuple(model_diagnostics),
    )


def _propose_source_prior_candidate(
    space: ConfigSpace,
    all_candidates: list[InferenceConfig],
    source_prior: pd.DataFrame,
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
            config = _select_source_prior_acquisition(
                space,
                all_candidates,
                source_prior,
                observed_configs,
                observed_metrics,
                pending,
                objectives,
                scales,
                acquisition_seed,
                jitter,
            )
            recovery_kind = "jitter_retry_success" if attempt else None
            return CandidateProposal(
                config=config,
                source="source_prior_residual_gp_qehvi",
                recovery_kind=recovery_kind,
                errors=tuple(errors),
            )
        except Exception as error:
            errors.append(
                {
                    "exception_type": type(error).__name__,
                    "exception_message": str(error)[:500],
                    "failed_stage": "primary_fit" if attempt == 0 else "jitter_retry",
                }
            )
    return CandidateProposal(
        config=rng.choice(pending),
        source="source_prior_seeded_recovery",
        recovery_kind="uniform_pending_fallback",
        errors=tuple(errors),
    )


def _select_source_prior_acquisition(
    space: ConfigSpace,
    all_candidates: list[InferenceConfig],
    source_prior: pd.DataFrame,
    observed_configs: list[InferenceConfig],
    observed_metrics: list[dict[str, Any]],
    pending: list[InferenceConfig],
    objectives: Sequence[str],
    scales: Mapping[str, float],
    acquisition_seed: int,
    jitter: float | None,
) -> InferenceConfig:
    x_observed = np.asarray([space.encode(config) for config in observed_configs], dtype=float)
    raw_target_min = np.asarray(
        [[_metric(row, objective) for objective in objectives] for row in observed_metrics],
        dtype=float,
    )
    target_y_max = -normalize_minimization_values(raw_target_min, objectives, scales)
    target_mean = target_y_max.mean(axis=0, keepdims=True)
    target_std = target_y_max.std(axis=0, ddof=1, keepdims=True)
    target_std = np.maximum(target_std, 1.0e-8)
    target_y_standardized = (target_y_max - target_mean) / target_std

    prior_by_key = source_prior.set_index("config_key", drop=False)
    raw_source_min = np.asarray(
        [
            [float(prior_by_key.loc[config.key, f"source_{objective}"]) for objective in objectives]
            for config in all_candidates
        ],
        dtype=float,
    )
    source_y_max = -normalize_minimization_values(raw_source_min, objectives, scales)
    source_prior_standardized = (source_y_max - target_mean) / target_std
    all_indices = {config.key: index for index, config in enumerate(all_candidates)}
    observed_indices = np.asarray([all_indices[config.key] for config in observed_configs])
    pending_indices = np.asarray([all_indices[config.key] for config in pending])
    observed_prior = source_prior_standardized[observed_indices]
    pending_prior = source_prior_standardized[pending_indices]
    residuals = target_y_standardized - observed_prior
    x_pending = np.asarray([space.encode(config) for config in pending], dtype=float)
    alpha = 1.0e-10 if jitter is None else float(jitter)
    means, standard_deviations = _fit_predict_residual_models(
        x_observed,
        residuals,
        x_pending,
        alpha=alpha,
        seed=acquisition_seed,
    )
    predictive_means = pending_prior + means

    raw_reference = fixed_acquisition_reference_max(objectives, scales)
    standardized_reference = (raw_reference - target_mean.squeeze(0)) / target_std.squeeze(0)
    values = _finite_candidate_qehvi(
        target_y_standardized,
        standardized_reference,
        predictive_means,
        standard_deviations,
        acquisition_seed,
    )
    if not np.isfinite(values).any():
        raise RuntimeError("source-aware acquisition returned no finite values")
    finite = np.where(np.isfinite(values), values, -np.inf)
    return pending[int(np.argmax(finite))]


def _fit_predict_residual_models(
    train_x: np.ndarray,
    residuals: np.ndarray,
    pending_x: np.ndarray,
    alpha: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    from scipy.optimize import minimize
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    def optimizer(objective, initial_theta, bounds):
        result = minimize(
            objective,
            initial_theta,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": GP_FIT_MAXITER},
        )
        return result.x, float(result.fun)

    means = []
    standard_deviations = []
    started = time.monotonic()
    for index in range(residuals.shape[1]):
        dimensions = train_x.shape[1]
        kernel = ConstantKernel(1.0, (1.0e-3, 1.0e3)) * Matern(
            length_scale=np.ones(dimensions),
            length_scale_bounds=(1.0e-2, 1.0e2),
            nu=2.5,
        ) + WhiteKernel(noise_level=max(alpha, 1.0e-8), noise_level_bounds=(1.0e-8, 1.0e-2))
        model = GaussianProcessRegressor(
            kernel=kernel,
            alpha=alpha,
            optimizer=optimizer,
            normalize_y=False,
            n_restarts_optimizer=0,
            random_state=seed + index,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(train_x, residuals[:, index])
        mean, std = model.predict(pending_x, return_std=True)
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise RuntimeError("residual GP returned non-finite predictions")
        means.append(mean)
        standard_deviations.append(np.maximum(std, 1.0e-12))
    elapsed = time.monotonic() - started
    if elapsed > GP_FIT_ELAPSED_LIMIT_SECONDS:
        raise TimeoutError(
            f"residual GP fitting took {elapsed:.3f}s; limit is {GP_FIT_ELAPSED_LIMIT_SECONDS:.3f}s"
        )
    return np.column_stack(means), np.column_stack(standard_deviations)


def _finite_candidate_qehvi(
    observed_y_max: np.ndarray,
    reference_max: np.ndarray,
    predictive_means: np.ndarray,
    predictive_standard_deviations: np.ndarray,
    seed: int,
) -> np.ndarray:
    import torch
    from botorch.acquisition.multi_objective.monte_carlo import (
        qExpectedHypervolumeImprovement,
    )
    from botorch.exceptions.warnings import NumericsWarning
    from botorch.models.model import Model
    from botorch.posteriors.gpytorch import GPyTorchPosterior
    from botorch.sampling.normal import SobolQMCNormalSampler
    from botorch.utils.multi_objective.box_decompositions.non_dominated import (
        FastNondominatedPartitioning,
    )
    from gpytorch.distributions import MultitaskMultivariateNormal, MultivariateNormal

    observed = np.asarray(observed_y_max, dtype=float)
    reference = np.asarray(reference_max, dtype=float)
    means = np.asarray(predictive_means, dtype=float)
    standard_deviations = np.asarray(predictive_standard_deviations, dtype=float)
    if observed.ndim != 2 or means.ndim != 2 or standard_deviations.shape != means.shape:
        raise ValueError("invalid posterior arrays for finite-candidate qEHVI")
    if observed.shape[1] != means.shape[1] or reference.shape != (means.shape[1],):
        raise ValueError("objective dimension mismatch in finite-candidate qEHVI")
    if not all(np.isfinite(value).all() for value in (observed, reference, means, standard_deviations)):
        raise ValueError("non-finite posterior values in finite-candidate qEHVI")
    if np.any(standard_deviations <= 0.0):
        raise ValueError("posterior standard deviations must be positive")

    class IndexedIndependentGaussian(Model):
        def __init__(self, posterior_means: np.ndarray, posterior_stds: np.ndarray):
            super().__init__()
            self.register_buffer(
                "_posterior_means", torch.as_tensor(posterior_means, dtype=torch.double)
            )
            self.register_buffer(
                "_posterior_variances",
                torch.as_tensor(posterior_stds, dtype=torch.double).square(),
            )

        @property
        def num_outputs(self) -> int:
            return int(self._posterior_means.shape[-1])

        @property
        def batch_shape(self) -> torch.Size:
            return torch.Size()

        def posterior(
            self,
            X: torch.Tensor,
            output_indices: list[int] | None = None,
            observation_noise: bool | torch.Tensor = False,
            posterior_transform: Any | None = None,
        ) -> GPyTorchPosterior:
            del observation_noise
            indices = X[..., 0].round().long()
            posterior_mean = self._posterior_means[indices]
            posterior_variance = self._posterior_variances[indices]
            if output_indices is not None:
                posterior_mean = posterior_mean[..., output_indices]
                posterior_variance = posterior_variance[..., output_indices]
            batch_mvn = MultivariateNormal(
                posterior_mean.transpose(-1, -2),
                covariance_matrix=torch.diag_embed(posterior_variance.transpose(-1, -2)),
            )
            posterior = GPyTorchPosterior(
                MultitaskMultivariateNormal.from_batch_mvn(batch_mvn, task_dim=-1)
            )
            return posterior if posterior_transform is None else posterior_transform(posterior)

    observed_tensor = torch.as_tensor(observed, dtype=torch.double)
    reference_tensor = torch.as_tensor(reference, dtype=torch.double)
    partitioning = FastNondominatedPartitioning(
        ref_point=reference_tensor,
        Y=observed_tensor,
    )
    sampler = SobolQMCNormalSampler(
        sample_shape=torch.Size([QEHVI_MONTE_CARLO_SAMPLES]),
        seed=seed,
    )
    model = IndexedIndependentGaussian(means, standard_deviations)
    candidate_indices = torch.arange(len(means), dtype=torch.double).reshape(-1, 1, 1)
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore", NumericsWarning)
        acquisition = qExpectedHypervolumeImprovement(
            model=model,
            ref_point=reference.tolist(),
            partitioning=partitioning,
            sampler=sampler,
        )
        scores = acquisition(candidate_indices)
    return scores.detach().cpu().numpy().astype(float, copy=False)


def _observe_target(
    config: InferenceConfig,
    source: str,
    phase: str,
    evaluator: Any,
    objectives: Sequence[str],
    ledger: ObservationCostLedger,
    observed_configs: list[InferenceConfig],
    observed_metrics: list[dict[str, Any]],
    selection_sources: list[str],
    error_columns: list[str],
    error_text: str = "",
) -> None:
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
    selection_sources.append(source)
    error_columns.append(error_text)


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
