from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from diffconfig.config_space import ConfigSpace, InferenceConfig
from diffconfig.mixed_design import gower_distance, mixed_maximin_design


DEFAULT_OBJECTIVES = ("latency_ms", "peak_vram_gb", "lpips_score")


@dataclass(frozen=True)
class AnchorQuotas:
    ranked: int = 8
    objective_diverse: int = 6
    configuration_diverse: int = 6

    @property
    def total(self) -> int:
        return self.ranked + self.objective_diverse + self.configuration_diverse


@dataclass(frozen=True)
class AnchorSelection:
    anchors: pd.DataFrame
    ranked_order: tuple[str, ...]
    objective_diverse_order: tuple[str, ...]
    configuration_diverse_order: tuple[str, ...]


def select_ca_hapt_anchors(
    source_archive: pd.DataFrame,
    target_configs: Iterable[InferenceConfig],
    space: ConfigSpace,
    quotas: AnchorQuotas = AnchorQuotas(),
    objectives: Sequence[str] = DEFAULT_OBJECTIVES,
    target_initial_size: int = 20,
    seed: int = 42,
) -> AnchorSelection:
    target_by_key = {config.key: config for config in target_configs}
    eligible = _eligible_source(source_archive, set(target_by_key), objectives)
    if eligible.empty:
        target_fill = mixed_maximin_design(target_by_key.values(), space, target_initial_size, seed)
        frame = pd.DataFrame(
            [
                {**config.to_dict(), "config_key": config.key, "anchor_type": "target_space_filling"}
                for config in target_fill
            ]
        )
        return AnchorSelection(frame, (), (), ())

    normalized = _normalize_source_objectives(eligible, objectives)
    ranked = _ranked_order(eligible, normalized, objectives)
    objective = _objective_diverse_order(eligible, normalized, ranked, objectives)
    configuration = _configuration_diverse_order(eligible, ranked, space, objectives)

    by_key = {str(row["config_key"]): row for _, row in eligible.iterrows()}
    selected: list[dict] = []
    selected_keys: set[str] = set()
    category_specs = (
        ("ranked", ranked, quotas.ranked),
        ("objective_diverse", objective, quotas.objective_diverse),
        ("configuration_diverse", configuration, quotas.configuration_diverse),
    )
    for category, order, quota in category_specs:
        _take_unique(order, quota, category, by_key, selected, selected_keys)
    _take_unique(ranked, quotas.total - len(selected), "ranked_replenishment", by_key, selected, selected_keys)

    if len(selected) < target_initial_size:
        pending_target = [config for key, config in target_by_key.items() if key not in selected_keys]
        fill = mixed_maximin_design(pending_target, space, target_initial_size - len(selected), seed)
        for config in fill:
            selected.append(
                {**config.to_dict(), "config_key": config.key, "anchor_type": "target_space_filling"}
            )
            selected_keys.add(config.key)
    frame = pd.DataFrame(selected[:target_initial_size]).reset_index(drop=True)
    return AnchorSelection(
        anchors=frame,
        ranked_order=tuple(ranked),
        objective_diverse_order=tuple(objective),
        configuration_diverse_order=tuple(configuration),
    )


def select_random_source_anchors(
    source_archive: pd.DataFrame,
    target_keys: set[str],
    n: int,
    seed: int,
    objectives: Sequence[str] = DEFAULT_OBJECTIVES,
) -> pd.DataFrame:
    eligible = _eligible_source(source_archive, target_keys, objectives).sort_values("config_key")
    if n > len(eligible):
        raise ValueError(f"requested {n} random source anchors from {len(eligible)} eligible records")
    indices = random.Random(seed).sample(range(len(eligible)), n)
    selected = eligible.iloc[indices].copy().reset_index(drop=True)
    selected["anchor_type"] = "random_source"
    return selected


def source_only_recommendations(
    source_archive: pd.DataFrame,
    target_keys: set[str],
    n: int,
    objectives: Sequence[str] = DEFAULT_OBJECTIVES,
) -> pd.DataFrame:
    eligible = _eligible_source(source_archive, target_keys, objectives)
    normalized = _normalize_source_objectives(eligible, objectives)
    order = _ranked_order(eligible, normalized, objectives)
    by_key = eligible.set_index("config_key", drop=False)
    return by_key.loc[order[: min(n, len(order))]].reset_index(drop=True)


def select_single_view_source_anchors(
    source_archive: pd.DataFrame,
    target_configs: Iterable[InferenceConfig],
    space: ConfigSpace,
    view: str,
    n: int = 20,
    objectives: Sequence[str] = DEFAULT_OBJECTIVES,
) -> pd.DataFrame:
    target_by_key = {config.key: config for config in target_configs}
    eligible = _eligible_source(source_archive, set(target_by_key), objectives)
    if n > len(eligible):
        raise ValueError(f"requested {n} {view} anchors from {len(eligible)} eligible records")
    normalized = _normalize_source_objectives(eligible, objectives)
    ranked = _ranked_order(eligible, normalized, objectives)
    if view == "ranked":
        order = ranked
    elif view == "objective_diverse":
        order = _objective_diverse_order(eligible, normalized, ranked, objectives)
    elif view == "configuration_diverse":
        order = _configuration_diverse_order(eligible, ranked, space, objectives)
    else:
        raise ValueError(f"unknown source anchor view: {view}")
    by_key = eligible.set_index("config_key", drop=False)
    selected = by_key.loc[order[:n]].copy().reset_index(drop=True)
    selected["anchor_type"] = view
    return selected


def pareto_mask_min(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    keep = np.ones(len(matrix), dtype=bool)
    for index in range(len(matrix)):
        dominates = np.all(matrix <= matrix[index], axis=1) & np.any(matrix < matrix[index], axis=1)
        if np.any(dominates):
            keep[index] = False
    return keep


def _eligible_source(
    source: pd.DataFrame,
    target_keys: set[str],
    objectives: Sequence[str],
) -> pd.DataFrame:
    required = {"config_key", *objectives}
    missing = required - set(source.columns)
    if missing:
        raise ValueError(f"source archive is missing columns: {sorted(missing)}")
    frame = source[source["config_key"].astype(str).isin(target_keys)].copy()
    if "status" in frame:
        frame = frame[frame["status"].fillna("ok").astype(str).str.lower().eq("ok")]
    for objective in objectives:
        values = pd.to_numeric(frame[objective], errors="coerce")
        frame = frame[values.map(math.isfinite)]
    return frame.drop_duplicates("config_key").sort_values("config_key").reset_index(drop=True)


def _normalize_source_objectives(frame: pd.DataFrame, objectives: Sequence[str]) -> pd.DataFrame:
    normalized = pd.DataFrame(index=frame.index)
    for objective in objectives:
        values = frame[objective].astype(float)
        width = float(values.max() - values.min())
        normalized[objective] = 0.0 if width == 0 else (values - values.min()) / width
    return normalized


def _ranked_order(
    frame: pd.DataFrame,
    normalized: pd.DataFrame,
    objectives: Sequence[str],
) -> list[str]:
    scores = normalized[list(objectives)].mean(axis=1)
    pareto = pareto_mask_min(frame[list(objectives)].astype(float).to_numpy())
    table = pd.DataFrame(
        {
            "config_key": frame["config_key"].astype(str),
            "score": scores,
            "pareto_group": np.where(pareto, 0, 1),
        }
    )
    return table.sort_values(["pareto_group", "score", "config_key"])["config_key"].tolist()


def _objective_diverse_order(
    frame: pd.DataFrame,
    normalized: pd.DataFrame,
    ranked: list[str],
    objectives: Sequence[str],
) -> list[str]:
    keys = frame["config_key"].astype(str).tolist()
    key_to_index = {key: index for index, key in enumerate(keys)}
    pareto_indices = np.flatnonzero(pareto_mask_min(frame[list(objectives)].astype(float).to_numpy()))
    pool = sorted((keys[index] for index in pareto_indices))
    selected: list[str] = []
    for objective in objectives:
        minimum = normalized.loc[pareto_indices, objective].min()
        tied = sorted(
            keys[index]
            for index in pareto_indices
            if math.isclose(float(normalized.loc[index, objective]), float(minimum), abs_tol=1e-12)
        )
        if tied and tied[0] not in selected:
            selected.append(tied[0])
    while len(selected) < len(pool):
        remaining = [key for key in pool if key not in selected]
        if not selected:
            selected.append(min(remaining))
            continue
        scored = []
        for key in remaining:
            vector = normalized.loc[key_to_index[key], list(objectives)].to_numpy(dtype=float)
            distance = min(
                np.linalg.norm(
                    vector
                    - normalized.loc[key_to_index[chosen], list(objectives)].to_numpy(dtype=float)
                )
                for chosen in selected
            )
            scored.append((key, float(distance)))
        best = max(distance for _, distance in scored)
        selected.append(min(key for key, distance in scored if math.isclose(distance, best, abs_tol=1e-12)))
    selected.extend(key for key in ranked if key not in selected)
    return selected


def _configuration_diverse_order(
    frame: pd.DataFrame,
    ranked: list[str],
    space: ConfigSpace,
    objectives: Sequence[str],
) -> list[str]:
    configs = {
        str(row["config_key"]): InferenceConfig.from_mapping(row.to_dict())
        for _, row in frame.iterrows()
    }
    pareto = pareto_mask_min(frame[list(objectives)].astype(float).to_numpy())
    pareto_keys = set(frame.loc[pareto, "config_key"].astype(str))
    pool = [key for key in ranked if key in pareto_keys]
    pool.extend(key for key in ranked if key not in pareto_keys)
    selected = [pool[0]]
    remaining = set(pool[1:])
    nearest = {
        key: gower_distance(configs[key], configs[selected[0]], space)
        for key in remaining
    }
    while len(selected) < len(pool):
        best = max(nearest[key] for key in remaining)
        chosen = min(
            key for key in remaining if math.isclose(nearest[key], best, abs_tol=1e-12)
        )
        selected.append(chosen)
        remaining.remove(chosen)
        nearest.pop(chosen)
        for key in remaining:
            distance = gower_distance(configs[key], configs[chosen], space)
            nearest[key] = min(nearest[key], distance)
    return selected


def _take_unique(
    order: Sequence[str],
    count: int,
    category: str,
    by_key: dict[str, pd.Series],
    selected: list[dict],
    selected_keys: set[str],
) -> None:
    added = 0
    for key in order:
        if key in selected_keys or key not in by_key:
            continue
        selected.append({**by_key[key].to_dict(), "anchor_type": category})
        selected_keys.add(key)
        added += 1
        if added == count:
            break
