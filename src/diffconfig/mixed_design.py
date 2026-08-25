from __future__ import annotations

import math
import random
from dataclasses import dataclass
from statistics import mean
from typing import Iterable

from diffconfig.config_space import ConfigSpace, InferenceConfig


@dataclass(frozen=True)
class DesignDiagnostics:
    selected_keys: tuple[str, ...]
    ordered_variable_ranges: dict[str, tuple[float, float]]
    categorical_level_counts: dict[str, dict[str, int]]
    minimum_pairwise_distance: float
    mean_nearest_neighbor_distance: float
    random_design_mean_nearest_neighbor_distance: float


def gower_distance(
    left: InferenceConfig,
    right: InferenceConfig,
    space: ConfigSpace,
) -> float:
    distances: list[float] = []
    distances.append(_ordered_distance(left.num_steps, right.num_steps, space.values["num_steps"]))
    distances.append(_ordered_distance(left.cfg_scale, right.cfg_scale, space.values["cfg_scale"]))
    distances.append(float(left.scheduler != right.scheduler))
    distances.append(float(left.dtype != right.dtype))
    distances.append(float(left.attn_impl != right.attn_impl))
    if "image_size" in space.values:
        left_size = left.image_size if left.image_size is not None else min(space.values["image_size"])
        right_size = right.image_size if right.image_size is not None else min(space.values["image_size"])
        distances.append(_ordered_distance(left_size, right_size, space.values["image_size"]))
    return float(mean(distances))


def mixed_maximin_design(
    configs: Iterable[InferenceConfig],
    space: ConfigSpace,
    n: int,
    seed: int,
) -> list[InferenceConfig]:
    candidates = sorted({cfg.key: cfg for cfg in configs}.values(), key=lambda cfg: cfg.key)
    if n <= 0 or not candidates:
        return []
    target = min(n, len(candidates))
    first_index = random.Random(seed).randrange(len(candidates))
    selected = [candidates[first_index]]
    selected_keys = {selected[0].key}

    while len(selected) < target:
        scores: list[tuple[InferenceConfig, float]] = []
        for candidate in candidates:
            if candidate.key in selected_keys:
                continue
            distance = min(gower_distance(candidate, chosen, space) for chosen in selected)
            scores.append((candidate, distance))
        best_distance = max(score for _, score in scores)
        tied = [cfg for cfg, score in scores if math.isclose(score, best_distance, rel_tol=0.0, abs_tol=1e-12)]
        chosen = min(tied, key=lambda cfg: cfg.key)
        selected.append(chosen)
        selected_keys.add(chosen.key)
    return selected


def design_diagnostics(
    selected: Iterable[InferenceConfig],
    space: ConfigSpace,
    candidate_pool: Iterable[InferenceConfig],
    seed: int,
    random_replicates: int = 100,
) -> DesignDiagnostics:
    selected_list = list(selected)
    candidates = sorted({cfg.key: cfg for cfg in candidate_pool}.values(), key=lambda cfg: cfg.key)
    ordered_ranges = {
        "num_steps": _observed_range(cfg.num_steps for cfg in selected_list),
        "cfg_scale": _observed_range(cfg.cfg_scale for cfg in selected_list),
    }
    if "image_size" in space.values:
        ordered_ranges["image_size"] = _observed_range(
            cfg.image_size if cfg.image_size is not None else min(space.values["image_size"])
            for cfg in selected_list
        )
    categorical_counts = {
        name: {
            str(level): sum(getattr(cfg, name) == level for cfg in selected_list)
            for level in space.values[name]
        }
        for name in ("scheduler", "dtype", "attn_impl")
    }
    minimum, nearest_mean = _distance_summary(selected_list, space)

    rng = random.Random(seed + 1_000_003)
    random_nearest: list[float] = []
    sample_size = min(len(selected_list), len(candidates))
    for _ in range(max(1, random_replicates)):
        sample = rng.sample(candidates, sample_size)
        _, sample_nearest = _distance_summary(sample, space)
        random_nearest.append(sample_nearest)
    return DesignDiagnostics(
        selected_keys=tuple(cfg.key for cfg in selected_list),
        ordered_variable_ranges=ordered_ranges,
        categorical_level_counts=categorical_counts,
        minimum_pairwise_distance=minimum,
        mean_nearest_neighbor_distance=nearest_mean,
        random_design_mean_nearest_neighbor_distance=float(mean(random_nearest)),
    )


def _ordered_distance(left: float, right: float, values: Iterable[float]) -> float:
    numeric = [float(value) for value in values]
    width = max(numeric) - min(numeric)
    if width == 0:
        return 0.0
    return abs(float(left) - float(right)) / width


def _distance_summary(configs: list[InferenceConfig], space: ConfigSpace) -> tuple[float, float]:
    if len(configs) < 2:
        return 0.0, 0.0
    nearest = []
    all_distances = []
    for index, config in enumerate(configs):
        distances = [
            gower_distance(config, other, space)
            for other_index, other in enumerate(configs)
            if other_index != index
        ]
        nearest.append(min(distances))
        all_distances.extend(distances)
    return float(min(all_distances)), float(mean(nearest))


def _observed_range(values: Iterable[float]) -> tuple[float, float]:
    numeric = [float(value) for value in values]
    if not numeric:
        return (float("nan"), float("nan"))
    return (min(numeric), max(numeric))
