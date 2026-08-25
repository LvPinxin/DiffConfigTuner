from __future__ import annotations

import itertools
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml


SCHEDULERS = ("ddim", "dpmpp_2m", "euler", "lcm")
DTYPES = ("fp16", "bf16")
ATTN_IMPLS = ("xformers", "flash_attn", "sdpa", "vanilla")
BASE_PARAM_NAMES = ("num_steps", "cfg_scale", "scheduler", "dtype", "attn_impl")
OPTIONAL_PARAM_NAMES = ("image_size",)


@dataclass(frozen=True)
class InferenceConfig:
    num_steps: int
    cfg_scale: float
    scheduler: str
    dtype: str
    attn_impl: str
    image_size: int | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if data.get("image_size") is None:
            data.pop("image_size", None)
        return data

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "InferenceConfig":
        image_size = data.get("image_size")
        if image_size is not None and str(image_size).lower() not in {"", "nan", "none"}:
            image_size = int(float(image_size))
        else:
            image_size = None
        return cls(
            num_steps=int(data["num_steps"]),
            cfg_scale=float(data["cfg_scale"]),
            scheduler=str(data["scheduler"]).lower(),
            dtype=str(data["dtype"]).lower(),
            attn_impl=str(data["attn_impl"]).lower(),
            image_size=image_size,
        )

    @property
    def key(self) -> str:
        return config_key(self)


@dataclass
class HardwareCapability:
    name: str = "unknown"
    supports_bf16: bool = True
    has_xformers: bool = True
    has_flash_attn: bool = True
    supports_flash_attn: bool = True
    vram_gb: float | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "HardwareCapability":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls(**data)


@dataclass
class ModelCapability:
    name: str = "unknown"
    supports_lcm: bool = False
    supports_bf16: bool = True
    supports_flash_attn: bool = True
    image_size: int = 512

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ModelCapability":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        cap = data.get("capability", {})
        return cls(
            name=data.get("name", data.get("model_id", "unknown")),
            image_size=int(data.get("image_size", 512)),
            supports_lcm=bool(cap.get("supports_lcm", False)),
            supports_bf16=bool(cap.get("supports_bf16", True)),
            supports_flash_attn=bool(cap.get("supports_flash_attn", True)),
        )


class ConfigSpace:
    base_param_names = BASE_PARAM_NAMES

    def __init__(self, values: dict[str, list[Any]]) -> None:
        missing = [name for name in self.base_param_names if name not in values]
        if missing:
            raise ValueError(f"missing config-space dimensions: {missing}")
        self.param_names = tuple(
            list(self.base_param_names) + [name for name in OPTIONAL_PARAM_NAMES if name in values]
        )
        self.values = {name: list(values[name]) for name in self.param_names}
        self._validate_values()

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ConfigSpace":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if "search_space" in data:
            data = data["search_space"]
        return cls(data)

    @classmethod
    def proposal_default(cls) -> "ConfigSpace":
        return cls(
            {
                "num_steps": [10, 15, 20, 25, 30, 40, 50],
                "cfg_scale": [4.0, 5.0, 6.0, 7.0, 7.5, 8.0],
                "scheduler": list(SCHEDULERS),
                "dtype": list(DTYPES),
                "attn_impl": list(ATTN_IMPLS),
            }
        )

    @property
    def size(self) -> int:
        total = 1
        for name in self.param_names:
            total *= len(self.values[name])
        return total

    def all_configs(self) -> list[InferenceConfig]:
        rows = []
        iterables = [self.values[name] for name in self.param_names]
        for combo in itertools.product(*iterables):
            rows.append(InferenceConfig.from_mapping(dict(zip(self.param_names, combo))))
        return rows

    def random_configs(self, n: int, seed: int = 42) -> list[InferenceConfig]:
        rng = random.Random(seed)
        configs = self.all_configs()
        if n >= len(configs):
            rng.shuffle(configs)
            return configs
        return rng.sample(configs, n)

    def legal_configs(
        self,
        model: ModelCapability | None = None,
        hardware: HardwareCapability | None = None,
    ) -> list[InferenceConfig]:
        return [
            cfg
            for cfg in self.all_configs()
            if legal_config_filter(cfg, model=model, hardware=hardware)[0]
        ]

    def encode(self, cfg: InferenceConfig) -> list[float]:
        max_steps = max(float(x) for x in self.values["num_steps"])
        min_steps = min(float(x) for x in self.values["num_steps"])
        max_cfg = max(float(x) for x in self.values["cfg_scale"])
        min_cfg = min(float(x) for x in self.values["cfg_scale"])

        vec = [
            _normalize(float(cfg.num_steps), min_steps, max_steps),
            _normalize(float(cfg.cfg_scale), min_cfg, max_cfg),
        ]
        vec.extend(1.0 if cfg.scheduler == x else 0.0 for x in self.values["scheduler"])
        vec.extend(1.0 if cfg.dtype == x else 0.0 for x in self.values["dtype"])
        vec.extend(1.0 if cfg.attn_impl == x else 0.0 for x in self.values["attn_impl"])
        if "image_size" in self.values:
            max_size = max(float(x) for x in self.values["image_size"])
            min_size = min(float(x) for x in self.values["image_size"])
            image_size = cfg.image_size if cfg.image_size is not None else min_size
            vec.append(_normalize(float(image_size), min_size, max_size))
        return vec

    def configs_to_json(self, configs: Iterable[InferenceConfig]) -> str:
        return json.dumps([cfg.to_dict() for cfg in configs], ensure_ascii=False)

    def _validate_values(self) -> None:
        unknown_schedulers = set(map(str.lower, self.values["scheduler"])) - set(SCHEDULERS)
        unknown_dtypes = set(map(str.lower, self.values["dtype"])) - set(DTYPES)
        unknown_attn = set(map(str.lower, self.values["attn_impl"])) - set(ATTN_IMPLS)
        if unknown_schedulers or unknown_dtypes or unknown_attn:
            raise ValueError(
                "unsupported values: "
                f"scheduler={sorted(unknown_schedulers)}, "
                f"dtype={sorted(unknown_dtypes)}, "
                f"attn={sorted(unknown_attn)}"
            )


def _normalize(value: float, low: float, high: float) -> float:
    if high == low:
        return 0.0
    return (value - low) / (high - low)


def config_key(cfg: InferenceConfig | dict[str, Any]) -> str:
    if isinstance(cfg, InferenceConfig):
        data = cfg.to_dict()
    else:
        data = cfg
    names = list(BASE_PARAM_NAMES)
    image_size = data.get("image_size")
    if image_size is not None and str(image_size).lower() not in {"", "nan", "none"}:
        names.append("image_size")
    return "|".join(str(data[name]) for name in names)


def legal_config_filter(
    cfg: InferenceConfig,
    model: ModelCapability | None = None,
    hardware: HardwareCapability | None = None,
) -> tuple[bool, str]:
    """Filter only deterministic capability mismatches.

    Runtime OOM is recorded by the evaluator as ``status=oom`` instead of being
    guessed here. This keeps the paper's legal-space counts honest.
    """
    model = model or ModelCapability()
    hardware = hardware or HardwareCapability()

    if cfg.dtype == "bf16" and not hardware.supports_bf16:
        return False, "hardware_no_bf16"
    if cfg.dtype == "bf16" and not model.supports_bf16:
        return False, "model_no_bf16"
    if cfg.attn_impl == "xformers" and not hardware.has_xformers:
        return False, "xformers_unavailable"
    if cfg.attn_impl == "flash_attn" and not hardware.has_flash_attn:
        return False, "flash_attn_unavailable"
    if cfg.attn_impl == "flash_attn" and not hardware.supports_flash_attn:
        return False, "hardware_no_flash_attn"
    if cfg.attn_impl == "flash_attn" and not model.supports_flash_attn:
        return False, "model_no_flash_attn"
    if cfg.scheduler == "lcm" and not model.supports_lcm:
        return False, "model_no_lcm"
    return True, "ok"
