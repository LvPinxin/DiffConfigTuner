from __future__ import annotations

import gc
from copy import deepcopy
from dataclasses import dataclass

import torch

from diffconfig.config_space import InferenceConfig
from diffconfig.scheduler_factory import apply_attention, apply_scheduler


def torch_dtype(dtype: str) -> torch.dtype:
    dtype = dtype.lower()
    if dtype == "fp16":
        return torch.float16
    if dtype == "bf16":
        return torch.bfloat16
    raise ValueError(f"unsupported dtype: {dtype}")


@dataclass
class PipelineSpec:
    model_id: str
    device: str = "cuda:0"
    revision: str | None = None
    cache_dir: str | None = None
    local_files_only: bool = False


class PipelineManager:
    """Cache one pipeline per dtype and apply scheduler/attention per trial."""

    def __init__(self, spec: PipelineSpec) -> None:
        self.spec = spec
        self._pipe = None
        self._dtype: str | None = None

    def get(self, cfg: InferenceConfig):
        if self._pipe is None or self._dtype != cfg.dtype:
            self.close()
            self._pipe = self._load(cfg.dtype)
            self._dtype = cfg.dtype
        apply_scheduler(
            self._pipe,
            cfg.scheduler,
            getattr(self._pipe, "_diffconfig_base_scheduler_config", None),
        )
        apply_attention(self._pipe, cfg.attn_impl)
        return self._pipe

    def close(self) -> None:
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _load(self, dtype: str):
        from diffusers import DiffusionPipeline

        pipe = DiffusionPipeline.from_pretrained(
            self.spec.model_id,
            revision=self.spec.revision,
            torch_dtype=torch_dtype(dtype),
            cache_dir=self.spec.cache_dir,
            local_files_only=self.spec.local_files_only,
            use_safetensors=True,
            safety_checker=None,
            requires_safety_checker=False,
        )
        pipe._diffconfig_base_scheduler_config = deepcopy(pipe.scheduler.config)
        pipe = pipe.to(self.spec.device)
        pipe.set_progress_bar_config(disable=True)
        return pipe
