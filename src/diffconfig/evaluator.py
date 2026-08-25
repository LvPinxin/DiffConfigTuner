from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image

from diffconfig.clip_metric import ClipScorer
from diffconfig.config_space import InferenceConfig
from diffconfig.model_loader import PipelineManager, PipelineSpec
from diffconfig.quality.base import ImageQualityScorer


class DiffusionEvaluator:
    def __init__(
        self,
        model_id: str,
        prompts: Sequence[str],
        device: str = "cuda:0",
        image_size: int = 512,
        warmup_runs: int = 1,
        seed: int = 42,
        clip_model: str = "ViT-B-32",
        clip_pretrained: str = "openai",
        cache_dir: str | None = None,
        local_files_only: bool = False,
        save_images: bool = False,
        return_images: bool = False,
        return_measurements: bool = False,
        compute_clip: bool = True,
        quality_scorers: Sequence[ImageQualityScorer] | None = None,
    ) -> None:
        self.prompts = list(prompts)
        self.device = device
        self.uses_cuda = str(device).lower().startswith("cuda")
        self.image_size = image_size
        self.warmup_runs = warmup_runs
        self.seed = seed
        self.save_images = save_images
        self.return_images = return_images
        self.return_measurements = return_measurements
        self.compute_clip = compute_clip
        self.quality_scorers = list(quality_scorers or [])
        self.manager = PipelineManager(
            PipelineSpec(
                model_id=model_id,
                device=device,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
            )
        )
        self.clip = (
            ClipScorer(clip_model, clip_pretrained, device=device) if compute_clip else None
        )

    def evaluate(self, cfg: InferenceConfig, artifact_dir: str | Path | None = None) -> dict:
        latencies: list[float] = []
        peak_vrams: list[float] = []
        active_prompt_index: int | None = None
        try:
            pipe = self.manager.get(cfg)
            if self.prompts:
                self._warmup(pipe, cfg, self.prompts[0])
            images: list[Image.Image] = []
            image_size = int(cfg.image_size or self.image_size)
            if artifact_dir is not None and self.save_images:
                Path(artifact_dir).mkdir(parents=True, exist_ok=True)

            for i, prompt in enumerate(self.prompts):
                active_prompt_index = i
                if self.uses_cuda and torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats(self.device)
                start = time.perf_counter()
                with torch.inference_mode():
                    result = pipe(
                        prompt,
                        num_inference_steps=cfg.num_steps,
                        guidance_scale=cfg.cfg_scale,
                        height=image_size,
                        width=image_size,
                        generator=torch.Generator(device=self.device).manual_seed(self.seed + i),
                    )
                if self.uses_cuda and torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed = (time.perf_counter() - start) * 1000.0
                image = result.images[0]
                images.append(image)
                latencies.append(elapsed)
                if self.uses_cuda and torch.cuda.is_available():
                    peak_vrams.append(torch.cuda.max_memory_allocated(self.device) / (1024**3))
                else:
                    peak_vrams.append(0.0)
                if artifact_dir is not None and self.save_images:
                    image.save(Path(artifact_dir) / f"{i:04d}.png")

            metrics = {
                "latency_ms": float(np.mean(latencies)),
                "latency_std_ms": float(np.std(latencies)),
                "peak_vram_gb": float(np.max(peak_vrams)),
                "clip_score": self.clip.score(self.prompts, images)
                if images and self.clip is not None
                else 0.0,
                "status": "ok",
                "error_type": "",
                "error_message": "",
            }
            for scorer in self.quality_scorers:
                metrics[scorer.name] = scorer.score(self.prompts, images)
            if self.return_images:
                metrics["images"] = images
            if self.return_measurements:
                metrics["latency_samples_ms"] = latencies
                metrics["peak_vram_samples_gb"] = peak_vrams
            return metrics
        except torch.cuda.OutOfMemoryError as exc:
            self._cleanup()
            return self._error(
                "oom", exc, latencies, peak_vrams, active_prompt_index
            )
        except Exception as exc:
            self._cleanup()
            return self._error(
                "unsupported", exc, latencies, peak_vrams, active_prompt_index
            )

    def close(self) -> None:
        self.manager.close()

    def _warmup(self, pipe, cfg: InferenceConfig, prompt: str) -> None:
        for i in range(self.warmup_runs):
            with torch.inference_mode():
                _ = pipe(
                    prompt,
                    num_inference_steps=cfg.num_steps,
                    guidance_scale=cfg.cfg_scale,
                    height=int(cfg.image_size or self.image_size),
                    width=int(cfg.image_size or self.image_size),
                    generator=torch.Generator(device=self.device).manual_seed(10_000 + i),
                )
        if self.uses_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()

    def _cleanup(self) -> None:
        gc.collect()
        if self.uses_cuda and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _error(
        self,
        status: str,
        exc: Exception,
        latencies: Sequence[float] = (),
        peak_vrams: Sequence[float] = (),
        failed_prompt_index: int | None = None,
    ) -> dict:
        metrics = {
            "latency_ms": float("inf"),
            "latency_std_ms": float("inf"),
            "peak_vram_gb": float("inf"),
            "clip_score": 0.0,
            "status": status,
            "error_type": type(exc).__name__,
            "error_message": str(exc)[:500],
        }
        if self.return_measurements:
            metrics["latency_samples_ms"] = list(latencies)
            metrics["peak_vram_samples_gb"] = list(peak_vrams)
            metrics["failed_prompt_index"] = failed_prompt_index
        return metrics
