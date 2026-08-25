from __future__ import annotations

from typing import Sequence

import torch
from PIL import Image


class CLIPIQAScorer:
    """No-reference image quality scorer based on CLIP-IQA.

    Higher is better. This is optional for v2 pilot runs and loaded lazily.
    """

    name = "clip_iqa_score"

    def __init__(
        self,
        device: str = "cuda:0",
        model_name_or_path: str = "openai/clip-vit-large-patch14",
        prompts: tuple[str, ...] = ("quality",),
    ) -> None:
        self.device = device
        self.model_name_or_path = model_name_or_path
        self.prompts = prompts
        self._metric = None

    def _load(self) -> None:
        if self._metric is not None:
            return
        try:
            from torchmetrics.multimodal import CLIPImageQualityAssessment
        except ImportError as exc:
            raise ImportError("CLIPIQAScorer requires `pip install torchmetrics[image]`.") from exc
        self._metric = CLIPImageQualityAssessment(
            model_name_or_path=self.model_name_or_path,
            prompts=self.prompts,
        ).to(self.device)

    @torch.inference_mode()
    def score(self, prompts: Sequence[str], images: Sequence[Image.Image]) -> float:
        del prompts
        self._load()
        if not images:
            return 0.0
        import torchvision.transforms.functional as F

        tensors = torch.stack([F.to_tensor(img.convert("RGB")) for img in images]).to(self.device)
        values = self._metric(tensors)
        if isinstance(values, dict):
            first = next(iter(values.values()))
            return float(first.detach().float().mean().cpu().item())
        return float(values.detach().float().mean().cpu().item())
