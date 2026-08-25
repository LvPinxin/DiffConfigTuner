from __future__ import annotations

from typing import Sequence

import torch
from PIL import Image


class PickScoreScorer:
    """Human-preference proxy for text-to-image outputs.

    Higher is better. This scorer is intentionally lazy-loaded because the
    model is large and only needed for v2 quality experiments.
    """

    name = "pick_score"

    def __init__(
        self,
        device: str = "cuda:0",
        model_id: str = "yuvalkirstain/PickScore_v1",
        processor_id: str = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
    ) -> None:
        self.device = device
        self.model_id = model_id
        self.processor_id = processor_id
        self._model = None
        self._processor = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModel, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(self.processor_id)
        self._model = AutoModel.from_pretrained(self.model_id).eval().to(self.device)

    @torch.inference_mode()
    def score(self, prompts: Sequence[str], images: Sequence[Image.Image]) -> float:
        self._load()
        if len(prompts) != len(images):
            raise ValueError("prompts and images must have the same length")
        values = []
        for prompt, image in zip(prompts, images):
            inputs = self._processor(
                text=[prompt],
                images=[image.convert("RGB")],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to(self.device)
            output = self._model(**inputs)
            if hasattr(output, "logits_per_image"):
                value = output.logits_per_image.item()
            else:
                image_embeds = output.image_embeds / output.image_embeds.norm(dim=-1, keepdim=True)
                text_embeds = output.text_embeds / output.text_embeds.norm(dim=-1, keepdim=True)
                value = (image_embeds * text_embeds).sum(dim=-1).item()
            values.append(float(value))
        return float(sum(values) / max(len(values), 1))
