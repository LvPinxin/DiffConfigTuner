from __future__ import annotations

from typing import Sequence

import torch
from PIL import Image


class ClipScorer:
    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        device: str = "cuda:0",
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self._preprocess = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(
            self.model_name, pretrained=self.pretrained
        )
        self._model = model.eval().to(self.device)
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(self.model_name)

    @torch.inference_mode()
    def score(self, prompts: Sequence[str], images: Sequence[Image.Image]) -> float:
        self._load()
        if len(prompts) != len(images):
            raise ValueError("prompts and images must have the same length")

        scores: list[float] = []
        for start in range(0, len(prompts), self.batch_size):
            batch_prompts = list(prompts[start : start + self.batch_size])
            batch_images = list(images[start : start + self.batch_size])
            image_tensor = torch.stack([self._preprocess(img) for img in batch_images]).to(self.device)
            text_tensor = self._tokenizer(batch_prompts).to(self.device)

            image_features = self._model.encode_image(image_tensor)
            text_features = self._model.encode_text(text_tensor)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            sims = (image_features * text_features).sum(dim=-1)
            scores.extend(sims.detach().cpu().tolist())
        return float(sum(scores) / max(len(scores), 1))
