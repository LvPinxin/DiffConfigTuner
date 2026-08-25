from __future__ import annotations

from typing import Sequence

from PIL import Image

from diffconfig.clip_metric import ClipScorer


class CLIPScoreScorer:
    name = "clip_score"

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        device: str = "cuda:0",
        batch_size: int = 32,
    ) -> None:
        self._scorer = ClipScorer(
            model_name=model_name,
            pretrained=pretrained,
            device=device,
            batch_size=batch_size,
        )

    def score(self, prompts: Sequence[str], images: Sequence[Image.Image]) -> float:
        return self._scorer.score(prompts, images)
