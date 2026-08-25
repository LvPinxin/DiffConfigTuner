from __future__ import annotations

from typing import Protocol, Sequence

from PIL import Image


class ImageQualityScorer(Protocol):
    name: str

    def score(self, prompts: Sequence[str], images: Sequence[Image.Image]) -> float:
        ...
