from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterable

import pandas as pd
from PIL import Image


@dataclass
class ReferenceRecord:
    prompt_index: int
    prompt: str
    image_path: str
    sha256: str
    model_id: str
    config_key: str
    seed: int


def image_sha256(image: Image.Image) -> str:
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return hashlib.sha256(buffer.getvalue()).hexdigest()


class ReferenceImageCache:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.image_dir = self.root / "images"
        self.manifest_path = self.root / "manifest.csv"
        self.metadata_path = self.root / "metadata.json"

    def write_metadata(self, metadata: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def load_manifest(self) -> pd.DataFrame:
        if not self.manifest_path.exists():
            return pd.DataFrame()
        return pd.read_csv(self.manifest_path)

    def completed_indices(self) -> set[int]:
        manifest = self.load_manifest()
        if manifest.empty or "prompt_index" not in manifest:
            return set()
        return set(manifest["prompt_index"].dropna().astype(int))

    def append_records(self, records: Iterable[ReferenceRecord]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        existing = self.load_manifest()
        rows = [asdict(record) for record in records]
        if not rows:
            return
        out = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
        out = out.drop_duplicates(subset=["prompt_index"], keep="last").sort_values("prompt_index")
        out.to_csv(self.manifest_path, index=False)

    def image_path(self, prompt_index: int) -> Path:
        self.image_dir.mkdir(parents=True, exist_ok=True)
        return self.image_dir / f"{prompt_index:05d}.png"

    def save_image(
        self,
        prompt_index: int,
        prompt: str,
        image: Image.Image,
        model_id: str,
        config_key: str,
        seed: int,
    ) -> ReferenceRecord:
        path = self.image_path(prompt_index)
        image.convert("RGB").save(path)
        digest = image_sha256(image)
        return ReferenceRecord(
            prompt_index=prompt_index,
            prompt=prompt,
            image_path=str(path),
            sha256=digest,
            model_id=model_id,
            config_key=config_key,
            seed=seed,
        )

    def load_images(self) -> dict[str, Image.Image]:
        manifest = self.load_manifest()
        if manifest.empty:
            raise FileNotFoundError(f"no reference manifest found at {self.manifest_path}")
        images = {}
        for _, row in manifest.iterrows():
            images[str(row["prompt"])] = Image.open(row["image_path"]).convert("RGB")
        return images
