from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import yaml


DEFAULT_URL = "https://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_coco_captions(url: str, split: str) -> list[str]:
    member = f"annotations/captions_{split}.json"
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "coco_ann.zip"
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extract(member, tmp)
        data = json.loads((Path(tmp) / member).read_text(encoding="utf-8"))
    captions = []
    seen = set()
    for ann in data["annotations"]:
        caption = " ".join(str(ann["caption"]).split())
        if caption and caption not in seen:
            seen.add(caption)
            captions.append(caption)
    return captions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="data/prompts")
    parser.add_argument("--manifest", default="data/prompts/prompt_manifest.csv")
    parser.add_argument("--config", default="configs/prompt_sets.yaml")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--split", default="val2017", choices=["val2017", "train2017"])
    parser.add_argument("--sizes", default="100,500,1000")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    captions = _load_coco_captions(args.url, args.split)
    rng = random.Random(args.seed)
    shuffled = list(captions)
    rng.shuffle(shuffled)

    rows = []
    config = {"prompt_sets": {}}
    for size in [int(x.strip()) for x in args.sizes.split(",") if x.strip()]:
        prompts = shuffled[:size]
        text = "\n".join(prompts) + "\n"
        name = f"coco_{args.split}_{size}_seed{args.seed}"
        out = output_dir / f"{name}.txt"
        out.write_text(text, encoding="utf-8")
        digest = _sha256_text(text)
        config["prompt_sets"][name] = {
            "path": str(out),
            "dataset": "MS COCO Captions",
            "split": args.split,
            "sample_method": "random_unique_captions",
            "seed": args.seed,
            "size": size,
            "sha256": digest,
        }
        rows.append(config["prompt_sets"][name] | {"name": name})
        print(f"wrote {size} prompts to {out}")

    Path(args.config).parent.mkdir(parents=True, exist_ok=True)
    Path(args.config).write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    pd.DataFrame(rows).to_csv(args.manifest, index=False)
    print(f"wrote manifest to {args.manifest}")


if __name__ == "__main__":
    sys.exit(main())
