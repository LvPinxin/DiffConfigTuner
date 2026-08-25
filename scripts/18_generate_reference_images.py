from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffconfig.config_space import InferenceConfig
from diffconfig.model_loader import PipelineManager, PipelineSpec
from diffconfig.quality.reference_cache import ReferenceImageCache


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-config", default="configs/sd15.yaml")
    parser.add_argument("--prompts", default="data/prompts/coco_100.txt")
    parser.add_argument("--output-dir", default="data/references/sd15_coco100")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prompt-limit", type=int, default=100)
    parser.add_argument("--num-steps", type=int, default=50)
    parser.add_argument("--cfg-scale", type=float, default=7.5)
    parser.add_argument("--scheduler", default="ddim")
    parser.add_argument("--dtype", default="fp16")
    parser.add_argument("--attn-impl", default="sdpa")
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    model_data = yaml.safe_load(open(args.model_config, "r", encoding="utf-8"))
    prompts = [x.strip() for x in open(args.prompts, "r", encoding="utf-8") if x.strip()][: args.prompt_limit]
    image_size = int(args.image_size or model_data.get("image_size", 512))
    cfg = InferenceConfig(
        num_steps=args.num_steps,
        cfg_scale=args.cfg_scale,
        scheduler=args.scheduler,
        dtype=args.dtype,
        attn_impl=args.attn_impl,
        image_size=image_size,
    )

    cache = ReferenceImageCache(args.output_dir)
    cache.write_metadata(
        {
            "model_config": args.model_config,
            "model_id": model_data["model_id"],
            "prompts": args.prompts,
            "prompt_limit": len(prompts),
            "reference_config": cfg.to_dict(),
            "seed": args.seed,
        }
    )
    done = cache.completed_indices() if args.resume else set()
    manager = PipelineManager(
        PipelineSpec(
            model_id=model_data["model_id"],
            device=args.device,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
        )
    )
    records = []
    try:
        pipe = manager.get(cfg)
        for i, prompt in enumerate(tqdm(prompts, desc="references")):
            if i in done and cache.image_path(i).exists():
                continue
            with torch.inference_mode():
                result = pipe(
                    prompt,
                    num_inference_steps=cfg.num_steps,
                    guidance_scale=cfg.cfg_scale,
                    height=image_size,
                    width=image_size,
                    generator=torch.Generator(device=args.device).manual_seed(args.seed + i),
                )
            records.append(
                cache.save_image(
                    prompt_index=i,
                    prompt=prompt,
                    image=result.images[0],
                    model_id=model_data["model_id"],
                    config_key=cfg.key,
                    seed=args.seed + i,
                )
            )
            if len(records) % 20 == 0:
                cache.append_records(records)
                records = []
        cache.append_records(records)
    finally:
        manager.close()


if __name__ == "__main__":
    main()
