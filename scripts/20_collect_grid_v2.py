from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffconfig.config_space import ConfigSpace, HardwareCapability, ModelCapability, legal_config_filter
from diffconfig.evaluator import DiffusionEvaluator
from diffconfig.quality import CLIPIQAScorer, LPIPSScorer, PickScoreScorer
from diffconfig.storage import CsvTrialStore


def _stable_shard(key: str, num_shards: int) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % num_shards


def _metric_names(value: str) -> list[str]:
    names = []
    aliases = {
        "clip": "clip",
        "clip_score": "clip",
        "lpips": "lpips",
        "pick": "pick",
        "pick_score": "pick",
        "clip_iqa": "clip_iqa",
        "clipiqa": "clip_iqa",
        "clip_iqa_score": "clip_iqa",
    }
    for raw in value.split(","):
        raw = raw.strip().lower().replace("-", "_")
        if not raw:
            continue
        if raw not in aliases:
            raise ValueError(f"unknown v2 quality metric: {raw}")
        mapped = aliases[raw]
        if mapped not in names:
            names.append(mapped)
    return names


def _build_scorers(names: list[str], reference_dir: str | None, device: str):
    scorers = []
    for name in names:
        if name == "clip":
            continue
        if name == "lpips":
            if not reference_dir:
                raise ValueError("--reference-dir is required when using LPIPS")
            scorers.append(LPIPSScorer(references=reference_dir, device=device))
        elif name == "pick":
            scorers.append(PickScoreScorer(device=device))
        elif name == "clip_iqa":
            scorers.append(CLIPIQAScorer(device=device))
    return scorers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--search-space", default="configs/search_space_sd15_clean.yaml")
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--reference-dir", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prompt-limit", type=int, default=100)
    parser.add_argument("--metrics", default="clip,lpips")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--hardware-name", default="unknown")
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--no-xformers", action="store_true")
    parser.add_argument("--no-flash-attn", action="store_true")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-configs", type=int, default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard-index must satisfy 0 <= shard-index < num-shards")

    metric_names = _metric_names(args.metrics)
    scorers = _build_scorers(metric_names, args.reference_dir, args.device)
    model_data = yaml.safe_load(open(args.model_config, "r", encoding="utf-8"))
    prompts = [x.strip() for x in open(args.prompts, "r", encoding="utf-8") if x.strip()][: args.prompt_limit]
    space = ConfigSpace.from_yaml(args.search_space)
    model_cap = ModelCapability.from_yaml(args.model_config)
    hw = HardwareCapability(
        name=args.hardware_name,
        supports_bf16=not args.no_bf16,
        has_xformers=not args.no_xformers,
        has_flash_attn=not args.no_flash_attn,
        supports_flash_attn=not args.no_flash_attn,
    )

    store = CsvTrialStore(args.output)
    done = store.completed_keys() if args.resume else set()
    evaluator = DiffusionEvaluator(
        model_id=model_data["model_id"],
        prompts=prompts,
        device=args.device,
        image_size=int(model_data.get("image_size", 512)),
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        quality_scorers=scorers,
    )
    try:
        indexed_configs = [
            (i, cfg)
            for i, cfg in enumerate(space.all_configs())
            if _stable_shard(cfg.key, args.num_shards) == args.shard_index
        ]
        if args.max_configs is not None:
            indexed_configs = indexed_configs[: args.max_configs]
        desc = "v2 grid" if args.num_shards == 1 else f"v2 grid shard {args.shard_index}/{args.num_shards}"
        for _, cfg in tqdm(indexed_configs, desc=desc):
            if cfg.key in done:
                continue
            ok, reason = legal_config_filter(cfg, model=model_cap, hardware=hw)
            if ok:
                metrics = evaluator.evaluate(cfg)
            else:
                metrics = {
                    "latency_ms": float("inf"),
                    "latency_std_ms": float("inf"),
                    "peak_vram_gb": float("inf"),
                    "clip_score": 0.0,
                    "status": "unsupported",
                    "error_type": reason,
                    "error_message": reason,
                }
            metrics["v2_metrics"] = ",".join(metric_names)
            metrics["prompt_limit"] = len(prompts)
            metrics["reference_dir"] = args.reference_dir or ""
            store.append(cfg, metrics)
    finally:
        evaluator.close()


if __name__ == "__main__":
    main()
