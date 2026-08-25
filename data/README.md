# External data layout

No dataset, generated image, model weight, measurement grid, or experiment
output is distributed in this repository. Everything under `data/` is ignored
except this document.

## Required external resources

1. Download MS COCO annotations from the official
   [COCO download page](https://cocodataset.org/#download), or let
   `scripts/19_prepare_prompt_sets.py` download the official annotation archive.
2. Obtain the selected diffusion model from its official model page and accept
   any applicable license or access conditions.
3. Generate designated reference images locally with
   `scripts/18_generate_reference_images.py`.
4. Collect source and target measurements locally with
   `scripts/20_collect_grid_v2.py`.

Expected local layout:

```text
data/
├── prompts/
│   ├── coco_val2017_500_seed42.txt
│   └── prompt_manifest.csv
├── references/
│   └── sd15_coco500/
└── grids/
    ├── source_gpu.csv
    └── target_gpu.csv
```

Grid CSV files used by CA-HAPT must contain the configuration columns
`num_steps`, `cfg_scale`, `scheduler`, `dtype`, and `attn_impl`; the stable
`config_key`; the execution `status`; and finite values for `latency_ms`,
`peak_vram_gb`, and `lpips_score` on successful rows.

Do not commit locally downloaded or generated contents from this directory.
