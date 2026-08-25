# DiffConfigTuner

[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-D22128.svg)](LICENSE)
[![Tests](https://github.com/LvPinxin/DiffConfigTuner/actions/workflows/tests.yml/badge.svg)](https://github.com/LvPinxin/DiffConfigTuner/actions/workflows/tests.yml)

DiffConfigTuner is an auditable software framework for capability-constrained,
budgeted optimization of diffusion-inference configurations across hardware
environments. Its default transfer strategy, **CA-HAPT** (capability-aware
hybrid-anchor Pareto transfer), turns historical source measurements into a
target-side experiment rather than treating source outcomes as target facts.

This repository accompanies the manuscript *DiffConfigTuner: Hybrid-Anchor
Pareto Transfer for Cross-Hardware Diffusion Deployment*. It is a focused
implementation release: it provides the method, configuration schemas,
execution utilities, and tests, but does not redistribute model weights,
datasets, generated images, or the complete experimental artifact.

## Method at a glance

DiffConfigTuner treats latency, peak GPU memory, and output deviation as three
objectives to minimize. CA-HAPT operates in four stages:

1. **Capability validation.** A Capability Contract materializes the raw,
   capability-legal, and study configuration domains.
2. **Hybrid anchoring.** The default 20-point target design contains 8
   nondominated-first ranked, 6 objective-diverse, and 6
   configuration-diverse source-informed anchors.
3. **Target continuation.** Thirty sequential qEHVI proposals complete a
   50-observation target budget.
4. **Auditable accounting.** An Observation-Cost Ledger records source-history
   access, target feedback, duplicate proposals, and numerical recovery.

The implementation supports mixed configuration variables including denoising
steps, guidance scale, scheduler, precision, attention implementation, and an
optional image-size dimension.

<p align="center">
  <img src="assets/ca_hapt_workflow.svg" alt="CA-HAPT workflow from capability validation and hybrid-anchor construction to target-side continuation and deployment evidence" width="100%">
</p>
<p align="center"><em>Figure 1. End-to-end CA-HAPT workflow, from capability validation and hybrid-anchor construction to budgeted target-side continuation and deployment evidence.</em></p>

## Installation

The paper environment uses Python 3.10. A CUDA-capable Linux environment is
required for physical diffusion inference; most configuration, contract, and
offline-analysis tests are CPU-compatible.

```bash
git clone https://github.com/LvPinxin/DiffConfigTuner.git
cd DiffConfigTuner
conda env create -f environment.yml
conda activate dt
python -m pip install -e .
python -m pytest -q
```

`requirements.txt` records the pinned CUDA 11.8-oriented dependency set used by
the project. Users with a different CUDA stack should create a separate
environment, install the matching PyTorch build, and install the applicable
project extras from `pyproject.toml` instead of using that lock file unchanged.

## Data and model preparation

DiffConfigTuner does not train a diffusion model. It evaluates and optimizes
inference configurations of pretrained models.

Obtain third-party resources from their original providers and comply with
their terms:

- [MS COCO 2017 captions and annotations](https://cocodataset.org/#download)
- [Stable Diffusion v1.5 public mirror](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)
- [Stable Diffusion XL base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)

`configs/sd15.yaml` contains the study configuration, while
`configs/sd15_public.yaml` uses the currently accessible public mirror.
Substituting a model repository or revision can change measured objectives and
should be recorded as a new experimental context.

Generated local assets follow this layout and are ignored by Git:

```text
data/
├── prompts/                  # Locally prepared prompt lists and manifests
├── references/               # Locally generated designated references
└── grids/                    # Source and target measurement CSV files
outputs/                      # Optimizer traces and analysis outputs
```

Prepare deterministic prompt lists directly from the official COCO annotation
archive:

```bash
python scripts/19_prepare_prompt_sets.py \
  --output-dir data/prompts \
  --manifest data/prompts/prompt_manifest.csv \
  --config data/prompts/prompt_sets.yaml \
  --sizes 100,500,1000 \
  --seed 42
```

Generate designated reference images locally:

```bash
python scripts/18_generate_reference_images.py \
  --model-config configs/sd15_public.yaml \
  --prompts data/prompts/coco_val2017_500_seed42.txt \
  --output-dir data/references/sd15_coco500 \
  --prompt-limit 500 \
  --device cuda:0 \
  --resume
```

Collect a target GPU grid with LPIPS reference deviation:

```bash
python scripts/20_collect_grid_v2.py \
  --model-config configs/sd15_public.yaml \
  --search-space configs/search_space_sd15_clean.yaml \
  --prompts data/prompts/coco_val2017_500_seed42.txt \
  --reference-dir data/references/sd15_coco500 \
  --output data/grids/sd15_local_gpu.csv \
  --hardware-name local_gpu \
  --device cuda:0 \
  --prompt-limit 500 \
  --metrics clip,lpips \
  --resume
```

For multiple workers, use `--num-shards` and `--shard-index`, then merge the
outputs with `scripts/08_merge_grid_shards.py`.

## Run CA-HAPT with user-supplied grids

Both CSV files must contain the configuration columns
`num_steps,cfg_scale,scheduler,dtype,attn_impl`, a `config_key`, `status`, and
the three objective columns `latency_ms,peak_vram_gb,lpips_score`. The source
and target rows are matched by `config_key`.

```bash
python scripts/run_ca_hapt_offline.py \
  --source-grid data/grids/source_gpu.csv \
  --target-grid data/grids/target_gpu.csv \
  --search-space configs/search_space_sd15_clean.yaml \
  --protocol protocols/ca_hapt_default.yaml \
  --output-dir outputs/ca_hapt_run \
  --seed 42
```

This command selects 20 CA-HAPT anchors, reveals their target measurements,
performs 30 qEHVI continuation steps, and writes the selected anchors, the
50-observation trace, the final observed Pareto set, a cost ledger, and a run
summary. After validating successful finite rows and constructing the
compatible candidate-key set, target objective vectors are exposed to the
optimizer only through selected evaluator calls.
In `anchors.csv`, historical objective columns carry a `source_` prefix; the
unprefixed objectives in `trace.csv` are charged target observations.

For physical online deployment, replace `OfflineGridEvaluator` with an
evaluator implementing `evaluate(InferenceConfig) -> dict` while retaining the
same optimizer and ledger interfaces.

## Repository layout

```text
src/diffconfig/     Core implementation
configs/            Model, hardware, and search-space definitions
schemas/            Machine-checkable contract and ledger schemas
protocols/          Public CA-HAPT defaults
scripts/            Data preparation, measurement, and optimization
tests/              Data-independent unit and interface tests
docs/               Release boundaries and reproducibility notes
data/README.md      External-data acquisition and local layout
```


## Testing

Run the public test suite from the repository root:

```bash
python -m pytest -q
```

The suite checks deterministic hybrid-anchor selection, capability filtering,
mixed-variable encoding, Pareto and hypervolume calculations, target-budget
accounting, optimizer behavior, and system interfaces. It does not download
datasets or model weights.

## Reproducibility boundaries

- All target feedback used during optimization is charged to the configured
  budget and represented in the ledger.
- Source outcomes influence target selection but are never relabeled as target
  observations.
- Full-grid metrics are post-hoc diagnostics and must not enter proposal
  generation.
- Recovery proposals consume target budget and remain in the returned trace.
- Different model snapshots, prompts, drivers, kernels, or GPUs define a new
  measurement context.

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for the public release
boundary and [data/README.md](data/README.md) for external-data preparation.

## Citation

GitHub exposes the repository citation through [`CITATION.cff`](CITATION.cff).
Until the companion manuscript receives a persistent identifier, cite this
software release as:

```bibtex
@software{lv2026diffconfigtuner,
  author  = {Pinxin Lv},
  title   = {DiffConfigTuner},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/LvPinxin/DiffConfigTuner}
}
```

## License and third-party resources

DiffConfigTuner is released under the [Apache License 2.0](LICENSE). Model
weights, datasets, and third-party libraries retain their own licenses and are
not covered by this repository's license.

For questions and reproducible bug reports, use
[GitHub Issues](https://github.com/LvPinxin/DiffConfigTuner/issues).
