# PROJECT_FILES.md

Last updated: 2026-07-05 00:00:00
Maintainer note: Every code/file change must update this document.

## 1. Project purpose

This project is a clean g-net foundation for personalized latent profile longitudinal medical prediction. It supports backbone-agnostic next-visit prediction, explicit observed profiles `g_obs`, learnable latent profiles `g_latent`, and test-time profile adaptation for individualized digital twin style forecasting. It is intended for longitudinal multi-organ health prediction on MASLD and MIMIC-style datasets. It is not a VCI project.

## 2. Directory map

| Path | Type | Purpose | Last updated |
|---|---|---|---|
| `config/dataset/` | yaml | Dataset interface configs for MASLD and MIMIC-style longitudinal data | 2026-05-08 15:05:52 |
| `config/model/` | yaml | Backbone and g-net model configs | 2026-05-08 10:56:50 |
| `config/experiment/` | yaml | Experiment plan configs | 2026-05-08 10:56:50 |
| `src/data/` | code | Dataset loaders, synthetic fallback data, collation, transforms | 2026-05-08 15:05:52 |
| `src/models/` | code | Backbone predictors and g-profile models | 2026-05-08 15:05:52 |
| `src/training/` | code | Trainer, losses, metrics, evaluator, adaptation | 2026-05-08 15:05:52 |
| `src/utils/` | code | GPU checks, logging, IO, registry, seed, config, checkpoint helpers | 2026-05-08 10:56:50 |
| `scripts/` | executable | Project audit, dataset audit, dry-run, experiment runners, summaries, plots | 2026-05-08 15:05:52 |
| `docs/` | markdown | Current short analysis pack, canonical results map, and active file inventory | 2026-07-05 00:00:00 |
| `results/` | output | Standardized new experiment outputs | 2026-05-08 15:05:52 |
| `legacy_archive/` | archive | Old VCI-related or deprecated files and results | 2026-05-08 10:56:50 |

## 3. Current docs

| File | Purpose | Notes |
|---|---|---|
| `docs/PROJECT_FILES.md` | Active file inventory | Keep this current when files move |
| `docs/current_analysis_pack.md` | Short prompt-ready project summary | Use this with GPT first |
| `docs/canonical_results_map.md` | Claim-to-evidence map | Use this to locate the exact CSV/figure for each result |

## 4. Archived docs

All older planning, rerun, benchmark, and narrative docs have been moved to:

`legacy_archive/docs_archive_20260705/`

## 5. Legacy files

| File or directory | Why archived | Archived at |
|---|---|---|
| `legacy_archive/vci_legacy_20260508_104329/` | Old VCI-era source/config/scripts/docs/artifacts, retained as historical reference only | 2026-05-08 10:43:29 |
| `legacy_archive/results_before_cleanup_20260508_104329/` | Old result summaries/figures/audits/registries before g-net cleanup | 2026-05-08 10:43:29 |

## 6. Results convention

All new runs write to:

`results/{dataset}/{experiment_group}/{model_name}/seed_{seed}/`

Each run directory should contain `config.yaml`, `environment.json`, `status.json`, `train.log`, `metrics.json`, `predictions.npz`, `checkpoint_best.pt` or `model.pkl`, `batch_shapes.json`, `feature_metrics.csv`, `system_metrics.csv`, and `summary.json`. Adaptation runs also write `adaptation_logs.jsonl`.

`scripts/run_all_experiments.py` writes `results/run_registry_YYYYMMDD_HHMMSS.csv` and `results/run_registry_latest.csv`.

P0.5 real MASLD outputs:

- Real dry-run: `results/dry_run/masld_real/{model}/seed_0/`
- Seed0 sanity/comparison: historical only; replaced by `results/masld/fourth_benchmark/`
- H5 audit JSON mirror: `results/audit/dataset_audit_latest.json`
- Summaries: historical `results/summary/` has been removed; use the benchmark directories directly

## 7. Change log

| Time | Change | Files affected | Reason |
|---|---|---|---|
| 2026-05-08 10:43:29 | Created cleanup audit and initial asset inventory | `docs/project_cleanup_audit_20260508_104329.md`, `docs/PROJECT_FILES.md` | Start safe refactor from VCI copy to clean g-net project |
| 2026-05-08 10:43:29 | Added mandatory PROJECT_FILES rule and g-net scope rule | `CLAUDE.md` | Enforce documentation freshness and remove VCI from active scope |
| 2026-05-08 10:43:29 | Archived old VCI-era project material and old results | `legacy_archive/vci_legacy_20260508_104329/`, `legacy_archive/results_before_cleanup_20260508_104329/` | Preserve old work without active imports or result mixing |
| 2026-05-08 10:56:50 | Added clean g-net source, configs, scripts, and docs | `src/`, `scripts/`, `config/`, `docs/` | Implement P0/P1 longitudinal prediction and g-profile foundation |
| 2026-05-08 10:56:50 | Ran validation and GPU dry-run | `results/audit/`, `results/dry_run/`, `results/summary/`, `results/figures/`, `results/run_registry_*` | Confirm compile/help/audit/GPU/dry-run/summary/plot paths |
| 2026-05-08 10:56:50 | Wrote validation and completion reports | `docs/project_cleanup_validation_20260508_105650.md`, `docs/task_completion_report_20260508_105650.md` | Final task documentation |
| 2026-05-08 15:05:52 | Added real MASLD H5 audit and mapping docs | `scripts/audit_dataset.py`, `docs/DATASET_FORMAT.md`, `docs/masld_h5_audit_20260508_145114.md` | Precisely audit and document real transition-format MASLD data |
| 2026-05-08 15:05:52 | Connected real MASLD H5 to unified loader and disabled fallback by default | `src/data/masld_dataset.py`, `config/dataset/masld.yaml`, `scripts/dry_run.py`, `scripts/run_experiment.py`, `scripts/run_all_experiments.py` | Prevent synthetic dry-run from masking real-data failures |
| 2026-05-08 15:05:52 | Added last-active target selection and sparse-history Transformer guard | `src/training/targets.py`, `src/training/trainer.py`, `src/training/evaluator.py`, `src/training/metrics.py`, `src/models/profile/profile_adapter.py`, `src/models/backbones/transformer.py` | Train/evaluate transition-format real MASLD safely without NaN metrics |
| 2026-05-08 15:05:52 | Ran real MASLD GPU dry-run and seed0 small sanity/comparison only | `results/dry_run/masld_real/`, `results/masld/fourth_benchmark/`, `docs/masld_real_dry_run_report_20260508_145114.md`, `docs/masld_real_seed0_sanity_report_20260508_145114.md`, `docs/masld_gnet_seed0_comparison_20260508_145114.md`, `docs/p05_real_masld_completion_report_20260508_150552.md` | Complete P0.5 validation without launching formal multi-seed experiments; later superseded by the full MASLD benchmark |
| 2026-07-05 00:00:00 | Removed obsolete raw-run directories after benchmark consolidation | `results/masld/main/`, `results/mimic/main/` | These directories were fully replaced by `results/masld/fourth_benchmark/`, `results/mimic/fifth_benchmark/`, and the non-ICU liver result packages |
