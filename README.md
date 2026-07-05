# G-Net Experiment Results Pack

This repository is a GitHub-ready analysis pack for the G-Net MASLD and MIMIC experiments.

Start here:

- `docs/current_analysis_pack.md`
- `docs/canonical_results_map.md`
- `docs/PROJECT_FILES.md`

Current result packages:

- MASLD main benchmark: `results/masld/fourth_benchmark/`
- Broad MIMIC benchmark: `results/mimic/fifth_benchmark/`
- Broad transfer: `results/cross_domain/seventh_transfer/`
- Non-ICU liver MIMIC extension: `results/mimic/ninth_non_icu_liver_prediction/`
- Non-ICU liver transfer: `results/cross_domain/ninth_non_icu_liver_transfer/`
- Manuscript tables and figures: `results/manuscript/eighth_package/`

Broad MIMIC and non-ICU liver MIMIC are separate result lines. Do not merge their metrics into one benchmark.

Excluded from GitHub:

- patient-level raw data
- training checkpoints
- prediction `.npz` files
- raw training logs
- archived planning documents
