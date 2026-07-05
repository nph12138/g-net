# Current Analysis Pack

## What is current

Use only the current result packages below:

- MASLD main benchmark: `results/masld/fourth_benchmark/`
- Broad MIMIC main benchmark: `results/mimic/fifth_benchmark/`
- Broad cross-domain transfer: `results/cross_domain/seventh_transfer/`
- Non-ICU liver MIMIC extension: `results/mimic/ninth_non_icu_liver_prediction/`
- Non-ICU liver transfer package: `results/cross_domain/ninth_non_icu_liver_transfer/`
- Manuscript tables and figures: `results/manuscript/eighth_package/`

## How to read the project

- Broad MIMIC and non-ICU liver MIMIC are separate result lines.
- Broad MIMIC answers the general acute-hospitalization question.
- Non-ICU liver MIMIC answers the more disease-aligned liver-metabolic question.
- MASLD remains the chronic-trajectory main benchmark.

## Key claims

- `gru_gnet` is the best MASLD model.
- `gru_gnet` is the best broad MIMIC final-transition model.
- The non-ICU liver cohort improves alignment with MASLD and keeps the same latent-profile story.
- Cross-domain transfer is possible, but direct transfer is weaker than in-domain testing.

## What not to use

- Archived planning and process docs under `legacy_archive/docs_archive_20260705/`
- Old raw-run directories such as `results/masld/main/` and `results/mimic/main/`
- Debug or smoke-test outputs
