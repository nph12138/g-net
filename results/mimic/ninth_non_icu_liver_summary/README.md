# Ninth Non-ICU Liver MIMIC Results

## Status

Completed.

## Primary Cohort

Adult non-ICU ICD-defined liver disease admissions from MIMIC-IV 3.1.

```text
train admissions: 5,114
validation admissions: 1,101
test admissions: 1,117
features: FIB-4, AST, ALT, PLT, ALP, TBIL, ALB, BMI, glucose
```

## Prediction Benchmark

Best final-transition model:

```text
clinical_static / gru_gnet: Final Macro RMSE 0.274 ± 0.003
```

Core GRU baseline:

```text
Final Macro RMSE 0.282 ± 0.002
```

Clinical-static GRU-GNet:

```text
Final Macro RMSE 0.274 ± 0.003
```

Treatment-history GRU-GNet:

```text
Final Macro RMSE 0.276 ± 0.006
```

## Association Network

MASLD vs non-ICU liver MIMIC graph similarity:

```text
same-time Spearman cosine: 0.693
lagged directed cosine: 0.732
```

## Cross-domain Transfer

MIMIC non-ICU liver in-domain GRU-GNet:

```text
Macro RMSE 0.288 ± 0.004
```

MIMIC non-ICU liver pretrain -> MASLD finetune GRU-GNet:

```text
Macro RMSE 0.606 ± 0.002
```

## Key Interpretation

Restricting MIMIC to non-ICU liver disease admissions increases MASLD-MIMIC association-network similarity compared with the broad MIMIC cohort and preserves the benefit of patient-level GNet latent profiles. Clinical-static augmentation improves the patient-level GRU-GNet final-transition benchmark relative to biomarker-only GNet. Simple treatment-history concatenation did not further outperform clinical-static GRU-GNet, suggesting that inpatient treatment-aware digital twins may require a more explicit state-action architecture rather than treating interventions as ordinary sequence channels.

## Files

- `table_s9_2_prediction_benchmark.csv`
- `table_s9_4_graph_similarity.csv`
- `table_s9_5_cross_domain_transfer.csv`
- `table_s9_6_knn_audit.csv`
- `ninth_subgroup_metrics_summary.csv`
- `figure_s9c_prediction_rmse.png`
- `figure_s9d_graph_similarity.png`
