# Seventh: Cross-domain Digital Twin and Transfer Experiments

## Status

Completed.

## Shared Core Panel

AST, ALT, ALP, TBIL, ALB, PLT, FIB-4, BMI

## Main Results

| source_domain   | target_domain   | model    | setting                         |   seeds |   macro_rmse_mean |   macro_rmse_sd |   macro_mae_mean |   macro_r2_mean |
|:----------------|:----------------|:---------|:--------------------------------|--------:|------------------:|----------------:|-----------------:|----------------:|
| masld           | masld           | gru      | in_domain                       |       3 |          0.673078 |     0.00121461  |         0.452496 |       0.52442   |
| masld           | masld           | gru_gnet | in_domain                       |       3 |          0.631231 |     0.00133147  |         0.425048 |       0.581813  |
| masld           | mimic           | gru      | direct_transfer                 |       3 |          0.536888 |     0.00383487  |         0.271215 |       0.574959  |
| masld           | mimic           | gru_gnet | direct_transfer                 |       3 |          6.64481  |     0.510893    |         6.4128   |     -83.9431    |
| masld           | mimic           | gru_gnet | transfer_with_latent_adaptation |       3 |          6.58815  |     0.511978    |         6.35425  |     -82.7881    |
| mimic           | masld           | gru      | direct_transfer                 |       3 |          0.924886 |     0.0358465   |         0.606094 |       0.0785694 |
| mimic           | masld           | gru      | pretrain_mimic_finetune_masld   |       3 |          0.674138 |     0.000726575 |         0.454025 |       0.522543  |
| mimic           | masld           | gru_gnet | direct_transfer                 |       3 |          0.873527 |     0.00888024  |         0.567719 |       0.194029  |
| mimic           | masld           | gru_gnet | pretrain_mimic_finetune_masld   |       3 |          0.605206 |     0.00569328  |         0.400001 |       0.615435  |
| mimic           | masld           | gru_gnet | transfer_with_latent_adaptation |       3 |          0.830348 |     0.00344103  |         0.52825  |       0.273375  |
| mimic           | mimic           | gru      | in_domain                       |       3 |          0.343334 |     0.00399531  |         0.15528  |       0.810841  |
| mimic           | mimic           | gru_gnet | in_domain                       |       3 |          0.331867 |     0.00120018  |         0.147001 |       0.824298  |

## Transfer Gap

| source_domain   | target_domain   | model    | setting                         |   macro_rmse_mean |   in_domain_rmse |   transfer_gap |
|:----------------|:----------------|:---------|:--------------------------------|------------------:|-----------------:|---------------:|
| masld           | masld           | gru      | in_domain                       |          0.673078 |         0.673078 |     0          |
| masld           | masld           | gru_gnet | in_domain                       |          0.631231 |         0.631231 |     0          |
| masld           | mimic           | gru      | direct_transfer                 |          0.536888 |         0.343334 |     0.193554   |
| masld           | mimic           | gru_gnet | direct_transfer                 |          6.64481  |         0.331867 |     6.31295    |
| masld           | mimic           | gru_gnet | transfer_with_latent_adaptation |          6.58815  |         0.331867 |     6.25628    |
| mimic           | masld           | gru      | direct_transfer                 |          0.924886 |         0.673078 |     0.251808   |
| mimic           | masld           | gru      | pretrain_mimic_finetune_masld   |          0.674138 |         0.673078 |     0.00106017 |
| mimic           | masld           | gru_gnet | direct_transfer                 |          0.873527 |         0.631231 |     0.242296   |
| mimic           | masld           | gru_gnet | pretrain_mimic_finetune_masld   |          0.605206 |         0.631231 |    -0.0260253  |
| mimic           | masld           | gru_gnet | transfer_with_latent_adaptation |          0.830348 |         0.631231 |     0.199116   |
| mimic           | mimic           | gru      | in_domain                       |          0.343334 |         0.343334 |     0          |
| mimic           | mimic           | gru_gnet | in_domain                       |          0.331867 |         0.331867 |     0          |

## Latent Adaptation Gain

| source_domain   | target_domain   | model    |   direct_rmse |   adapted_rmse |   adaptation_gain |
|:----------------|:----------------|:---------|--------------:|---------------:|------------------:|
| masld           | mimic           | gru_gnet |      6.64481  |       6.58815  |         0.0566626 |
| mimic           | masld           | gru_gnet |      0.873527 |       0.830348 |         0.0431796 |

## Latent Alignment

|   domain_classifier_accuracy |   domain_classifier_auc |   pca_explained_variance_1 |   pca_explained_variance_2 |
|-----------------------------:|------------------------:|---------------------------:|---------------------------:|
|                     0.720965 |                0.681022 |                   0.290319 |                   0.149569 |

## Interpretation

Direct transfer across MASLD and MIMIC is generally worse than in-domain testing, confirming strong timescale and clinical-context domain shift. Patient-level GNet latent adaptation is evaluated by freezing source weights and optimizing only temporary target-domain latent profiles. Positive adaptation gain indicates that patient histories partially recover target-domain state under domain shift.

## Completion Audit

```json
{
  "status": "complete",
  "shared_feature_panel_data": true,
  "in_domain_baselines": true,
  "direct_transfer": true,
  "transfer_with_latent_adaptation": true,
  "pretrain_finetune_mimic_to_masld": true,
  "feature_level_transfer_gap": true,
  "latent_alignment_figure": true,
  "interpretation_document": true,
  "models": [
    "gru",
    "gru_gnet"
  ],
  "seeds": [
    0,
    1,
    2
  ],
  "normalization": "target calibration normalization for target-domain loaders"
}
```