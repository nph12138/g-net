# Ninth Cross-domain Transfer: Non-ICU Liver MIMIC

## Status

Completed.

## Shared Core Panel

AST, ALT, ALP, TBIL, ALB, PLT, FIB-4, BMI

## Main Results

| source_domain   | target_domain   | model    | setting                         |   seeds |   macro_rmse_mean |   macro_rmse_sd |   macro_mae_mean |   macro_r2_mean |
|:----------------|:----------------|:---------|:--------------------------------|--------:|------------------:|----------------:|-----------------:|----------------:|
| masld           | masld           | gru      | in_domain                       |       3 |          0.673078 |     0.00121461  |         0.452496 |      0.52442    |
| masld           | masld           | gru_gnet | in_domain                       |       3 |          0.631231 |     0.00133147  |         0.425048 |      0.581813   |
| masld           | mimic           | gru      | direct_transfer                 |       3 |          0.471998 |     0.00509211  |         0.269375 |      0.679271   |
| masld           | mimic           | gru_gnet | direct_transfer                 |       3 |          6.35067  |     0.486158    |         6.17218  |    -87.8981     |
| masld           | mimic           | gru_gnet | transfer_with_latent_adaptation |       3 |          6.29422  |     0.487005    |         6.1144   |    -86.7509     |
| mimic           | masld           | gru      | direct_transfer                 |       3 |          0.951658 |     0.0228008   |         0.619362 |      0.00417428 |
| mimic           | masld           | gru      | pretrain_mimic_finetune_masld   |       3 |          0.674095 |     0.000556851 |         0.454403 |      0.523177   |
| mimic           | masld           | gru_gnet | direct_transfer                 |       3 |          0.863067 |     0.0134443   |         0.564904 |      0.220383   |
| mimic           | masld           | gru_gnet | pretrain_mimic_finetune_masld   |       3 |          0.606329 |     0.00150012  |         0.400823 |      0.614088   |
| mimic           | masld           | gru_gnet | transfer_with_latent_adaptation |       3 |          0.820613 |     0.0141205   |         0.526306 |      0.292717   |
| mimic           | mimic           | gru      | in_domain                       |       3 |          0.299427 |     0.00196189  |         0.156844 |      0.865433   |
| mimic           | mimic           | gru_gnet | in_domain                       |       3 |          0.288236 |     0.00417168  |         0.150248 |      0.874585   |

## Transfer Gap

| source_domain   | target_domain   | model    | setting                         |   macro_rmse_mean |   in_domain_rmse |   transfer_gap |
|:----------------|:----------------|:---------|:--------------------------------|------------------:|-----------------:|---------------:|
| masld           | masld           | gru      | in_domain                       |          0.673078 |         0.673078 |     0          |
| masld           | masld           | gru_gnet | in_domain                       |          0.631231 |         0.631231 |     0          |
| masld           | mimic           | gru      | direct_transfer                 |          0.471998 |         0.299427 |     0.172572   |
| masld           | mimic           | gru_gnet | direct_transfer                 |          6.35067  |         0.288236 |     6.06243    |
| masld           | mimic           | gru_gnet | transfer_with_latent_adaptation |          6.29422  |         0.288236 |     6.00598    |
| mimic           | masld           | gru      | direct_transfer                 |          0.951658 |         0.673078 |     0.27858    |
| mimic           | masld           | gru      | pretrain_mimic_finetune_masld   |          0.674095 |         0.673078 |     0.00101717 |
| mimic           | masld           | gru_gnet | direct_transfer                 |          0.863067 |         0.631231 |     0.231836   |
| mimic           | masld           | gru_gnet | pretrain_mimic_finetune_masld   |          0.606329 |         0.631231 |    -0.0249025  |
| mimic           | masld           | gru_gnet | transfer_with_latent_adaptation |          0.820613 |         0.631231 |     0.189382   |
| mimic           | mimic           | gru      | in_domain                       |          0.299427 |         0.299427 |     0          |
| mimic           | mimic           | gru_gnet | in_domain                       |          0.288236 |         0.288236 |     0          |

## Latent Adaptation Gain

| source_domain   | target_domain   | model    |   direct_rmse |   adapted_rmse |   adaptation_gain |
|:----------------|:----------------|:---------|--------------:|---------------:|------------------:|
| masld           | mimic           | gru_gnet |      6.35067  |       6.29422  |         0.0564497 |
| mimic           | masld           | gru_gnet |      0.863067 |       0.820613 |         0.0424538 |

## Latent Alignment

|   domain_classifier_accuracy |   domain_classifier_auc |   pca_explained_variance_1 |   pca_explained_variance_2 |
|-----------------------------:|------------------------:|---------------------------:|---------------------------:|
|                     0.706013 |                0.676068 |                   0.281405 |                   0.132009 |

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