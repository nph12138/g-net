# Eighth: Figures, Tables, and Writing Plan

## Status

Completed.

## Recommended Title

**Cross-timescale patient digital twins reveal conserved and context-specific liver-metabolic biomarker couplings in chronic MASLD and acute hospitalization**

## Manuscript Package

```text
/mnt/sda/nph/project/g-net/results/manuscript/eighth_package
```

## Main Tables

### Table 1. Cohort and Feature Summary

| Cohort   |   Patients/subjects | Admissions   |   Prediction samples/transitions | Temporal representation                 | Main task                           |   Features modeled |   Age, mean | Female proportion or coded gender mean   |   BMI, median |   FIB-4 observed values |   FIB-4 missing fraction |
|:---------|--------------------:|:-------------|---------------------------------:|:----------------------------------------|:------------------------------------|-------------------:|------------:|:-----------------------------------------|--------------:|------------------------:|-------------------------:|
| MASLD    |               13142 | NA           |                            15934 | Irregular health examination visits     | Up to 4 recent visits -> next visit |                 28 |   -0.315347 | 0.7056003652412114                       |       20.0796 |                  104164 |                0.207396  |
| MIMIC-IV |               18598 | 29876        |                           119504 | 24-hour bins over first 5 hospital days | Day 1-4 -> day 5                    |                 14 |   58.7232   | available as static gender               |       27.2    |                  137912 |                0.0767707 |

### Table 2. MASLD Prediction Results

| model            |   n | Macro RMSE    | Macro MAE     | Macro R2      | Micro RMSE    | Relative improvement   |
|:-----------------|----:|:--------------|:--------------|:--------------|:--------------|:-----------------------|
| gru_gnet         |   5 | 0.645 ± 0.001 | 0.444 ± 0.003 | 0.548 ± 0.001 | 0.653 ± 0.001 | +5.21%                 |
| gru_gnet_knn     |   5 | 0.648 ± 0.001 | 0.446 ± 0.002 | 0.545 ± 0.000 | 0.655 ± 0.000 | +4.82%                 |
| transformer_gnet |   5 | 0.656 ± 0.003 | 0.453 ± 0.005 | 0.533 ± 0.003 | 0.663 ± 0.002 | +5.41%                 |
| gru_gobs         |   5 | 0.678 ± 0.001 | 0.467 ± 0.002 | 0.501 ± 0.001 | 0.687 ± 0.001 | +0.35%                 |
| gru              |   5 | 0.681 ± 0.001 | 0.469 ± 0.003 | 0.497 ± 0.002 | 0.689 ± 0.001 | -                      |
| transformer      |   5 | 0.694 ± 0.001 | 0.482 ± 0.002 | 0.479 ± 0.002 | 0.701 ± 0.002 | -                      |

### Table 3. MIMIC Prediction Results

| model              |   n | Final Macro RMSE   | Final Macro MAE   | Final Macro R2   | All-transition RMSE   | Relative improvement   |
|:-------------------|----:|:-------------------|:------------------|:-----------------|:----------------------|:-----------------------|
| gru_gnet           |   5 | 0.440 ± 0.008      | 0.284 ± 0.009     | 0.579 ± 0.016    | 0.514 ± 0.010         | +2.10%                 |
| gru_gobs           |   5 | 0.447 ± 0.008      | 0.293 ± 0.009     | 0.541 ± 0.021    | 0.528 ± 0.008         | +0.57%                 |
| gru_gnet_knn       |   5 | 0.448 ± 0.012      | 0.289 ± 0.012     | 0.565 ± 0.020    | 0.519 ± 0.011         | +0.45%                 |
| gru                |   5 | 0.450 ± 0.013      | 0.297 ± 0.014     | 0.529 ± 0.046    | 0.535 ± 0.007         | -                      |
| transformer_gnet   |   5 | 0.462 ± 0.008      | 0.298 ± 0.008     | 0.544 ± 0.021    | 0.540 ± 0.005         | -2.67%                 |
| transformer        |   5 | 0.466 ± 0.006      | 0.303 ± 0.009     | 0.528 ± 0.010    | 0.557 ± 0.009         | -3.62%                 |
| gru_gnet_trans     |   5 | 0.474 ± 0.012      | 0.304 ± 0.013     | 0.522 ± 0.024    | 0.474 ± 0.012         | -5.35%                 |
| gru_gnet_trans_knn |   5 | 0.481 ± 0.010      | 0.315 ± 0.015     | 0.508 ± 0.025    | 0.481 ± 0.010         | -6.87%                 |

### Table 4. Conserved and Dataset-specific Associations

| edge          |   MASLD effect |   MIMIC effect | edge_class     |   MASLD q |   MIMIC q | Biological interpretation                        |
|:--------------|---------------:|---------------:|:---------------|----------:|----------:|:-------------------------------------------------|
| GGT - ALP     |          0.25  |          0.684 | conserved      | 0         | 2.96e-164 | Bilirubin/cholestasis or acute severity coupling |
| FIB-4 - TC    |          0.08  |         -0.349 | MIMIC-specific | 1.84e-32  | 1.47e-54  | Fibrosis/severity or platelet-coupled axis       |
| AST - TBIL    |          0.061 |          0.485 | MIMIC-specific | 1.99e-20  | 0         | Bilirubin/cholestasis or acute severity coupling |
| ALB - HDL-C   |         -0.111 |          0.298 | reversed       | 1.97e-48  | 1.7e-23   | Context-specific biomarker coupling              |
| GGT - BMI     |          0.342 |         -0.067 | MASLD-specific | 0         | 0.0488    | Adiposity-metabolic/liver injury coupling        |
| TBIL - ALB    |          0.176 |         -0.229 | reversed       | 1.13e-121 | 0         | Bilirubin/cholestasis or acute severity coupling |
| ALT - BMI     |          0.371 |         -0.011 | MASLD-specific | 0         | 0.000244  | Adiposity-metabolic/liver injury coupling        |
| TBIL - HDL-C  |         -0.005 |         -0.377 | MIMIC-specific | 0.47      | 5.26e-55  | Bilirubin/cholestasis or acute severity coupling |
| AST - ALB     |          0.144 |         -0.219 | reversed       | 1.47e-81  | 0         | Context-specific biomarker coupling              |
| ALT - GGT     |          0.634 |          0.274 | conserved      | 0         | 1.06e-21  | Context-specific biomarker coupling              |
| FIB-4 - TBIL  |          0.124 |          0.471 | conserved      | 2.13e-77  | 0         | Fibrosis/severity or platelet-coupled axis       |
| ALP - ALB     |          0.103 |         -0.23  | reversed       | 3.1e-42   | 0         | Bilirubin/cholestasis or acute severity coupling |
| ALP - TBIL    |         -0.013 |          0.317 | MIMIC-specific | 0.0579    | 0         | Bilirubin/cholestasis or acute severity coupling |
| ALT - TG      |          0.37  |          0.06  | MASLD-specific | 0         | 1.27e-05  | Context-specific biomarker coupling              |
| ALT - ALB     |          0.22  |         -0.09  | MASLD-specific | 3.87e-194 | 1.85e-120 | Context-specific biomarker coupling              |
| ALB - TG      |          0.107 |         -0.202 | reversed       | 6.86e-46  | 1.58e-30  | Context-specific biomarker coupling              |
| AST - TC      |          0.172 |         -0.129 | reversed       | 1.55e-149 | 2.35e-08  | Lipid/metabolic coupling                         |
| FIB-4 - LDL-C |         -0.02  |         -0.312 | MIMIC-specific | 0.00312   | 1.18e-36  | Fibrosis/severity or platelet-coupled axis       |
| TBIL - TC     |          0.001 |         -0.29  | MIMIC-specific | 0.907     | 2.75e-37  | Lipid/metabolic coupling                         |
| PLT - GGT     |         -0.035 |          0.24  | MIMIC-specific | 9.05e-08  | 4.1e-17   | Fibrosis/severity or platelet-coupled axis       |

## Figure Inventory

| figure    | content                                  | source_file                                                                                   | status_or_note                                                                  | exists   |
|:----------|:-----------------------------------------|:----------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------|:---------|
| Figure 1  | Study overview schematic                 | needs design                                                                                  | Create final graphical schematic in BioRender/Illustrator from docs/eighth plan | False    |
| Figure 2A | MIMIC 24h missingness heatmap            | results/mimic/time_step_design/missingness_heatmap_24h_5step.png                              | Use with cohort flowchart                                                       | True     |
| Figure 2B | MIMIC time-window sample size comparison | results/mimic/time_step_design/time_window_sample_size_summary.csv                            | Convert to bar/line panel if desired                                            | True     |
| Figure 3A | MASLD model RMSE                         | results/masld/fourth_benchmark/figure3a_masld_model_rmse.png                                  | Ready                                                                           | True     |
| Figure 3B | MASLD feature-wise RMSE                  | results/masld/fourth_benchmark/figure3b_feature_wise_rmse_heatmap.png                         | Ready                                                                           | True     |
| Figure 3C | MASLD latent phenotype PCA/t-SNE         | results/masld/fourth_benchmark/figure3c_patient_latent_pca_tsne.png                           | Ready                                                                           | True     |
| Figure 3D | History length ablation                  | results/masld/fourth_benchmark/figure3d_history_length_ablation.png                           | Ready                                                                           | True     |
| Figure 4A | MIMIC model RMSE                         | results/mimic/fifth_benchmark/figure4a_mimic_model_rmse.png                                   | Ready                                                                           | True     |
| Figure 4B | MIMIC feature-wise RMSE                  | results/mimic/fifth_benchmark/figure4b_mimic_feature_rmse_heatmap.png                         | Ready                                                                           | True     |
| Figure 4D | MIMIC time-window sensitivity            | results/mimic/fifth_benchmark/figure4d_time_window_sensitivity.png                            | Ready                                                                           | True     |
| Figure 5A | MASLD static association network         | results/association_networks/sixth_analysis/figure5_masld_static_network.png                  | Ready                                                                           | True     |
| Figure 5B | MIMIC static association network         | results/association_networks/sixth_analysis/figure5_mimic_static_network.png                  | Ready                                                                           | True     |
| Figure 5C | Conserved static association network     | results/association_networks/sixth_analysis/figure5c_conserved_static_network.png             | Ready                                                                           | True     |
| Figure 5D | Static differential heatmap              | results/association_networks/sixth_analysis/figure5d_static_differential_heatmap.png          | Ready                                                                           | True     |
| Figure 6A | MASLD lagged influence                   | results/association_networks/sixth_analysis/figure6_masld_lagged_influence_heatmap.png        | Ready                                                                           | True     |
| Figure 6B | MIMIC lagged influence                   | results/association_networks/sixth_analysis/figure6_mimic_lagged_influence_heatmap.png        | Ready                                                                           | True     |
| Figure 6C | MASLD counterfactual response            | results/association_networks/sixth_analysis/figure6_masld_counterfactual_response_heatmap.png | Ready                                                                           | True     |
| Figure 6D | MIMIC counterfactual response            | results/association_networks/sixth_analysis/figure6_mimic_counterfactual_response_heatmap.png | Ready                                                                           | True     |
| Figure 7B | Transfer gap                             | results/cross_domain/seventh_transfer/figure7b_transfer_gap_barplot.png                       | Ready                                                                           | True     |
| Figure 7C | Adaptation gain                          | results/cross_domain/seventh_transfer/figure7c_adaptation_gain.png                            | Ready                                                                           | True     |
| Figure 7D | Feature-level transferability            | results/cross_domain/seventh_transfer/figure7d_feature_transferability_heatmap.png            | Ready                                                                           | True     |
| Figure 7E | Latent PCA alignment                     | results/cross_domain/seventh_transfer/figure7e_latent_pca_alignment.png                       | Ready                                                                           | True     |

## Draft Abstract

**Background:** Chronic metabolic liver disease and acute hospitalization both perturb liver-metabolic biomarkers, but whether biomarker couplings are conserved across these timescales remains unclear.

**Methods:** We developed a patient-adaptive GNet digital twin framework for next-state prediction and biomarker coupling analysis across a longitudinal MASLD health-examination cohort and MIMIC-IV acute hospitalization trajectories. MASLD was modeled using irregular real visits with up to four historical states, while MIMIC-IV was harmonized into 24-hour bins over the first five hospital days. We evaluated prediction, same-time and lagged association networks, counterfactual perturbation responses, and cross-domain transfer.

**Results:** In MASLD, GRU-GNet achieved the best prediction performance among main models (Macro RMSE 0.645 ± 0.001). In MIMIC-IV, patient-level GRU-GNet also achieved the best final-transition performance (Macro RMSE 0.440 ± 0.008). Same-time association networks showed a moderate conserved backbone across domains (cosine similarity 0.65), including AST-ALT, FIB-4-PLT, and lipid-axis edges. MASLD-specific edges were enriched for BMI, TG, HDL-C, GGT, and transaminases, whereas MIMIC-specific edges involved TBIL, ALP, AST/ALT, and lipid suppression patterns. Cross-domain transfer showed strong domain shift, but MIMIC pretraining followed by MASLD finetuning improved GRU-GNet beyond MASLD in-domain training (Macro RMSE 0.605 vs 0.631).

**Conclusions:** Patient digital twins can model liver-metabolic trajectories across chronic and acute timescales and reveal both conserved physiological constraints and context-specific biomarker couplings. Transferability is partial and requires target-domain calibration, highlighting the distinct biology of chronic MASLD progression and acute hospitalization.

## Methods Skeleton

1. **Study cohorts:** MASLD longitudinal health examinations and MIMIC-IV hospitalization records.
2. **Biomarker harmonization:** Map liver-metabolic features across cohorts; derive FIB-4 in MIMIC; model lipid/GGT sparsity with masks; exclude waistline from cross-domain panels.
3. **Temporal representation:** MASLD irregular visits; MIMIC 24-hour bins over first five hospital days.
4. **Prediction task:** Up to four historical states -> next state; MASLD uses transition-based next-visit samples, not fixed five visits per patient.
5. **GNet digital twin:** Sequence encoder + observed profile `g_obs` + patient latent `g_latent`; masked loss; test-time latent adaptation.
6. **Association analysis:** Spearman same-time networks, lagged predictive influence, counterfactual response matrices, graph similarity.
7. **Cross-domain transfer:** Shared core panel; target calibration normalization; direct transfer, latent adaptation, and MIMIC-pretrain -> MASLD-finetune.
8. **Statistical analysis:** Mean ± SD over seeds; bootstrap CI; FDR correction; patient/admission-level splits.

## Results Narrative

1. **MIMIC-IV can be harmonized into a MASLD-like acute liver-metabolic trajectory.** A 24h x 5-step representation balances laboratory sparsity and sample size.
2. **Patient-level digital twins improve prediction in both chronic and acute settings.** GRU-GNet is the strongest main model in MASLD and MIMIC.
3. **Association networks reveal a conserved liver-metabolic backbone.** AST-ALT, FIB-4-PLT, FIB-4-AST, and lipid-axis edges are conserved.
4. **Context-specific couplings separate chronic MASLD from acute hospitalization.** MASLD-specific edges emphasize BMI/TG/GGT/metabolic axes; MIMIC-specific edges emphasize TBIL/ALP/cholestasis and acute severity.
5. **Cross-domain transfer is partial and asymmetric.** Direct transfer degrades, latent adaptation modestly helps, and MIMIC pretraining improves MASLD GNet after finetuning.

## Discussion Points

- The framework moves beyond predictive benchmarking by using patient digital twins as in silico perturbation engines.
- Conserved associations support shared physiological constraints across chronic and acute timescales.
- Dataset-specific edges provide mechanistic interpretation for transfer failures.
- MIMIC is an acute comparator, not a MASLD cohort; FIB-4 during hospitalization should be interpreted as a liver/severity index rather than pure chronic fibrosis.
- Counterfactual perturbations are model-based predictive responses, not causal interventions.
- External prospective validation is needed.

## Supplementary Tables

| Supplement | File | Content |
|---|---|---|
| Table S1 | `table_s1_mimic_itemid_mapping.csv` | MIMIC itemid mapping |
| Table S2 | `table_s2_mimic_timebin_coverage.csv` | MIMIC feature coverage by time bin |
| Table S3 | `table_s3_masld_all_model_results.csv` | MASLD all model results |
| Table S4 | `table_s4_mimic_all_model_results.csv` | MIMIC all model/window results |
| Table S5 | `table_s5_feature_wise_prediction_metrics_masld.csv`, `table_s5_feature_wise_prediction_metrics_mimic.csv` | Feature-wise prediction metrics |
| Table S6 | `table_s6_edge_level_bootstrap_ci.csv` | Edge-level bootstrap CI and FDR |
| Table S7 | `table_s7_cross_domain_transfer_results.csv` | Cross-domain transfer results |

## Submission Checklist

1. MASLD 5-seed benchmark complete.
2. MIMIC 24h x 5step data and benchmark complete.
3. MIMIC 12h/48h sensitivity complete.
4. Association networks and counterfactual matrices complete.
5. Cross-domain transfer complete.
6. Missingness and coverage reported.
7. All main figures have source files except Figure 1 schematic, which requires final visual design.
8. Methods explicitly states patient/admission-level splits and masked losses.
9. Limitations explicitly discuss acute MIMIC comparator, lipid/GGT sparsity, FIB-4 interpretation, and non-causal perturbations.

## Completion Audit

```json
{
  "status": "complete",
  "main_tables": true,
  "supplementary_tables": true,
  "figure_inventory": true,
  "ready_figures_copied": true,
  "manuscript_outline": true,
  "writing_plan_document": true,
  "recommended_title": "Cross-timescale patient digital twins reveal conserved and context-specific liver-metabolic biomarker couplings in chronic MASLD and acute hospitalization"
}
```
