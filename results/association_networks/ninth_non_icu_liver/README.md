# Sixth: Association Network Analysis

## Status

Completed.

## Outputs

```text
/mnt/sda/nph/project/g-net/results/association_networks/ninth_non_icu_liver
```

## Main Static Association Findings

Conserved same-time Spearman edges: 8
MASLD-specific same-time edges: 7
MIMIC-specific same-time edges: 6

Top conserved static edges:

| feature_i   | feature_j   |   effect_masld |   effect_mimic |   q_value_masld |   q_value_mimic |
|:------------|:------------|---------------:|---------------:|----------------:|----------------:|
| AST         | ALT         |       0.792617 |       0.750519 |    0            |    0            |
| FIB-4       | PLT         |      -0.615264 |      -0.807654 |    0            |    0            |
| FIB-4       | AST         |       0.322551 |       0.381458 |    0            |    0            |
| ALT         | ALP         |       0.254511 |       0.322671 |    0            |    0            |
| FIB-4       | ALB         |      -0.205542 |      -0.174036 |    5.70771e-161 |    1.08132e-120 |
| AST         | ALP         |       0.202972 |       0.348426 |    1.73186e-211 |    0            |
| PLT         | TBIL        |      -0.160074 |      -0.254249 |    1.83052e-128 |    0            |
| FIB-4       | TBIL        |       0.124082 |       0.442067 |    2.36646e-77  |    0            |

## Graph Similarity

| network                 |   n_edges_compared |   cosine_similarity |   pearson_edge_weight_correlation |   frobenius_edge_distance |   spectral_distance |   top_10pct_edge_overlap |   top_20pct_edge_overlap |
|:------------------------|-------------------:|--------------------:|----------------------------------:|--------------------------:|--------------------:|-------------------------:|-------------------------:|
| same_time_spearman      |                 36 |            0.693195 |                          0.688884 |                  1.14229  |            0.414202 |                      0.5 |                      0.5 |
| lagged_directed_ridge   |                 72 |            0.732338 |                          0.722846 |                  0.406808 |            1.1403   |                      0.5 |                      0.4 |
| counterfactual_response |                 72 |            0.732338 |                          0.724049 |                  0.406808 |            1.14499  |                      0.5 |                      0.4 |

## Completion Audit

```json
{
  "status": "complete",
  "masld_same_time_correlation_matrix": true,
  "mimic_same_time_correlation_matrix": true,
  "masld_lagged_influence_matrix": true,
  "mimic_lagged_influence_matrix": true,
  "masld_counterfactual_response_matrix": true,
  "mimic_counterfactual_response_matrix": true,
  "shared_specific_reversed_edge_tables": true,
  "bootstrap_ci_and_fdr": true,
  "graph_level_similarity_metrics": true,
  "n_bootstrap": 1000,
  "edge_threshold": 0.1,
  "min_pair_n": 30,
  "features": [
    "FIB-4",
    "AST",
    "ALT",
    "PLT",
    "ALP",
    "TBIL",
    "ALB",
    "BMI",
    "glucose"
  ]
}
```

## Interpretation

Same-time networks are estimated using Spearman correlations with patient/admission-level bootstrap confidence intervals and FDR correction. Directed lagged networks are standardized one-step predictive associations, not causal effects. Counterfactual response matrices report the expected standardized next-state response to a one-standard-deviation perturbation under the fitted lagged predictive model.