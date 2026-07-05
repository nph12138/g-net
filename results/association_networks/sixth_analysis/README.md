# Sixth: Association Network Analysis

## Status

Completed.

## Outputs

```text
/mnt/sda/nph/project/g-net/results/association_networks/sixth_analysis
```

## Main Static Association Findings

Conserved same-time Spearman edges: 25
MASLD-specific same-time edges: 20
MIMIC-specific same-time edges: 17

Top conserved static edges:

| feature_i   | feature_j   |   effect_masld |   effect_mimic |   q_value_masld |   q_value_mimic |
|:------------|:------------|---------------:|---------------:|----------------:|----------------:|
| LDL-C       | TC          |       0.824369 |       0.881558 |               0 |     0           |
| AST         | ALT         |       0.792617 |       0.781066 |               0 |     0           |
| ALT         | GGT         |       0.63431  |       0.273822 |               0 |     1.06213e-21 |
| FIB-4       | PLT         |      -0.615264 |      -0.778642 |               0 |     0           |
| AST         | GGT         |       0.501296 |       0.235231 |               0 |     2.8136e-16  |
| GGT         | TG          |       0.470887 |       0.502328 |               0 |     1.77063e-14 |
| TG          | HDL-C       |      -0.377743 |      -0.245625 |               0 |     3.73053e-24 |
| TG          | TC          |       0.33913  |       0.362947 |               0 |     9.2431e-60  |
| FIB-4       | AST         |       0.322551 |       0.506309 |               0 |     0           |
| HDL-C       | TC          |       0.287894 |       0.440737 |               0 |     1.50863e-80 |

## Graph Similarity

| network                 |   n_edges_compared |   cosine_similarity |   pearson_edge_weight_correlation |   frobenius_edge_distance |   spectral_distance |   top_10pct_edge_overlap |   top_20pct_edge_overlap |
|:------------------------|-------------------:|--------------------:|----------------------------------:|--------------------------:|--------------------:|-------------------------:|-------------------------:|
| same_time_spearman      |                 91 |            0.650486 |                          0.62806  |                  1.98939  |            0.910524 |                      0.4 |                 0.473684 |
| lagged_directed_ridge   |                144 |            0.601436 |                          0.570374 |                  0.772814 |            0.955274 |                      0.4 |                 0.37931  |
| counterfactual_response |                144 |            0.601436 |                          0.568142 |                  0.772814 |            1.01783  |                      0.4 |                 0.37931  |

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
  "conserved_static_network_figure": true,
  "n_bootstrap": 1000,
  "edge_threshold": 0.1,
  "min_pair_n": 30,
  "features": [
    "FIB-4",
    "AST",
    "ALT",
    "PLT",
    "GGT",
    "ALP",
    "TBIL",
    "ALB",
    "BMI",
    "glucose",
    "TG",
    "HDL-C",
    "LDL-C",
    "TC"
  ]
}
```

## Interpretation

Same-time networks are estimated using Spearman correlations with patient/admission-level bootstrap confidence intervals and FDR correction. Directed lagged networks are standardized one-step predictive associations, not causal effects. Counterfactual response matrices report the expected standardized next-state response to a one-standard-deviation perturbation under the fitted lagged predictive model.