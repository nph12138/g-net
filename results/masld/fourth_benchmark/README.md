# MASLD Fourth Benchmark Outputs

This directory contains completed outputs for the MASLD prediction benchmark.

Key files:

- `main_model_summary_ranked.csv`: all 24 model variants, 5-seed aggregate.
- `main_text_model_summary.csv`: main-text subset.
- `feature_metrics_summary_5seed.csv`: feature-wise RMSE/MAE/R2/count summary.
- `history_length_ablation_summary.csv`: GRU and GRU-GNet history length ablation.
- `time_delta_ablation_summary.csv`: GRU and GRU-GNet time-delta ablation.
- `gru_gnet_seed0_latent_phenotypes.csv`: patient latent PCA/t-SNE/clusters.
- `fourth_benchmark_completion_audit.json`: completion audit.

Figures:

- `figure3a_masld_model_rmse.png`
- `figure3b_feature_wise_rmse_heatmap.png`
- `figure3c_patient_latent_pca_tsne.png`
- `figure3d_history_length_ablation.png`
- `time_delta_ablation_rmse.png`
