# MIMIC Time-step Design Outputs

This directory contains the completed outputs for the MIMIC time-step design
module.

Files:

- `time_window_sample_size_summary.csv`: strict modeling-cohort sample sizes for
  12h x 5 steps, 24h x 5 steps, and 48h x 3 steps.
- `missingness_by_feature_timebin_<window>.csv`: feature-by-time-bin missingness
  for each window.
- `missingness_heatmap_<window>.png` and `.svg`: heatmap figures for the paper or
  supplement.

Primary setting selected for the main experiment:

```text
24h x 5 steps: day1, day2, day3, day4 -> day5
```
