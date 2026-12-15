# Experimental Outputs

## Main Experiment
- `paper/`: Full Features pipeline A-B-C.
- `paper/extended_experiments/`: Ablation Study and Gaussian Noise Robustness.

## Midterm
- `paper_no_lag_35/`: NoLag experiment, 35 candidate features.

## Final – Scenario C: Difference Features
- `paper_lag_difference/`: C54 intermediate version; 54 candidate features, without Delta_Appliances.
- `paper_lag_difference_appliance_delta_sife_midterm/`: C55 complete version; 55 candidate features, including Delta_Appliances.

## Final – Scenario D: Ensemble Forecasting
- `paper_lag_difference_appliance_delta_sife_midterm_ensemble/`: Baseline ensemble.
- `paper_lag_difference_appliance_delta_sife_midterm_ensemble_v2_ridge_diversity/`: V2 Ridge Stacking and Diversity.
- `paper_lag_difference_appliance_delta_sife_midterm_ensemble_v3_modern8/`: V3 Modern 8-Model Ensemble.

## Final XAI
- `xai_final_2026/`: Consolidated XAI outputs for C55 and D2.
- D3 explanation was skipped because of a native prediction OSError.

## Development
- `quick/`: Reduced-computation experiment for quick testing; not the final research result.

## Important
Keep the existing run-directory names unchanged because notebooks and scripts may reference them.
Do not delete or overwrite experiment outputs without checking their dependencies.
