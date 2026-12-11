# Measured results

Dataset: 10,000 rows, 339 failures (3.39%), 24 rows with more than one mode. SHA-256 `dc6630cd9b1f0f85...`.

Configuration: 5-fold stratified CV, 3-fold inner split for the threshold, cost ratio 10:1, seed 20240517.

## Cross-validation, threshold fitted inside each fold

| model | PR-AUC (mean) | PR-AUC (sd) | ROC-AUC (mean) | Recall (mean) | Precision (mean) | Alarms / 1000 | Cost / 1000 (FP units) | Threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| final_gbm_physics | 0.891 | 0.024 | 0.979 | 0.867 | 0.693 | 42.700 | 58.300 | 0.056 |
| baseline_logreg_raw | 0.423 | 0.070 | 0.898 | 0.599 | 0.268 | 76.200 | 191.900 | 0.766 |
| baseline_gbm_raw | 0.807 | 0.045 | 0.974 | 0.852 | 0.502 | 57.800 | 78.900 | 0.061 |
| baseline_isolation_forest | 0.103 | 0.031 | 0.731 | 0.133 | 0.158 | 29.200 | 318.700 | 0.971 |

Cost is in false-alarm units: one missed failure costs 10 and one false alarm costs 1. Means and standard deviations are across folds.

## Time-ordered holdout (last 30% of the run)

Trained on 7,000 rows (278 failures), tested on 3,000 rows (61 failures). Threshold 0.068 fitted on the training portion only.

| metric | value |
| --- | --- |
| PR-AUC | 0.801 |
| ROC-AUC | 0.959 |
| Recall | 0.754 |
| Precision | 0.767 |
| Alarms per 1000 | 20.0 |
| Cost per 1000 (FP units) | 54.7 |
| Brier | 0.0062 |

## Per-mode recall (out-of-fold, at the fitted threshold)

| mode | meaning | positives | caught | recall |
| --- | --- | --- | --- | --- |
| TWF | tool wear failure | 46 | 10 | 0.217 |
| HDF | heat dissipation failure | 115 | 115 | 1.000 |
| PWF | power failure | 95 | 94 | 0.989 |
| OSF | overstrain failure | 98 | 97 | 0.990 |
| RNF | random failure | 19 | 1 | 0.053 |
| unlabelled_failure | failure with no mode set | 9 | 0 | 0.000 |

## Per-failure-mode heads

| mode | positives | PR-AUC | ROC-AUC | recall at head threshold | alarms / 1000 |
| --- | --- | --- | --- | --- | --- |
| TWF | 46 | 0.098 | 0.960 | 0.022 | 0.1 |
| HDF | 115 | 1.000 | 1.000 | 1.000 | 11.5 |
| PWF | 95 | 0.929 | 0.999 | 1.000 | 11.8 |
| OSF | 98 | 0.997 | 1.000 | 0.969 | 10.4 |
| RNF | 19 | 0.004 | 0.633 | 0.000 | 0.0 |

## Sensitivity to the cost ratio

| cost ratio | threshold (mean) | threshold (min) | threshold (max) | recall | precision | alarms / 1000 | cost / 1000 (FP units) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.000 | 0.613 | 0.311 | 0.703 | 0.764 | 0.938 | 27.600 | 9.700 |
| 2.000 | 0.388 | 0.191 | 0.703 | 0.791 | 0.907 | 29.600 | 17.000 |
| 5.000 | 0.138 | 0.061 | 0.328 | 0.841 | 0.776 | 37.300 | 35.800 |
| 10.000 | 0.056 | 0.034 | 0.085 | 0.867 | 0.693 | 42.700 | 58.300 |
| 20.000 | 0.008 | 0.005 | 0.011 | 0.903 | 0.423 | 72.500 | 107.900 |
| 50.000 | 0.002 | 0.001 | 0.004 | 0.953 | 0.259 | 134.600 | 182.300 |

## Fixed thresholds, for comparison (out-of-fold probabilities)

| threshold | recall | precision | alarms / 1000 | cost / 1000 (FP units) |
| --- | --- | --- | --- | --- |
| 0.050 | 0.864 | 0.677 | 43.300 | 60.000 |
| 0.100 | 0.853 | 0.757 | 38.200 | 59.300 |
| 0.200 | 0.832 | 0.865 | 32.600 | 61.400 |
| 0.300 | 0.814 | 0.899 | 30.700 | 66.100 |
| 0.500 | 0.779 | 0.933 | 28.300 | 76.900 |
| 0.700 | 0.755 | 0.948 | 27.000 | 84.400 |
| 0.900 | 0.687 | 0.979 | 23.800 | 106.500 |

## Permutation importance (cost increase when a feature is shuffled)

| feature | cost increase |
| --- | --- |
| wear_torque | 269.0 |
| power_w | 153.0 |
| Torque [Nm] | 13.0 |
| Tool wear [min] | 12.0 |
| type_L | 10.0 |
| Rotational speed [rpm] | 5.0 |
| Process temperature [K] | 2.0 |
| Air temperature [K] | 1.0 |
| type_M | 0.0 |
| power_ratio | 0.0 |
| temp_ratio | 0.0 |
| wear_fraction | 0.0 |

## Explainer

- selected: `template`
- note: LLM explainer not configured; set PDM_LLM_MODEL and PDM_LLM_API_KEY or OPENAI_API_KEY to enable it. Briefs below were rendered by the template.
