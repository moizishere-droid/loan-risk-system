# Training-only exploration

Current EDA reads the 22,682-row classification training partition only. It reports missingness, summary statistics and default fraction; details are in `training_data_profile.json`. `figures/training_overview.png` shows training distributions. Display-only 99th-percentile trimming makes the charts readable; it does not remove training records.

Validation and test distributions are not used for feature design here. Earlier charts and EDA numbers from different splits have been removed. Correlations and associations describe the sampled data and are not causal business rules.
