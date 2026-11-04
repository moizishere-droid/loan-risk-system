# Source-data validation

The unchanged dataset has 895 missing employment-length values, 3,116 missing interest rates and 165 exact duplicate rows. Five ages fall outside 18–100. Expected columns and class labels are checked. Missing employment and classification interest-rate inputs are imputed from training-only medians. Missing interest-rate targets are omitted for regression.

Validation output: `raw_data_validation.json`. Cleaning/splitting output: `data_split_audit.json`. Correlations cannot prove that a dataset is free of leakage; the current design also checks grouping, target exclusion and fitted statistics. No source-data timing or borrower identity guarantee is available.
