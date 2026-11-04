# Selected current models

LightGBM classification, Random Forest interest-rate regression and spherical GMM clustering were selected by current validation performance. The threshold was fixed before candidate fitting. Minimum GMM cluster-size eligibility prevents selecting a tiny outlier group solely for a high silhouette.

Notebook 11 records the already selected models and final test measurements; it does not use test metrics to choose a winner. `src/model_selection.py` derives the canonical metadata from the current verified run and actual fitted estimator parameters. Cluster labels are assigned from training income/loan-size profiles. “High Value Borrower” is a descriptive legacy label, not verified profitability or lower default risk.
