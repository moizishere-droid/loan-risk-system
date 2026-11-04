# Current held-out evaluation

| Task | Held-out rows | Current result |
|---|---:|---|
| Default classification | 4,865 | F1 **0.8375**, ROC-AUC **0.9498**, accuracy **93.44%** |
| Interest-rate regression | 4,401 | R² **0.9070**, RMSE **0.9746 percentage points**, MAE **0.7509 percentage points** |
| Borrower segmentation | 4,865 | Silhouette **0.2336** |
| New-applicant chain, using a predicted rate | 4,401 | F1 **0.8428**, ROC-AUC **0.9485** |

The classifier uses a supplied/observed rate for the full 4,865-row classification test. The new-applicant workflow uses a predicted rate on the shared 4,401-row cohort. Those are different cohorts and should not be presented as a direct gain from chaining.

All exact values, confusion matrices, AP, Brier score, ONNX errors and assertions are in `verification_results.json`. Regression error is measured in interest-rate percentage points. R² is explained variance, not exact-prediction accuracy. The full source and deployed models agree to <0.000001 probability error and <0.00001 percentage-point regression error on validation/test.

These are results from a controlled rebuild of a previously explored public dataset, not an independent external validation. The dataset has no borrower IDs: exact application-time profile grouping prevents matching profiles crossing partitions but cannot prove that different profiles belong to different real people. Loan grade must already be assigned when the system is used. Scores do not establish fairness, causality, calibration for a bank, or future economic performance.
