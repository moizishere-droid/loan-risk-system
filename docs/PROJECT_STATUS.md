# Current project status

See the [project guide](PROJECT_GUIDE.md) for the current application and model workflow. All final estimators were retrained after a shared group-isolated split. One current selected artifact set is retained.

| Task | Held-out rows | Current result |
|---|---:|---|
| Default classification | 4,865 | F1 **0.8375**, ROC-AUC **0.9498**, accuracy **93.44%** |
| Interest-rate regression | 4,401 | R² **0.9070**, RMSE **0.9746 percentage points**, MAE **0.7509 percentage points** |
| Borrower segmentation | 4,865 | Silhouette **0.2336** |
| New-applicant chain, using a predicted rate | 4,401 | F1 **0.8428**, ROC-AUC **0.9485** |

## Completed improvements

- Replaced mismatched production preprocessing with notebook-verified transformations.
- Rebuilt data arrangement: 32,408 cleaned records, 32,391 exact profile groups, zero matching-group overlap.
- Fitted all learned transformations on training only and independently checked fitted statistics.
- Removed target leakage paths and evaluated the complete new-applicant chain on 4,401 shared held-out records.
- Ran current baselines, validation-only model comparisons and final held-out evaluation.
- Corrected ONNX threshold rounding and verified full-set original/ONNX agreement.
- Corrected SHAP direction filtering and misleading explanation wording; recomputed summaries and plots.
- Added stricter input validation, automatic ratio calculation, current branding and release integrity checks.
- Added explicit user-operated model/data and Space publishing helpers. No remote publication was performed.
- Replaced stale phase reports and selected metadata. Notebook/source consistency is checked automatically.
- Added on-demand Evidently input monitoring and opt-in GitHub Actions CI/CD. The real Evidently integration test is required in CI; the local dependency download was unavailable. See [MLOps setup](MLOPS_SETUP.md).
- Added an on-demand, read-only [probability calibration assessment](20_probability_calibration_report.md) using the actual pinned ONNX classifier and labelled holdout. Brier score 0.0553, five-bin ECE 2.50 pp; middle probability bands overestimate risk. Models and recommendation threshold are unchanged.

## Interpretation and limits

These scores supersede earlier figures. They come from different, cleaner partitions, so small increases/decreases are not a controlled comparison with the original published results. Improved evaluation integrity is the main change. R² 0.9070 means about 90.70% of test-set interest-rate variation is explained, not 90.70% exact predictions. Grade is an important preassigned input; RMSE 0.9746 percentage points quantifies the remaining error.

These are results from a controlled rebuild of a previously explored public dataset, not an independent external validation. The dataset has no borrower IDs: exact application-time profile grouping prevents matching profiles crossing partitions but cannot prove that different profiles belong to different real people. Loan grade must already be assigned when the system is used. Scores do not establish fairness, causality, calibration for a bank, or future economic performance.

## Verification and remaining user steps

Current local test outputs are in `application_checks.json`. The account-free release uses new isolated workspace tables and does not delete existing hosted data. Remote PostgreSQL access from the current environment was blocked; no live deployment was made. The runtime manifest pins the unchanged published model revision.

Push application updates to GitHub and upload the Space. A model upload is needed when the fitted artifacts change. See [deployment commands](PUBLISH_COMMANDS.md).
