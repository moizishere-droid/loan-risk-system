# Leakage audit · current rebuilt release

The current release was rebuilt after examining the original notebooks and artifacts. Earlier metrics are not used as proof that the original workflow was free of leakage.

## What changed

1. Exact duplicates are removed before splitting, five impossible-age rows are excluded, chronological fields and income ratios are repaired deterministically, and duplicates introduced by those repairs are removed. The unchanged original CSV is retained for provenance.
2. Records are grouped using nine application-time fields: age, income, home ownership, employment length, loan intent, lender-assigned grade, loan amount, historical default flag and credit-history length. Outcome and interest rate are excluded from grouping. Group labels are used only to stratify the assignment.
3. A single 70/15/15 group split serves classification, regression and the combined workflow. Matching profiles cannot cross partitions. Regression rows lacking an interest-rate target are omitted after assignment, without imputing the target.
4. Imputation, IQR bounds, encoding, base scaling and engineered-feature scaling are fitted on training only. Evaluation independently refits their statistics on the training rows, checks agreement and verifies fitted row counts.
5. `loan_status` is absent from regression input CSVs and both final feature sets. A constant internal placeholder is never used by a predictive estimator. `loan_int_rate` is absent from regression features.
6. All current candidate estimators were newly fitted. Training code opens only training and validation files. Selection uses validation F1, R² or eligible silhouette; classification threshold 0.6 is fixed. Test results do not choose the winner. Original CV scores and original test-based selection claims have been removed from current documentation.
7. The new-applicant chain is evaluated on all 4,401 regression-test records, which are also held out from the classifier. This replaces evaluating a chain on rows the regressor may have seen during training.

## Evidence

- `data_split_audit.json`: 32,408 cleaned rows, 32,391 profile groups, zero profile-group overlap.
- `preprocessing_audit.json` and `feature_audit.json`: fitted row counts match training counts (22,682 classification; 20,534 regression).
- `verification_results.json`: shared partition assertions, training-statistics refit checks, target exclusions, input reconstruction and full ONNX parity.
- `training_experiments.json`: validation-only candidate comparison.
- Notebooks 03, 05, 06, 08 and 09 contain executed code and assertions; matching source is checked automatically.

## What this does not establish

These are results from a controlled rebuild of a previously explored public dataset, not an independent external validation. The dataset has no borrower IDs: exact application-time profile grouping prevents matching profiles crossing partitions but cannot prove that different profiles belong to different real people. Loan grade must already be assigned when the system is used. Scores do not establish fairness, causality, calibration for a bank, or future economic performance.

Interest-rate prediction assumes that a lender-assigned grade exists at application time. If a grade were calculated using future outcomes or the unknown target, it would be a leakage source. The public dataset does not supply enough provenance to independently validate how grades were assigned. A real bank would need timestamped feature provenance, borrower-level identifiers, an external/time-based test, fairness review and probability calibration appropriate to its use case.

No fresh cross-validation score is claimed. If CV is added, preprocessing and feature fitting must happen inside each training fold, with group isolation preserved.
