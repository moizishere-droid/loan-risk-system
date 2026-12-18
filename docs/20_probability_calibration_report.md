# Phase 20 — Probability calibration assessment

## Purpose and scope

Assess whether the deployed LightGBM classifier's predicted default probabilities agree with the observed default rates. The original ONNX classifier, preprocessing, feature engineering, recommendation threshold and all model artifacts remain unchanged. No new calibrator is fitted. The assessment covers the recorded-rate classifier (including its original training-fitted missing-rate imputation), **not** the chained new-applicant workflow or live production loans.

The original group-isolated classification test split contains 4,865 rows with binary public outcome labels. Inputs and outcomes use the same pinned model repository revision and SHA-256 integrity checks as the rest of the application. The public dataset has previously been explored; this is internal held-out evaluation, not independent or time-based validation.

## Actual results

| Metric | Result |
| --- | ---: |
| Test-set records | 4,865 |
| Observed default rate | 21.89% |
| Mean predicted default probability | 24.39% |
| Brier score | 0.0553 |
| Expected calibration error (5 equal-width bins) | 2.50 pp |
| Expected calibration error (10 bins) | 2.81 pp |
| Expected calibration error (20 bins) | 2.91 pp |

The Brier score is mean squared error between each default probability and its binary label. Expected calibration error (ECE) weights the absolute differences between a bin's mean prediction and observed rate by its sample count. ECE depends on binning; it is not a percentage of incorrectly classified loans.

| Probability band | Records | Mean prediction | Observed default | Observed − predicted (pp) |
| --- | ---: | ---: | ---: | ---: |
| 0–<20% | 3,413 | 4.26% | 3.87% | −0.40 |
| 20–<40% | 400 | 28.73% | 17.50% | −11.23 |
| 40–<60% | 154 | 48.49% | 26.62% | −21.87 |
| 60–<80% | 109 | 68.47% | 44.04% | −24.44 |
| 80–100% | 789 | 98.44% | 98.10% | −0.34 |

The weighted score is dominated by the lower and upper probability bands. Middle bands overestimate default risk substantially and have fewer observations. Therefore a modest aggregate ECE does **not** establish uniformly reliable probabilities. A future calibration improvement should fit a calibrator on training/validation data and reserve the held-out test set for evaluation; do not tune on these results. Fairness, real-world reliability and lending-policy suitability are separate questions.

## Application and reproduction

Workspace → Model Monitoring → Probability calibration → choose 5, 10 or 20 probability bands → Run calibration assessment. The reliability diagram, Brier score, ECE, count and signed gap are computed on demand from the original ONNX model and the labelled split; no applicant records are queried or written. CSV downloads contain only aggregate statistics, with probabilities and gaps in 0–1 units. Empty bands retain a count of zero and unavailable rates.

```powershell
python download_models.py
python -m checks.evaluate_calibration
python -m unittest discover -s checks -p 'test_*.py'
python checks/smoke_single_space.py
```

Machine-readable results for all three bin counts: [calibration_results.json](calibration_results.json).
