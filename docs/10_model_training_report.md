# Phase 10 · Training and validation experiments

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

## 1. Objective and inputs

Notebook 08 and [training code](../src/model.py) fit candidates on the engineered training matrices and compare them on validation. Classification and GMM use 22,682 training rows and 4,861 validation rows with 23 features. Regression uses 20,534 and 4,379 rows with 16 features. Seed 42 is fixed. Test data is reserved for phase 11.

## 2. Classification experiments

The default-class threshold is 0.60 across candidates. Balanced weights give default rows about 3.57 times the weight of non-defaults. Candidate 6 uses no class weights.

| Candidate | Trees | Learning rate | Leaves | Depth | Key override | Validation F1 |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| LightGBM-0 | 242 | 0.1541 | 79 | 7 | Recorded subsample 0.8583 | **0.837713** |
| LightGBM-1 | 350 | 0.050 | 31 | Unlimited | Min child samples 20 | 0.827231 |
| LightGBM-2 | 500 | 0.035 | 31 | Unlimited | Min child samples 30 | 0.825593 |
| LightGBM-3 | 400 | 0.050 | 63 | Unlimited | Min child samples 20 | 0.829268 |
| LightGBM-4 | 600 | 0.030 | 63 | Unlimited | Min child samples 30 | 0.830993 |
| LightGBM-5 | 400 | 0.050 | 31 | Unlimited | Min child samples 20, L2 3 | 0.822030 |
| LightGBM-6 | 450 | 0.040 | 63 | Unlimited | Min child samples 30, unweighted | 0.828556 |

The winner uses the default minimum of 20 child samples. Its subsample setting is inactive because subsample frequency is zero. These runs vary multiple parameters at once, so the results do not isolate the effect of weighting or any single setting.

## 3. Rate regression experiments

| Candidate | Trees | Features per split | Minimum leaf | Depth | Validation R² |
| --- | ---: | --- | ---: | --- | ---: |
| RandomForest-0 | 171 | sqrt | 2 | 15 | 0.905859 |
| RandomForest-1 | 250 | All | 3 | Unlimited | **0.907933** |
| RandomForest-2 | 250 | 70% | 3 | Unlimited | 0.907847 |
| RandomForest-3 | 250 | All | 8 | Unlimited | 0.907314 |
| RandomForest-4 | 250 | 70% | 8 | Unlimited | 0.907378 |
| RandomForest-5 | 250 | All | 15 | Unlimited | 0.906976 |

The first candidate also sets minimum split size to 8. The two leading validation scores are close, so the result supports the recorded choice for this split.

## 4. Segmentation experiments

Fit two GMM components with two initializations, covariance regularization of 0.00001, and up to 100 iterations. Calculate silhouette if the smaller validation cluster covers at least 10% of rows.

| Covariance | Smallest validation cluster | Silhouette |
| --- | ---: | ---: |
| Spherical | 25.53% | **0.226130** |
| Diagonal | 23.04% | 0.106999 |
| Tied | 16.66% | 0.174667 |
| Full | 17.48% | 0.162479 |

## 5. Saved outputs and validation scope

The winners are written to `models/Final_Models/` as joblib estimators. [Experiment records](training_experiments.json) preserve exact values and settings. The current run uses a single grouped validation split with fixed candidates. Historical Optuna, cross-validation and model-family results describe earlier experiments. CatBoost is absent from the current comparison.
