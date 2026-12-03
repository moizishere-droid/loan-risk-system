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

## 6. Supplemental classification and regression benchmark

This benchmark compares the fitted release models against newly trained challengers on the existing grouped split. The classifiers use the same 23 engineered columns and 4,861 validation rows. The rate models use the same 16 columns and 4,379 validation rows. All challengers fit only training rows, use seed 42, and receive four predetermined settings per family. Classification uses the same balanced training weights and cutoff of 0.60. Regression uses unweighted fits. The incumbent rows are references scored from the fitted release models. The release and challenger searches used different grids.

**Classification:** LightGBM led on validation F1. The closest challenger was Histogram Gradient Boosting (F1 0.8377 vs 0.8338).

| Model | F1 | Precision | Recall | ROC-AUC | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| LightGBM (deployed) | 0.8377 | 0.9260 | 0.7648 | 0.9412 | 0.8975 |
| Histogram Gradient Boosting | 0.8338 | 0.9234 | 0.7601 | 0.9393 | 0.8942 |
| Extra Trees | 0.8122 | 0.9675 | 0.6999 | 0.9261 | 0.8757 |
| Random Forest | 0.8103 | 0.9483 | 0.7074 | 0.9259 | 0.8773 |

**Rate estimation:** Random Forest led on validation R². The closest challenger was Extra Trees (R² 0.9079 vs 0.9076).

| Model | R² | RMSE (pp) | MAE (pp) |
| --- | ---: | ---: | ---: |
| Random Forest (deployed) | 0.9079 | 0.9812 | 0.7586 |
| Extra Trees | 0.9076 | 0.9829 | 0.7580 |
| Histogram Gradient Boosting | 0.9065 | 0.9888 | 0.7745 |
| LightGBM | 0.9065 | 0.9890 | 0.7755 |

Extra Trees had a slightly lower validation MAE than the deployed Random Forest (0.7580 vs 0.7586 pp). Random Forest led on the primary selection metric, R², and had lower RMSE.

The challenger tables show each family's best candidate by validation F1 or R². RMSE and MAE measure percentage points. These are validation results from a single split. The benchmark does not read test rows, save contenders, or replace deployment artifacts. A change of incumbent would require separate evaluation and export checks.

XGBoost and CatBoost could not be imported in the benchmark environment. PyPI was blocked when installing the missing dependencies, so there is no current-split result for those families.

[Full settings and results](challenger_validation_results.json) · [Benchmark script](../checks/benchmark_challengers.py)

```powershell
python checks/benchmark_challengers.py --output docs/challenger_validation_results.json
```
