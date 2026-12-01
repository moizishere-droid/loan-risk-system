# Phase 9 · Baseline models

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

## 1. Objective and protocol

Notebook 07 fits scikit-learn references on the current engineered training partitions. Compare on the matching validation splits and use the same 0.60 cutoff as the selected classifier. No test rows enter baseline fitting or comparison.

## 2. Classification comparison

| Model | Setup | F1 | Accuracy | ROC-AUC |
| --- | --- | ---: | ---: | ---: |
| Dummy | Class prior | 0.0000 | 78.13% | 0.5000 |
| Logistic Regression | Balanced, maximum 2,000 iterations | 0.6394 | 82.60% | 0.8636 |
| Decision Tree | Balanced, depth 6, minimum leaf size 10 | 0.7732 | 91.03% | 0.8936 |
| Selected LightGBM from phase 10 | Balanced weighted boosting | 0.8377 | 93.52% | 0.9412 |

The dummy model predicts no defaults at the fixed cutoff. Its accuracy illustrates why positive-class F1 and recall matter.

## 3. Regression comparison

| Model | Setup | R² | RMSE (pp) | MAE (pp) |
| --- | --- | ---: | ---: | ---: |
| Dummy | Training mean rate | −0.0004 | 3.2344 | 2.6816 |
| Linear Regression | Ordinary least squares | 0.8762 | 1.1378 | 0.8905 |
| Decision Tree | Minimum leaf size 10 | 0.8843 | 1.0999 | 0.8631 |
| Selected Random Forest from phase 10 | 250 trees, minimum leaf size 3 | 0.9079 | 0.9812 | 0.7586 |

Compared with the validation tree, the selected classifier gains about 0.0646 F1. The selected rate model reduces validation RMSE by about 0.1187 percentage points. These are comparisons on the same data and protocol.

## 4. Saved outputs

[Baseline results](../models/Baseline_Results/baseline_results.json), [comparison code](../src/baselines.py), and [selected model metrics](verification_results.json).
