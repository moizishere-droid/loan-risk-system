# Phase 12 · Model explainability

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

## 1. Objective and method

Notebook 10 explains fitted LightGBM and Random Forest with SHAP TreeExplainer. The saved summary uses 32 training examples and a 50-row training background. The API builds explainers with a deterministic 100-row background. SHAP uses the original estimators, while ONNX provides predictions.

## 2. Sample results

| Task | Feature | Mean absolute SHAP |
| --- | --- | ---: |
| Classification | Interest rate | 1.0939 |
| Classification | Income | 0.7224 |
| Classification | VENTURE indicator | 0.6509 |
| Classification | Grade × rate | 0.6375 |
| Regression | Grade | 2.4638 |
| Regression | Loan-to-age ratio | 0.0554 |
| Regression | Income per employment year | 0.0456 |
| Regression | Age × employment | 0.0435 |

Classification explains raw score contributions. Regression contributions are in interest-rate percentage points. Absolute effects summarize magnitude, while signed effects explain an individual prediction relative to its background. Grade leads the sampled regression ranking and must be lender-assigned beforehand.

## 3. API explanation delivery

Separate positive from negative contributions and omit tiny impacts below the displayed precision. Return up to five per direction. The interface shows feature names, values and signed contributions. An absent one-hot category does not describe the applicant. A feature attribution explains model behavior and carries no causal interpretation. The 32-row ranking is descriptive.

## 4. Saved outputs

[Ranking evidence](explainability_results.json), SHAP contributions and expected-value arrays in `models/Project_Parameter_Files/shap_values/`, and [evaluation plots](figures/evaluation.png). See [summary source](../src/explainability.py) and [inference pipeline](../api/pipeline.py).
