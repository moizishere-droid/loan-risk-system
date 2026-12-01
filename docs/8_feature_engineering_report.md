# Phase 8 · Feature engineering

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

## 1. Objective

Notebook 06 adds ratios and interactions to the encoded and scaled base fields. The fitted pipeline preserves exact feature names and order in training and inference.

## 2. Engineered features

In the formulas below, each base symbol denotes the preprocessed, standardized input. The ratios are statistical features in the fitted design. Their values differ from ratios in raw financial units.

| Output | Formula before the second scaler |
| --- | --- |
| `income_to_loan_ratio` | income / amount |
| `loan_to_age_ratio` | amount / age |
| `income_per_emp_year` | income / (employment + 1) |
| Task-specific grade interaction | grade × rate for classification, grade × amount for regression |
| `loan_grade_x_loan_percent_income` | grade × loan/income feature |
| `person_age_x_person_emp_length` | age × employment |
| `debt_burden_score` | (amount × grade) / (income + 1) |

Exact zero denominators and non-finite ratio results become zero. Near-zero denominators can produce large finite values. The second StandardScaler fits the seven columns on the task's processed training rows.

## 3. Final model contract

| Task | Base inputs | Final width |
| --- | --- | ---: |
| Classification and GMM | Age, income, employment, amount, rate, loan/income, prior default, three home indicators and six purpose indicators | 23 |
| Regression | Age, income, employment, grade, amount, loan/income and three home indicators | 16 |

The design is fixed. The classifier receives grade through interactions. Observed status is excluded from final scoring, and regression excludes the observed rate. Runtime checks exact feature order and finite values. Changing formulas or selection requires retraining and fresh validation.

## 4. Saved outputs and checks

`models/Notebook_pipelines/fe_pipeline.joblib`, `data/engineered_data/`, [ordered feature lists](../models/Project_Parameter_Files/feature_lists.json) and [feature audit](feature_audit.json). The final evaluator independently refits the second scaler and verifies transformed rows. See [source](../src/feature_engineering_pipeline.py).
