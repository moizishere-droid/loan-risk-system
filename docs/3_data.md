# Phase 3 · Data collection and provenance

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

## 1. Objective

Preserve the public loan dataset byte-for-byte and trace each derivative back to its source. Notebook 01 reads and inspects the CSV. The configured loader uses pandas and the raw path in the YAML configuration.

## 2. Source and field roles

[Credit Risk Dataset on Kaggle](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) · 32,581 raw rows × 12 fields.

| Role | Fields |
| --- | --- |
| Applicant profile | `person_age`, `person_income`, `person_home_ownership`, `person_emp_length` |
| Loan context | `loan_intent`, `loan_grade`, `loan_amnt` |
| Observed rate | `loan_int_rate` is an input for classification and the target for regression |
| Observed default | `loan_status` is the classification target |
| Affordability and history | `loan_percent_income`, `cb_person_default_on_file`, `cb_person_cred_hist_length` |

Raw SHA-256 is `ce3c6d2167717bf1627d1c0c81cbccd28323cd4aa7b96d542599366d5ff6aac8`. The dataset has no borrower ID or CNIC.

## 3. Saved data stages

| Artifact | Purpose |
| --- | --- |
| `data/raw_data/credit_risk_dataset.csv` | Exact source CSV |
| `data/cleaned_data/credit_risk_cleaned.csv` | 32,408 rows after deterministic cleaning. Keeps the observed targets for analysis |
| `data/split_assignments.csv` and `data/splits/` | Shared profile assignments and task-specific inputs/targets |
| `data/processed_data/` and `data/engineered_data/` | Reproducible model inputs before and after feature engineering |

The [model manifest](../models/artifact_manifest.json) includes public data stages for reproduction. Ordinary scoring downloads the required runtime files and SHAP backgrounds.

## 4. Verification

Use [raw validation](4_validation_report.md) to review quality checks and [splitting](5_splitting_report.md) for the cleaning counts, shared assignments, and target filtering.
