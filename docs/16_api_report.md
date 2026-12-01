# Phase 16 · FastAPI service

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

## 1. Objective and startup

FastAPI serves the two inference workflows, account sessions and saved assessments. Uvicorn listens on private loopback in the combined deployment. Application lifespan creates tables and initializes ONNX sessions, the fitted transforms and SHAP explainers. The launcher verifies pinned files before startup.

## 2. Route contract

| Method and route | Access | Purpose |
| --- | --- | --- |
| GET `/`, GET `/health` | Public | Service metadata and readiness flags |
| POST `/auth/register`, POST `/auth/login` | Public | Start an account session |
| GET `/auth/me`, POST `/auth/logout` | Bearer | Read account or revoke the presented token |
| POST `/predict/new` | Bearer | Estimate rate, then score default and segment |
| POST `/predict/existing` | Bearer | Use assigned rate, then score default and segment |
| GET `/stats`, GET `/applicant/{cnic}` | Bearer | Account totals and latest owned assessment |
| DELETE `/applicant/{cnic}` | Bearer | Delete owned records for that identifier |

## 3. Request-to-response execution

1. Validate finite values, field ranges, supported categories and employment/history relative to age. Normalize prediction CNICs and recompute loan/income. Use the canonical dashed form on direct lookup and deletion routes.
2. For a new applicant, apply rate preprocessing and feature engineering, then run Random Forest ONNX and round the result to four decimals. For an existing loan, carry forward the supplied rate.
3. Transform the classification inputs into the 23-column ordered vector, score LightGBM and GMM, and map the default score to APPROVED or REJECTED at 0.60. Run classification SHAP in both flows and rate SHAP in the new flow.
4. Save through the database transaction and return a typed response. The same fitted transforms and schema checks apply across both flows.

## 4. Sessions and verification

Passwords use salted PBKDF2-SHA256 with 600,000 iterations. Random bearer tokens expire after 24 hours, are stored as hashes, and can be revoked on logout. Input validation failures typically return 422 and missing or expired sessions return 401. Read the health body to see model/database flags. The built-in CORS policy is broad and the hosted API is private loopback. Email recovery and abuse controls are outside the demonstrated application.

[Notebook 14](../notebook/14_api_setup.ipynb) checks model inference without saving records. The [smoke test](18_testing_report.md) checks the running services and persistence. See [routes](../api/routes.py), [schemas](../api/schemas.py), [inference](../api/pipeline.py), and [account handling](../api/auth.py).
