# Phase 18 · Verification and testing

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

## 1. Objective

Verify notebook-to-source agreement, data and model integrity, and actual application behavior before packaging the release. Use local services and disposable records for end-to-end checks.

## 2. Test layers and evidence

| Layer | What is checked | Recorded outcome |
| --- | --- | --- |
| Unit and UI tests | Account-free navigation, session isolation, no account tables/routes, rollback, read-only lookups, validation, theme tables/CSV, calibration metrics, workspace-scoped API and supervisor behavior | 38 passing tests, one real Evidently integration test skipped locally (mandatory in CI) |
| Notebook/source check | Notebook exports match the corresponding reusable Python definitions | 16 matches |
| Release evaluation | Group isolation, target exclusion/alignment, training-statistics refits, feature reconstruction, full supervised ONNX parity and metrics | Assertions pass and metrics recorded |
| Integration | API readiness, Streamlit health, direct workspace, both ONNX/SHAP workflows, persistence, lookup isolation, blocked deletion, and real held-out ONNX calibration through the API and UI | All smoke checks pass |
| PostgreSQL connectivity | Current environment denied access to hosted PostgreSQL | No remote changes or deletion occurred |

## 3. Reproduce the local checks

From the repository root with the development environment and pinned artifacts available:

```powershell
python -m unittest discover -s checks -p "test_*.py"
python checks/check_notebook_sources.py
python -m src.evaluate --report "$env:TEMP/loan-risk-evaluation.json"
python checks/smoke_single_space.py
python -m checks.evaluate_calibration
```

The report override writes evaluation results to a temporary location. The integration harness picks temporary ports, overrides `DATABASE_URL` with disposable SQLite, and shuts down its own children through a stop file. The earlier Windows cleanup issue was addressed with that supervisor shutdown path.

## 4. Scope and saved outputs

[Application results](application_checks.json), [model evaluation results](verification_results.json), [integration harness](../checks/smoke_single_space.py), and [notebook verification script](../checks/check_notebook_sources.py). The prior isolated rebuild reproduced the saved evaluation metrics. The browser fixture checked six screens at widths 320, 390, 768, 1024 and 1440 pixels and dark history at laptop/mobile sizes. The new calibration tab was exercised through the real Streamlit AppTest and API integration harness. No live hosted or Docker deployment was performed.
