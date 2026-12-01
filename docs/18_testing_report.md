# Phase 18 · Verification and testing

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

## 1. Objective

Verify notebook-to-source agreement, data and model integrity, and actual application behavior before packaging the release. Use local services and disposable records for end-to-end checks.

## 2. Test layers and evidence

| Layer | What is checked | Recorded outcome |
| --- | --- | --- |
| Unit and UI tests | Account ownership, rollback, deletion, request validation, manifest behavior, Streamlit screens and supervisor exit behavior | 24 passing tests |
| Notebook/source check | Notebook exports match the corresponding reusable Python definitions | 16 matches |
| Release evaluation | Group isolation, target exclusion/alignment, training-statistics refits, feature reconstruction, full supervised ONNX parity and metrics | Assertions pass and metrics recorded |
| Integration | API readiness, Streamlit health, registration, four private sections, both ONNX/SHAP workflows, persistence, lookup and deletion | All smoke checks pass |
| PostgreSQL connectivity | Prior read-only Neon `SELECT 1` | Connectivity verified separately |

## 3. Reproduce the local checks

From the repository root with the development environment and pinned artifacts available:

```powershell
python -m unittest discover -s checks -p "test_*.py"
python checks/check_notebook_sources.py
python -m src.evaluate --report "$env:TEMP/loan-risk-evaluation.json"
python checks/smoke_single_space.py
```

The report override writes evaluation results to a temporary location. The integration harness picks temporary ports, overrides `DATABASE_URL` with disposable SQLite, and shuts down its own children through a stop file. The earlier Windows cleanup issue was addressed with that supervisor shutdown path.

## 4. Scope and saved outputs

[Application results](application_checks.json), [model evaluation results](verification_results.json), [integration harness](../checks/smoke_single_space.py), and [notebook verification script](../checks/check_notebook_sources.py). The prior isolated rebuild reproduced the saved evaluation metrics. These checks do not establish browser coverage across all viewports, container execution, throughput, or live hosted behavior.
