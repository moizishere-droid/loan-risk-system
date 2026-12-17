# Phase 1 · Project overview

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

## 1. Objective

Build a portfolio application that takes a borrower profile, estimates risk and pricing when applicable, and stores a result that visitors can revisit within the current demo workspace.

## 2. Main components

| Component | Implementation | Output |
| --- | --- | --- |
| Default classification | LightGBM | Default score and demo decision at a 0.60 cutoff |
| Rate estimation | Random Forest | Estimated interest rate in percentage units |
| Borrower segmentation | Two-component spherical GMM | Cluster and membership confidence |
| Explanation | SHAP on original fitted tree estimators | Factors that raise or lower the model output |
| Application | Streamlit, FastAPI, SQLAlchemy and PostgreSQL | Account-free assessments, workspace statistics, isolated read-only lookup and CSV exports |
| Inference and packaging | ONNX Runtime and Docker | Portable scoring with pinned release assets |

## 3. Request walkthrough

The applicant supplies a lender-assigned grade and profile. The **New Applicant** route estimates a rate and passes it to classification and segmentation. **Existing Loan** uses the submitted rate. Both return a segment even when the demo decision is REJECTED. FastAPI applies saved preprocessing and feature transforms, scores the models, computes explanations, and saves the assessment in a transaction.

## 4. What the release demonstrates

The rebuild uses one grouped split for both supervised tasks. The held-out default model achieved F1 0.8375 and ROC-AUC 0.9498. The rate model achieved R² 0.9070 and RMSE 0.9746 percentage points. The GMM test silhouette was 0.2336. These results reflect internal evaluation on an explored public dataset. Real lending use would require independently verified data, validation, and decision controls.

## 5. Project references

See [problem framing](2_Problem_Framing.md), [held-out evaluation](11_model_evaluation_report.md), and the [API walkthrough](16_api_report.md).
