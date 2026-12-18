# Loan Risk Assessment System

The application estimates interest rates for new applicants, scores default risk, groups borrowers by profile, and explains model outputs. Each assessment is saved in its current anonymous demo workspace.

## From data to deployed model

1. **Clean the data.** Start with 32,581 rows from the public Credit Risk Dataset. Remove duplicates and impossible ages, correct chronological inconsistencies, and check for duplicates again. The cleaned dataset has 32,408 rows.
2. **Split by applicant profile.** Put exact matching application-time profiles in the same partition using a 70/15/15 train, validation, and test split with seed 42. This limits leakage between splits. The source dataset has no borrower IDs, so different profiles may still represent the same person.
3. **Fit preprocessing on training data.** Fit imputers, capping bounds, encoders, and scalers on the training partition. Apply those fitted transformations to validation, test, and live inputs. Exclude loan status from model inputs and exclude interest rate from the rate estimator's inputs. Remove rows with missing rate targets after assigning the shared split.
4. **Compare on validation, then evaluate on test.** The current release uses one grouped validation split and a fixed default cutoff of 0.60. The full new-applicant workflow also has its own test because it feeds an estimated rate into the default model.

| Task | Selected model and validation rationale | Held-out result |
| --- | --- | --- |
| Default prediction | LightGBM led at F1 0.8377, ahead of Histogram Gradient Boosting at 0.8338 | F1 0.8375, ROC-AUC 0.9498, accuracy 93.44% on 4,865 rows |
| Interest-rate estimation | Random Forest led on R² at 0.9079. Extra Trees came close at 0.9076 and had slightly lower MAE | R² 0.9070, RMSE 0.9746 percentage points, MAE 0.7509 percentage points on 4,401 rows |
| Borrower segmentation | Two-component spherical GMM had the highest eligible validation silhouette among four covariance choices | Silhouette 0.2336 on 4,865 rows |
| New-applicant workflow | Estimated rate feeds default scoring and segmentation | Default F1 0.8428 and ROC-AUC 0.9485 on 4,401 rows held out from both supervised models |

The current challenger benchmark includes Histogram Gradient Boosting, Extra Trees, and Random Forest for classification, and Extra Trees, Histogram Gradient Boosting, and LightGBM for rate estimation. XGBoost and CatBoost were unavailable in that benchmark environment. The current release figures come from the grouped holdout protocol. [Training and challenger results](10_model_training_report.md) · [Held-out evidence](verification_results.json) · [Leakage audit](LEAKAGE_AUDIT.md)

## What happens when a visitor runs an assessment

| Workspace section | Visitor workflow |
| --- | --- |
| New Applicant | Enter applicant and loan details, including the preassigned loan grade. The API predicts the rate with Random Forest, then uses that rate for LightGBM default scoring and GMM segmentation. The app shows classification and rate explanations. |
| Existing Loan | Enter the assigned loan rate along with the other inputs. The API uses that rate for default scoring and segmentation and returns classification explanations. |
| Applicant Profile | Search an exact CNIC to see session-specific visit totals and the latest saved visit, including its inputs, result and model explanations. |
| Bank Assessment History | Search an exact CNIC to see current-workspace assessment summaries with time, model decision, probability and rate. |
| Model Monitoring | Manually compare a scoped batch with the pinned training reference; use labeled demo sources if there are too few profiles. The separate calibration tab assesses recorded-rate classifier probabilities on the labelled test set. |

FastAPI validates the input, normalizes prediction CNICs, recomputes the loan-to-income ratio, applies task-specific features and saves the scoped applicant, prediction, inputs and explanations in one transaction. The displayed approval or rejection is a demo recommendation based on the cutoff. A false negative means a loan that actually defaulted scored below the cutoff. Lowering the cutoff can catch more defaults while flagging more loans that would repay. SHAP describes contributions to the model output. The two GMM segments have modest separation and describe relative borrower profiles. [API report](16_api_report.md) · [Frontend report](17_frontend_report.md) · [Explainability report](12_model_explainability_report.md)

## Account-free API and workspace isolation

| Endpoint | Behavior |
| --- | --- |
| GET `/`, GET `/health` | Public service metadata and readiness flags |
| POST `/predict/new`, POST `/predict/existing` | Run and save an assessment |
| GET `/stats` | Return statistics for the current workspace |
| GET `/applicant/{cnic}` | Return session-scoped visit totals and latest saved visit. Use dashed CNIC in the path. |
| POST `/assessment-history` | Return session-scoped summaries for a CNIC |
| DELETE `/applicant/{cnic}` | Return HTTP 403; history is read-only |

The frontend creates a high-entropy random partition key automatically. The private API hashes the key and scopes all records and lookups; there is no identity, account, password or login session table. A full browser refresh starts Home and a new workspace. Use fictional data only. Legacy records are untouched and excluded. [API contract](16_api_report.md) · [Database report](15_database_report.md)

Both lookup screens display loading messages while fetching data. Saved inputs, SHAP factors and history use theme-aware responsive tables and Download CSV without table search fields. No account-based lookup audit is created.

## Monitoring and CI/CD

Evidently computes on-demand aggregate input drift; GitHub Actions gates the optional automatic Space upload on tests and Docker build. The calibration tab uses the fixed labelled test split, not current applicant records; no live outcome labels are available for actual performance monitoring. See [MLOps setup](MLOPS_SETUP.md) and [probability calibration](20_probability_calibration_report.md).

## ONNX and SHAP runtime

FastAPI uses three ONNX Runtime CPU sessions for predictions. It also loads the original LightGBM and Random Forest estimators for the current SHAP explainers and two fitted preprocessing and feature-engineering artifacts. GMM segmentation uses its ONNX graph. The current runtime therefore uses ONNX for inference and native tree estimators for explanations. Export checks verified numerical agreement and corrected a LightGBM float32 split-threshold rounding issue. [ONNX report](14_onnx_conversion_report.md) · [Runtime loader](../api/model_loader.py)

## Run, verify and publish

Use Python 3.11 and a reachable PostgreSQL `DATABASE_URL` in the local environment. Streamlit serves the browser on port 7860 and calls FastAPI on private loopback in the Docker deployment. PostgreSQL runs separately on Hugging Face Spaces. The application downloads runtime artifacts from the model repository using a pinned commit and verifies SHA-256 checksums.

```powershell
.\.venv\Scripts\python.exe start_space.py
.\.venv\Scripts\python.exe -m unittest discover -s checks -p "test_*.py"
.\.venv\Scripts\python.exe checks/smoke_single_space.py
```

The smoke check uses temporary local ports and disposable SQLite. For an application-only release, commit the code and docs, push to GitHub, then upload the Space. The Space upload helper reads local configuration for Space secrets. Run live verification after the build finishes.

```powershell
git status --short
git add -A
git diff --cached --name-only
git commit -m "Implement account-free loan workspace and responsive tables"
git push origin HEAD
.\.venv\Scripts\python.exe checks/deploy_space.py --upload
.\.venv\Scripts\python.exe checks/verify_space.py
```

Use the model publishing workflow when retraining creates a new artifact release. [Full deployment commands](PUBLISH_COMMANDS.md) · [Testing report](18_testing_report.md) · [Phase-by-phase workflow](0_Workflow.md)
