---
title: Loan Risk Assessment System
emoji: 🏦
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Loan Risk Assessment System

**Assess · Understand · Manage**

A portfolio application combining default-risk classification, interest-rate estimation, borrower segmentation, signed SHAP explanations and account-scoped applicant records. Built by **Abdul Moiz** with Python, LightGBM, scikit-learn, FastAPI, Streamlit, PostgreSQL and ONNX Runtime.

[Application](https://abdulmoiz123-loan-risk-app.hf.space/) · [Model repository](https://huggingface.co/Abdulmoiz123/loan-risk-models) · [GitHub](https://github.com/moizishere-droid/loan-risk-system)

The links point to the deployment destinations. The local rebuilt release must be published using the commands below before those links represent these results.

## Verified current results

| Task | Held-out rows | Current result |
|---|---:|---|
| Default classification | 4,865 | F1 **0.8375**, ROC-AUC **0.9498**, accuracy **93.44%** |
| Interest-rate regression | 4,401 | R² **0.9070**, RMSE **0.9746 percentage points**, MAE **0.7509 percentage points** |
| Borrower segmentation | 4,865 | Silhouette **0.2336** |
| New-applicant chain, using a predicted rate | 4,401 | F1 **0.8428**, ROC-AUC **0.9485** |

The shared split uses approximately **70% training, 15% validation and 15% testing by applicant-profile group**, with seed 42. All three final models were retrained. Every candidate was fitted on training data, selected on validation data, and then evaluated on the held-out test partition. The classification threshold was fixed at 0.60 before this rebuild's training.

**Use these current values in the portfolio and résumé.** Earlier scores used different partitions and are not a like-for-like improvement comparison. See [exact results](docs/verification_results.json), [leakage audit](docs/LEAKAGE_AUDIT.md), [experiment comparison](docs/training_experiments.json), and [current status](docs/PROJECT_STATUS.md).

![Current held-out evaluation](docs/figures/evaluation.png)

## Leakage controls

- Remove exact duplicates, exclude five impossible-age records, repair chronological inconsistencies, and deduplicate again after deterministic cleaning: 32,581 source rows become **32,408 cleaned records**.
- Group matching application-time profiles before splitting. Neither outcome (`loan_status`) nor interest-rate target defines a group. **Zero group overlap** across partitions.
- Use one group assignment for both tasks. Drop missing interest-rate targets only after assignment. No regression target is imputed.
- Fit imputers, capping bounds, encoders and both scaling stages on training rows only. Independently refit training statistics and compare them during evaluation.
- Exclude `loan_status` from both final feature sets and `loan_int_rate` from regression features. A constant internal compatibility placeholder is discarded before inference.
- Select candidates using validation only. No cross-validation score is claimed for this rebuild. Evaluate the new-applicant chain on **4,401 records held out from both models**.

These are results from a controlled rebuild of a previously explored public dataset, not an independent external validation. The dataset has no borrower IDs: exact application-time profile grouping prevents matching profiles crossing partitions but cannot prove that different profiles belong to different real people. Loan grade must already be assigned when the system is used. Scores do not establish fairness, causality, calibration for a bank, or future economic performance.

## Application

The public landing page leads to email/password registration and login. The private workspace contains New Applicant, Existing Loan, Applicant Profile and Delete Applicant. The UI has light/dark appearance, automatic loan-to-income calculation, finite-value/category checks and a typed deletion confirmation. Use fictional applicant identifiers in this demonstration.

New applicants receive an estimated rate, then classification and segmentation using that rate. Existing loans use their assigned rate. `APPROVED` and `REJECTED` are illustrative threshold-based recommendations. Cluster membership is not an approval probability or a profitability measurement. SHAP describes contributions to the model's output; it does not prove causes.

```mermaid
flowchart TD
    U[Browser] --> UI[Streamlit · public port 7860]
    UI --> API[FastAPI · private localhost port 8000]
    API --> P[Training-fitted preprocessing and features]
    P --> M[Selected ONNX models]
    API --> S[Original estimators · SHAP]
    API --> DB[(PostgreSQL · account-scoped records)]
```

The Space runs Streamlit and FastAPI in one non-root Docker container. PostgreSQL remains external. Passwords are salted PBKDF2 hashes; stored session tokens are hashed, expire after 24 hours and are revoked on logout. There is no email verification or password recovery. The model-metadata table exists, but automatic model registration and monitoring are not implemented.

## Notebook → source → documentation

The numbered notebooks contain current executed experiments and assertions. Verified source cells carry `export_to` metadata; `checks/check_notebook_sources.py` checks **16 exact notebook/source matches**. [The workflow report](docs/0_Workflow.md) maps the phases. Runtime artifacts have one current filename each; no alternate deployable copy is maintained.

## Local verification

Use Python **3.11**. The existing local environment and model/data files are already prepared. From PowerShell in the project root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s checks -p "test_*.py"
.\.venv\Scripts\python.exe checks/check_notebook_sources.py
.\.venv\Scripts\python.exe -m src.evaluate
.\.venv\Scripts\python.exe checks/smoke_single_space.py
```

The integration check uses temporary free ports and a temporary SQLite database; it does not write to Neon. PostgreSQL connectivity was separately checked using `SELECT 1`. Test results are recorded in [application_checks.json](docs/application_checks.json).

To start the real app with the configured PostgreSQL connection:

```powershell
.\.venv\Scripts\python.exe start_space.py
```

Open [localhost:7860](http://localhost:7860). If another service owns port 8000, set `$env:LOAN_API_PORT='18080'` before starting. Stop with Ctrl+C.

For a Docker cold start, publish the current model release first. Start Docker Desktop, then run `docker compose up --build`. Open port 7860. Stop with `docker compose down`, which preserves the database volume. Container execution could not be checked in this session because the Docker daemon was unavailable.

## Publish this release yourself

Do not commit `.env`, credentials, virtual environments, downloaded caches or large dataset/model files to GitHub. The current ignore rules separate those from the source repository. Configure `HF_TOKEN` and the PostgreSQL `DATABASE_URL` in your existing local `.env`; the helpers read those without printing their values.

1. Run `python checks/publish_models.py` to review the selected assets.
2. Run `python checks/publish_models.py --upload` to replace model/data files at their current Hugging Face paths, remove four superseded production pipelines, and write the returned commit ID into the local artifact manifest.
3. Commit and push the source, notebooks, docs, small fitted notebook transformers and updated manifest to GitHub.
4. Run `python checks/deploy_space.py --upload` to upload the application and set Space Secrets.
5. Run `python checks/verify_space.py`, then review the live app yourself.

See [PUBLISH_COMMANDS.md](docs/PUBLISH_COMMANDS.md) for exact PowerShell commands. Nothing was published automatically. Replacing files removes the old active files; normal Git/Hugging Face revision history is retained.

The manifest records SHA-256 hashes and pins runtime downloads to the exact uploaded model commit. Startup rejects mismatched cached artifacts. Small fitted notebook transformers ship with the code. Public training artifacts are uploaded for reproducibility but are not downloaded at app startup.

## Reproduction

For a new environment, create a Python 3.11 virtual environment and install `requirements-dev.txt`. The original public CSV, cleaned CSV, split assignments, raw splits, processed splits, engineered splits and fitted artifacts are included in the selected model-upload manifest. After publishing, these can be retrieved from the model repository. Reuse the recorded release for evaluation.

To deliberately retrain and replace local artifacts, run `python checks/reproduce.py --train`. It performs shared splitting, training-only fitting, baseline comparison, validation selection, ONNX export, evaluation, metadata, explanations and manifest regeneration. Republish the model release and app afterward. Retraining is not needed before publishing this already verified local release.

## API

`POST /auth/register`, `/auth/login`, `/auth/logout`; `GET /auth/me`. Prediction, profile, deletion and statistics endpoints require a bearer token. Public endpoints: `GET /` and `/health`. Authenticated endpoints: `POST /predict/new`, `/predict/existing`; `GET /stats`, `/applicant/{cnic}`; `DELETE /applicant/{cnic}`.

## Data, code and references

The original [Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) contains 32,581 rows and 12 columns. Dataset provenance and checksums are recorded in [3_data.md](docs/3_data.md). Code is licensed under MIT; dataset licensing remains with its source.

The export applies the threshold-floor correction documented in the [onnxmltools changelog](https://github.com/onnx/onnxmltools/blob/main/CHANGELOGS.md) to stable converter 1.16.0. Full validation/test parity is checked, not just a sample. The correction is stored in `src/export_onnx.py`; no installed library is patched.
