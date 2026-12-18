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

I built this project to bring loan default prediction, interest-rate estimation and borrower segmentation into one application. It includes SHAP explanations and saved applicant assessments in an account-free demo workspace.

The stack is Python, LightGBM, scikit-learn, FastAPI, Streamlit, PostgreSQL and ONNX Runtime.

**Author:** Abdul Moiz

[Application](https://abdulmoiz123-loan-risk-app.hf.space/) · [Model repository](https://huggingface.co/Abdulmoiz123/loan-risk-models) · [GitHub](https://github.com/moizishere-droid/loan-risk-system)

See the [updated project guide](docs/PROJECT_GUIDE.md) for the complete workflow, API, workspace isolation, and deployment commands.

## Results

| Task | Held-out rows | Current result |
|---|---:|---|
| Default classification | 4,865 | F1 **0.8375**, ROC-AUC **0.9498**, accuracy **93.44%** |
| Interest-rate regression | 4,401 | R² **0.9070**, RMSE **0.9746 percentage points**, MAE **0.7509 percentage points** |
| Borrower segmentation | 4,865 | Silhouette **0.2336** |
| New-applicant chain, using a predicted rate | 4,401 | F1 **0.8428**, ROC-AUC **0.9485** |

I used a shared **70% training, 15% validation and 15% test split by applicant-profile group**, with random seed 42. I fitted the models on training data, compared candidates on validation data and evaluated the selected models on the held-out test partition. I fixed the classification threshold at 0.60 before training.

The full measurements are in [evaluation results](docs/verification_results.json). The [leakage audit](docs/LEAKAGE_AUDIT.md) describes the split and preprocessing checks, and [training experiments](docs/training_experiments.json) records the candidate comparisons. Results from earlier splits are not directly comparable with this table.

![Current held-out evaluation](docs/figures/evaluation.png)

## How I handled data leakage

- I removed duplicates and five impossible-age records, corrected chronological inconsistencies, and checked for duplicates again after cleaning. This reduced 32,581 source rows to **32,408 cleaned records**.
- I grouped matching application-time profiles before splitting. Neither `loan_status` nor the interest-rate target defines a group. There is **zero matching-profile group overlap** between partitions.
- Both supervised tasks use the same group assignment. I removed missing interest-rate targets after assigning partitions rather than filling in target values.
- I fitted imputers, capping bounds, encoders and both scaling stages on training rows only. The evaluation code independently refits these statistics and checks that they match.
- `loan_status` is excluded from both final feature sets, and `loan_int_rate` is excluded from regression features. An internal constant compatibility field is discarded before it reaches the model.
- I selected candidates using validation data only. The new-applicant workflow is evaluated on **4,401 records held out from both models**. I do not report a cross-validation score for this run.

I had already explored this public dataset before this training run, so I treat these results as an internal evaluation rather than independent external validation. The dataset has no borrower IDs: exact application-time profile grouping prevents matching profiles crossing partitions but cannot prove that different profiles belong to different real people. Loan grade must already be assigned when the system is used. Scores do not establish fairness, causality, calibration for a bank, or future economic performance.

## Application

Open the public landing page, select Workspace, and use fictional applicant details. Applicant Profile and Bank Assessment History show only assessments from the current browser session. Existing private records remain untouched and are not exposed by the new UI.

New applicants receive an estimated rate, then classification and segmentation using that rate. Existing loans use their assigned rate. `APPROVED` and `REJECTED` are illustrative threshold-based recommendations. Cluster membership is not an approval probability or a profitability measurement. SHAP describes contributions to the model's output; it does not prove causes.

```mermaid
flowchart TD
    U[Browser] --> UI[Streamlit · public port 7860]
    UI --> API[FastAPI · private localhost port 8000]
    API --> P[Training-fitted preprocessing and features]
    P --> M[Selected ONNX models]
    API --> S[Original estimators · SHAP]
    API --> DB[(PostgreSQL · isolated demo assessments)]
```

The Space runs Streamlit and FastAPI in one non-root Docker container. PostgreSQL remains external. No account, password or login session is required. Each Streamlit session generates a random workspace partition key, and the database stores its digest with the applicant. The current app creates new workspace tables without dropping previous tables. The model-metadata table exists, but automatic model registration and retraining are not implemented.

## Model monitoring and CI/CD

The Model Monitoring workspace section uses Evidently to compare a bounded, deterministic sample of the verified training split against the latest completed assessment for each distinct applicant in the current anonymous workspace. At least 30 complete profiles are required. Held-out and clearly labeled simulated-shift demos are available immediately. Drift uses normalized Wasserstein and Jensen-Shannon distances at a 0.10 threshold; the dashboard reports aggregate distributions, feature signals, CSV/JSON exports, and current-session report history. No live outcome labels are available, so these are input drift checks, not live performance monitoring.

The Probability Calibration tab evaluates the original deployed classifier on the complete labelled held-out split (4,865 records), using its recorded-rate inputs and fitted transformations. Brier score is **0.0553** and five-bin expected calibration error is **2.50 percentage points**. The reliability diagram exposes substantial overestimation in middle bands despite the modest aggregate error. See the [calibration assessment](docs/20_probability_calibration_report.md). The original model, threshold, and new-applicant chain are unchanged; this is not live or independent external validation.

GitHub Actions verifies dependencies, tests, notebook exports, pinned models, the real Evidently detector, the running app with a disposable SQLite database, and a Docker build. Deployment to the existing Hugging Face Space is opt-in after those checks pass; it preserves existing Space secrets. See [MLOps setup](docs/MLOPS_SETUP.md) before enabling deployment.

## My workflow

I started with experiments in the numbered notebooks. After checking the results cell by cell, I moved the verified code into source files and documented the process and decisions in `docs/`.

Exported notebook cells have `export_to` metadata. The script `checks/check_notebook_sources.py` checks **16 notebook/source matches**, which helps me keep the experiments and reusable code consistent. The [workflow report](docs/0_Workflow.md) maps the phases.

## Run locally

Use Python **3.11**. Create a virtual environment, install `requirements.txt` and configure PostgreSQL through `.env`. For notebooks, training and the full development checks, install `requirements-dev.txt` instead.

Copy `.env.example` to `.env` only if an `.env` file does not already exist. Set `DATABASE_URL` to a reachable PostgreSQL database. The startup script downloads the runtime models recorded in the manifest.

From PowerShell in the project root, the verification commands are:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s checks -p "test_*.py"
.\.venv\Scripts\python.exe checks/check_notebook_sources.py
.\.venv\Scripts\python.exe -m src.evaluate
.\.venv\Scripts\python.exe checks/smoke_single_space.py
```

The integration check uses temporary free ports and a temporary SQLite database, so it does not change the configured PostgreSQL database. Test results are recorded in [application_checks.json](docs/application_checks.json). Model evaluation also requires the training and test data from the model repository.

To start the real app with the configured PostgreSQL connection:

```powershell
.\.venv\Scripts\python.exe start_space.py
```

Open [localhost:7860](http://localhost:7860). If another service owns port 8000, set `$env:LOAN_API_PORT='18080'` before starting. Stop with Ctrl+C.

For Docker, start Docker Desktop and run `docker compose up --build`. Open port 7860. Stop with `docker compose down`, which preserves the database volume. The image downloads the model release pinned in the manifest.

## Deployment

I host the application in one Hugging Face Docker Space. Streamlit is exposed on port 7860, and FastAPI runs privately inside the same container. PostgreSQL is hosted separately, while the model files and reproducibility data are stored in the model repository.

The deployment uses `models/artifact_manifest.json` to pin model downloads to a specific Hub commit and verify SHA-256 hashes. The small fitted notebook transformers ship with the application code. The two small, pinned raw classification splits used for monitoring are downloaded at startup; other training-only data remains optional.

The repository includes separate helpers for model uploads, Space deployment and live startup verification. Their commands and required environment settings are documented in the [deployment guide](docs/PUBLISH_COMMANDS.md). Credentials belong in local environment settings or Space Secrets, never in the source repository.

## Reproduction

For a new environment, create a Python 3.11 virtual environment and install `requirements-dev.txt`. The original public CSV, cleaned CSV, split assignments, raw splits, processed splits, engineered splits and fitted artifacts are included in the selected model-upload manifest. These files are available in the model repository. Use the matching model release and data when reproducing the evaluation.

To retrain the project, stop any running copy of the application and run `python checks/reproduce.py --train`. It performs shared splitting, training-only fitting, baseline comparison, validation selection, ONNX export, evaluation, metadata, explanations and manifest regeneration. This replaces the local fitted artifacts and regenerates the manifest. Publishing a retrained model also requires updating the application to use its new model commit.

## API

Public readiness endpoints: `GET /` and `/health`. The private API accepts an automatically generated `X-Workspace-Key` for `POST /predict/new`, `/predict/existing`; `GET /stats`, `/applicant/{cnic}`; `POST /assessment-history`, `POST /monitoring/drift?source=workspace`, and `POST /monitoring/calibration?bins=5`. This key does not represent an account. No login or registration routes exist.

## Data, code and references

The original [Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) contains 32,581 rows and 12 columns. Dataset provenance and checksums are recorded in [3_data.md](docs/3_data.md). Code is licensed under MIT; dataset licensing remains with its source.

During ONNX verification, I found a LightGBM threshold-rounding difference in converter 1.16.0. The export code applies the correction described in the [onnxmltools changelog](https://github.com/onnx/onnxmltools/blob/main/CHANGELOGS.md). I checked numerical agreement across the full validation and test partitions. The implementation is in `src/export_onnx.py`.
