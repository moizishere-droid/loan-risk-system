# Publish and verify the current release

The project was updated in `C:\Users\DELL\Desktop\loan-risk-system`. These commands are for **you** to run in PowerShell. Nothing has been pushed automatically. The trained models/data are already present locally; do not retrain again before this upload.

## Application-only update (current UI release)

For Model Monitoring dependencies and automatic GitHub deployment, follow the [MLOps setup](MLOPS_SETUP.md).

The trained artifacts and manifest are unchanged. Do not run a database reset, retrain or republish models for this update. Existing database records remain untouched.

```powershell
Set-Location 'C:\Users\DELL\Desktop\loan-risk-system'
$py = '.\.venv\Scripts\python.exe'
& $py -m unittest discover -s checks -p 'test_*.py'
& $py checks/check_notebook_sources.py
& $py checks/smoke_single_space.py
git status --short
git add -A
git diff --cached --name-only
git commit -m "Implement account-free loan workspace and responsive tables"
git push origin HEAD
& $py checks/deploy_space.py
& $py checks/deploy_space.py --upload
```

The new account-free tables are created on startup. The old tables and records are not dropped or copied into the new public workspace.

After the Space is running, use `& $py checks/verify_space.py`.

## 1. Local checks (full model release workflow)

```powershell
Set-Location 'C:\Users\DELL\Desktop\loan-risk-system'
$py = '.\.venv\Scripts\python.exe'
& $py -m pip check
& $py -m unittest discover -s checks -p 'test_*.py'
& $py checks/check_notebook_sources.py
& $py -m src.evaluate
& $py checks/smoke_single_space.py
```

Expected: 39 tests including the real Evidently check after dependencies are installed; 16 notebook/source matches; evaluation assertions pass; both real-model workflows, persistence, read-only history and actual held-out probability calibration pass on a temporary database. The smoke check uses free ports and does not write to Neon.

Your existing `.env` is private and was preserved. It needs `HF_TOKEN` with write access to your model repository and Space, and your PostgreSQL `DATABASE_URL`. Review/edit it locally if necessary:

```powershell
notepad .env
```

Do not paste secrets into GitHub, the README or the chat.

## 2. Upload the selected models AND current reproducibility data

Review first, then upload:

```powershell
& $py checks/publish_models.py
& $py checks/publish_models.py --upload
if ($LASTEXITCODE -ne 0) { throw 'Model upload failed; stop here and inspect the error.' }
```

This uploads all 43 files in `models/artifact_manifest.json`: selected ONNX/original models, current fitted transforms/schema/metadata, original and cleaned public data, shared group assignment and current splits. It also uploads the model card. Existing paths are replaced. Four superseded `models/Production_pipelines/*.joblib` files are explicitly deleted from the active model repository tree.

The helper writes the uploaded commit ID into **your local manifest**. That updated manifest must be included in the GitHub and Space uploads below. Old active files are replaced/deleted; ordinary Git/Hugging Face revision history is retained. The original source CSV and cleaned derivative both remain because they have distinct provenance/reproduction roles.

Check the model repository: [Abdulmoiz123/loan-risk-models](https://huggingface.co/Abdulmoiz123/loan-risk-models/tree/main).

## 3. Push the current source to GitHub

```powershell
git status --short
git add -A
git diff --cached --name-only
git commit -m 'Rebuild loan risk pipeline with grouped holdouts and verified inference'
git push origin HEAD
```

Review the staged filenames before committing. The obsolete account module, browser login-session component and account tests are intentionally removed. .env, virtual environments, caches and large model/data files remain ignored. The pinned trained artifacts are unchanged for an app-only update.

Repository: [moizishere-droid/loan-risk-system](https://github.com/moizishere-droid/loan-risk-system).

## 4. Optional local Docker check

Start Docker Desktop yourself. This cold-start check requires the model upload above, because the image downloads the pinned current artifacts.

```powershell
docker compose up --build
```

Open [localhost:7860](http://localhost:7860), review the app, then stop with Ctrl+C and:

```powershell
docker compose down
```

This preserves the local database volume. Docker was not running during the agent's session, so this container check remains for you.

## 5. Upload the application to Hugging Face Spaces

```powershell
& $py checks/deploy_space.py
& $py checks/deploy_space.py --upload
if ($LASTEXITCODE -ne 0) { throw 'Space upload failed; inspect the error before continuing.' }
```

The helper uploads the current source, reviewable notebooks/docs, small fitted transforms and updated manifest to your existing Docker Space. It sets the database/token as Space Secrets without committing `.env`, and removes named superseded deployment files. It does not upload a second copy of large models into the Space repository.

Build/run logs: [loan-risk-app](https://huggingface.co/spaces/Abdulmoiz123/loan-risk-app).

## 6. Verify startup and the exact model release

After the Space finishes building:

```powershell
& $py checks/verify_space.py
```

Expected: `Public UI, model/database startup and selected model revision: PASS`. The check compares the logged model revision with your local manifest. A nonzero return while building means to inspect the build/run logs and retry after startup. This is a read-only check and does not pause/delete other Spaces.

Open the [live application](https://abdulmoiz123-loan-risk-app.hf.space/). Home opens directly; select Workspace and use fictional applicant details. Review both workflows, theme-aware results and CSV downloads, and session-scoped Applicant Profile and Bank Assessment History. Previous hosted records are not deleted or exposed. The API remains private.

## Optional direct Python startup

If you prefer direct Python to Docker:

```powershell
$env:LOAN_API_PORT = '18080'
& $py start_space.py
```

Open [localhost:7860](http://localhost:7860). The alternate private API port avoids the service already observed on port 8000. Stop with Ctrl+C.

## Optional future retraining

The current release has already been retrained. For a later deliberate rebuild, install `requirements-dev.txt`, stop any running copy of the app, and run:

```powershell
& $py -m pip install -r requirements-dev.txt
& $py checks/reproduce.py --train
```

That replaces local artifacts and resets the model revision in the manifest. Re-run verification and the publishing sequence afterward. Do not mix model files, transforms and manifests from different runs.
