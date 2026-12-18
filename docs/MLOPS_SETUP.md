# Model monitoring and CI/CD

## Model Monitoring

Open Workspace → Model Monitoring. Select Current workspace, Held-out test data (demo), or Simulated shift (demo), then Run drift analysis. Demonstrations use the pinned public held-out classification split. The simulated mode deliberately shifts several features and is never presented as live drift.

The reference is a deterministic sample of up to 1,000 complete rows from the pinned raw classification **training** split. Actual workspace analysis uses only the latest saved input per distinct applicant in that workspace, up to 1,000 profiles; at least 30 complete profiles are required. Ten common application-time inputs are monitored. CNIC, target, prediction, timestamps, workspace key and interest rate are not features. Interest rate is excluded because new loans have no assigned rate and the existing-loan workflow does. No schema migration, deletion, background processing or external monitoring service is required.

Evidently 0.4.40 supplies normalized Wasserstein (numeric) and Jensen–Shannon (categorical) statistical distances, with a consistent 0.10 cutoff. At least half of features drifting triggers the dataset-level indicator. These thresholds and the minimum sample are demonstration heuristics, not proven bank policy. Input drift does not establish bad predictions; model-performance evaluation requires actual repayment outcomes and suitable calibration. The distribution charts are aggregated; CSV/JSON contains feature-level statistics, never applicant rows. Manual run history is per browser session and bounded to 20 entries. Demo reports are cached; calculations are serialized to reduce resource spikes.

No monitoring is invoked on prediction requests. Startup downloads two small verified raw splits (roughly 1.7 MB) and the pinned classification test labels (roughly 15 KB). Evidently is lazy-imported during analysis; it adds dependency installation size and may retain memory after the first analysis.

### Probability calibration

Choose Probability calibration under Model Monitoring, select 5, 10 or 20 equal-width probability bands and run the assessment. The application batch-scores the fixed labelled test split with the already-loaded ONNX classifier and returns aggregate Brier score, expected calibration error, reliability diagram and a downloadable table. Holdout probabilities and reports are cached and manual analyses are serialized. No database query, calibrator fitting, threshold change or model republishing is required. The scope is the recorded-rate classifier, not the new-applicant regression-classification chain. See the [calibration assessment](20_probability_calibration_report.md) for actual results and reproduction.

## Local checks (PowerShell)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_models.py
$env:REQUIRE_EVIDENTLY = '1'
.\.venv\Scripts\python.exe -m unittest discover -s checks -p 'test_*.py'
.\.venv\Scripts\python.exe checks/check_notebook_sources.py
.\.venv\Scripts\python.exe checks/smoke_single_space.py
```

The smoke test uses disposable SQLite and does not write to the configured hosted database. The committed CI workflow requires the real Evidently package and a shifted-data detection test; without it local checks explicitly skip only the real library test.

## Enable automatic deployment (one-time)

1. Push the local changes to the GitHub repository. The workflow under Actions runs CI on main pushes and pull requests.
2. Check the verification job is green. The test runner downloads the existing public, hash-pinned artifacts. It does not train or upload models.
3. In GitHub Settings → Secrets and variables → Actions, create a repository secret named `HF_TOKEN` with a Hugging Face token authorized to write to your Space. Never commit tokens or paste them into chat.
4. In Actions Variables create `ENABLE_HF_DEPLOY` with value `true`. Optionally configure the `huggingface-production` GitHub environment with deployment approvals. Only verified main-branch pushes or manual runs deploy; pull requests never deploy.
5. Run the workflow manually from Actions or push a verified new commit. The deployment helper uses `--keep-space-secrets` and uploads the current source without changing the Space's existing database or inference credentials. Hugging Face builds the Docker Space from the upload.
6. Inspect Space build logs and open the app after it reaches Running. An upload is not proof of successful startup.

To temporarily stop automatic uploads set ENABLE_HF_DEPLOY to false. To manually deploy use the existing deploy helper. No model republishing or database reset is required.

## References

- [Evidently legacy data-drift parameters](https://docs-old.evidentlyai.com/user-guide/customization/options-for-statistical-tests)
- [GitHub Actions deployments](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/control-deployments)
