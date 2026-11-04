# Current verification

Run `python -m unittest discover -s checks -p "test_*.py"`: 24 account, validation, artifact integrity, UI and launcher checks. Run `python checks/check_notebook_sources.py`: 16 exported source matches. Run `python -m src.evaluate`: group/target/training-statistics/input/ONNX assertions and current metrics. Run `python checks/smoke_single_space.py`: actual ONNX and SHAP, both servers, registration, both prediction flows, persistence, lookup and deletion against a temporary SQLite database.

The integration harness chooses free ports and requests supervisor shutdown through a private stop file, preserving existing services. An earlier Windows process-tree cleanup attempt failed; the harness was corrected to shut down its own services gracefully. Only successful current check output is recorded in `application_checks.json`.

PostgreSQL reachability was checked with SELECT 1. Docker execution and the newly published live deployment still require the user's environment/publishing steps. No unperformed browser sweep, deployment check or external benchmark is claimed.
