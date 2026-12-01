# Phase 19 · Docker and deployment

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

## 1. Objective

Package both application services in one portable Python 3.11 image. Expose Streamlit to the browser, keep inference on private loopback, and persist assessments in PostgreSQL.

## 2. Runtime architecture

| Component | Configuration |
| --- | --- |
| Image | `python:3.11-slim-bookworm`, `libgomp1`, pinned Python dependencies, non-root `appuser` |
| Launcher | `start_space.py` starts both children, sets internal API URL, and stops the sibling when either exits |
| Frontend | Streamlit listens on 0.0.0.0, default port 7860 |
| API | Uvicorn listens on 127.0.0.1, default port 8000 |
| Local database | Compose runs PostgreSQL 15, waits for `pg_isready`, and stores data in a named volume |
| Hosted database | The Docker Space uses external PostgreSQL configured through Secrets |

## 3. Model delivery and startup sequence

The image bundles small fitted transform files, feature lists, selected configuration and the model manifest. The API worker verifies SHA-256 checksums for expected runtime artifacts and retrieves missing assets at the pinned model revision. Training-only data stays outside startup downloads. Runtime SHAP still needs engineered training backgrounds. After downloads, FastAPI initializes the database schema and loads inference sessions. Readiness checks inspect the status and model/database flags.

The current manifest pins revision `e88361359d328d6de6617b5890bcf044200b8163` and lists 43 artifacts across bundled, runtime and reproduction roles. Environment settings and secrets stay out of the image.

## 4. Local usage and release order

With Docker Desktop running, use `docker compose up --build` and open `http://localhost:7860` unless `APP_PORT` overrides it. `docker compose down` stops the services and retains the named database volume.

For a new model release, publish model and data assets first, commit the updated manifest with source, publish the Space, and verify the running revision. A phase-report edit alone does not require publishing models or redeploying the Space.

## 5. Verification and source

Native integration passed locally. The earlier review could not start Docker because its daemon was unavailable. Runtime Docker and hosted results require their own verification.

[Dockerfile](../Dockerfile), [Compose configuration](../docker-compose.yml), [launcher](../start_space.py), [artifact download](../download_models.py), [manifest](../models/artifact_manifest.json), and [publishing commands](PUBLISH_COMMANDS.md).
