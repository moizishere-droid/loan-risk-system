# Current deployment

A shared root Dockerfile runs Streamlit publicly on 7860 and FastAPI privately on 8000 as a non-root user. It bundles the small fitted notebook transformers, feature schema, selected metadata and SHA-256 manifest. Runtime downloads are pinned to the exact model commit returned by the user's upload and reject mismatched cached files. Public training data is not downloaded at startup.

Local Compose adds PostgreSQL 15 and a persistent volume. Hugging Face uses external PostgreSQL credentials supplied as Secrets. `.env`, virtual environments, large local models/data and caches are excluded from the image/source push. Documentation and notebook code remain reviewable in the repositories.

Start Docker Desktop before `docker compose up --build`; stop with `docker compose down`. The Docker daemon was unavailable in this session, so native Python execution was verified but container execution is not claimed. See `PUBLISH_COMMANDS.md` for the model → GitHub → Space publishing sequence.
