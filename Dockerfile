FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 appuser

WORKDIR /app
ENV DO_NOT_TRACK=1
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
RUN python -c "import streamlit, numpy, shap, onnxruntime, evidently"

COPY --chown=appuser:appuser api/ ./api/
COPY --chown=appuser:appuser database/ ./database/
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser frontend/ ./frontend/
COPY --chown=appuser:appuser download_models.py start_space.py ./
COPY --chown=appuser:appuser models/Notebook_pipelines/ ./models/Notebook_pipelines/
COPY --chown=appuser:appuser models/artifact_manifest.json ./models/artifact_manifest.json
COPY --chown=appuser:appuser models/Project_Parameter_Files/feature_lists.json ./models/Project_Parameter_Files/feature_lists.json
COPY --chown=appuser:appuser models/Project_Parameter_Files/Evalution_result/final_model_config.json ./models/Project_Parameter_Files/Evalution_result/final_model_config.json
RUN chown appuser:appuser /app

USER appuser
ENV HOME=/home/appuser PYTHONUNBUFFERED=1 PYTHONPATH=/app \
    API_URL=http://127.0.0.1:8000
EXPOSE 7860
CMD ["python", "start_space.py"]
