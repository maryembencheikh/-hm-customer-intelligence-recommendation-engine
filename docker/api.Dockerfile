# FastAPI backend serving the precomputed H&M recommendations (local use).
# The Parquet files are never in the image: docker compose mounts them read-only.
# The public demo uses docker/api-demo.Dockerfile (synthetic data only).
# The port comes from $PORT when set, 8000 otherwise.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    HM_RECO_ROOT=/app

WORKDIR /app
COPY docker/requirements-api.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && useradd --create-home --uid 1000 app
COPY src/ /app/src/
# Precompile once: PYTHONDONTWRITEBYTECODE would otherwise recompile at every start.
RUN python -m compileall -q /app/src

USER app
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn hm_reco.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
