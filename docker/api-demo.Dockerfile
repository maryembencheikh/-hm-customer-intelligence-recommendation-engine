# Public demo API (Render): synthetic data only.
# - The build context holds only src/ and docker/ (.dockerignore): no H&M /
#   Kaggle data, no model, no production artifact can enter this image.
# - The demo dataset is generated here from a fixed seed (hm_reco.demo.generate).
# - HM_RECO_MODE=demo: the API reads only /app/demo_data, never real data paths.
# The port comes from $PORT (set by Render), 8000 otherwise.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    HM_RECO_ROOT=/app \
    HM_RECO_MODE=demo \
    HM_RECO_DEMO_DIR=/app/demo_data

WORKDIR /app
COPY docker/requirements-api.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && useradd --create-home --uid 1000 app
COPY src/ /app/src/
RUN python -m compileall -q /app/src && python -m hm_reco.demo.generate --output /app/demo_data

USER app
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn hm_reco.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
