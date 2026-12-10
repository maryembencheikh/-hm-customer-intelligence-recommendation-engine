# Streamlit frontend; it only calls the API (HM_RECO_API_URL).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    HM_RECO_API_URL=http://api:8000

WORKDIR /app
COPY docker/requirements-ui.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && useradd --create-home --uid 1000 app
COPY src/hm_reco/ui/ /app/src/hm_reco/ui/

USER app
EXPOSE 8501
CMD ["streamlit", "run", "src/hm_reco/ui/streamlit_app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
