# Backend image: FastAPI + the verified inference layer. Models, raw and processed data are NOT baked in (they are git-ignored artifacts
# of the project); docker-compose mounts them read-only. Build context is the repository root.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
# libgomp1: OpenMP runtime needed by xgboost / scikit-learn wheels on slim images
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements/api.txt requirements/api.txt
RUN pip install -r requirements/api.txt

COPY api ./api
COPY src ./src

RUN useradd --create-home --uid 10001 appuser
USER appuser

ENV MODELS_DIR=/data/models RAW_DATA_DIR=/data/raw PROCESSED_DATA_DIR=/data/processed REPORTS_DIR=/data/reports
EXPOSE 8000
# Loading models + the history store takes ~10-20 s, hence the long start period.
HEALTHCHECK --interval=15s --timeout=5s --start-period=90s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4).status == 200 else 1)"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
