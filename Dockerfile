# REST API image: FastAPI + the champion model (LightGBM + CatBoost + text model).
# Build:  docker build -t sl-rent-api .
# Run:    docker run -p 8000:8000 sl-rent-api      ->  http://localhost:8000/docs
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# LightGBM needs the OpenMP runtime, which the slim image does not include
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Install dependencies first, so this layer is cached when only the code changes
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# Only what the API needs: code + the champion model (no data, notebooks or reports)
COPY src/__init__.py src/features.py src/models.py src/predictor.py src/
COPY api/ api/
COPY models/model.joblib models/metadata.json models/

# Run as a non-root user (security best practice)
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:' + __import__('os').environ.get('PORT', '8000') + '/health')"

# Render sets $PORT; locally it defaults to 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
