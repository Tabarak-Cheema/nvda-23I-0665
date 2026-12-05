# syntax=docker/dockerfile:1.7
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --default-timeout=300 --retries 5 -r requirements.txt

COPY pyproject.toml params.yaml ./
COPY src ./src
RUN pip install --no-deps -e .

# Runtime directories; the bootstrap NVDA CSV is baked in for
# deployments without a host volume mount (e.g. Render free tier).
RUN mkdir -p /data /evidence /mlruns /models
COPY data/nvda.csv /data/nvda.csv

EXPOSE 8000

# Default command runs the API + agent loop. compose overrides as needed.
CMD ["python", "-m", "nvda.api.app"]
