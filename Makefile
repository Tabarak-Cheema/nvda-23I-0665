.PHONY: help setup install test lint train run build up down logs clean ingest

help:
	@echo "Targets: setup install test lint train run build up down logs clean ingest"
	@echo ""
	@echo "Quick start (requires Docker Desktop running):"
	@echo "    make up           # creates .env, starts the whole stack"
	@echo "    curl localhost:8000/ready"

# One-shot: create .env and placeholder Slack webhook if they do not exist yet.
setup:
	@test -f .env || (cp .env.example .env && echo "created .env from .env.example")
	@test -f monitoring/.slack_webhook || (echo "https://hooks.slack.com/services/PLACEHOLDER/PLACEHOLDER/PLACEHOLDER" > monitoring/.slack_webhook && echo "created monitoring/.slack_webhook (placeholder; replace with real URL for live alerts)")

install:
	pip install -r requirements-dev.txt
	pip install -e .

test:
	pytest -v --cov=src/nvda --cov-report=term-missing

lint:
	ruff check src tests

ingest:
	python -c "from pathlib import Path; from nvda.data.ingest import extract_nvda; extract_nvda(Path('data/all_stocks_5yr.csv'), Path('data/nvda.csv'))"

train:
	python -m nvda.model.train --dataset $${DATASET_PATH:-data/nvda.csv}

run:
	uvicorn nvda.api.app:app --host 0.0.0.0 --port 8000

build: setup
	docker compose build

# `make up` runs setup first, builds the image, then brings the stack up.
up: setup
	docker compose up --build -d
	@echo ""
	@echo "Stack starting. Give it ~45s then:"
	@echo "    curl http://localhost:8000/health"
	@echo "    curl http://localhost:8000/ready"
	@echo "    open http://localhost:3000   # Grafana admin/admin"
	@echo "    open http://localhost:5000   # MLflow UI"

down:
	docker compose down

logs:
	docker compose logs -f app

clean:
	rm -rf .pytest_cache .coverage htmlcov __pycache__ src/*.egg-info
