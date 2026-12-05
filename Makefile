.PHONY: help install test lint train run build up down logs clean

help:
	@echo "Targets: install test lint train run build up down logs clean"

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

build:
	docker compose build

up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f app

clean:
	rm -rf .pytest_cache .coverage htmlcov __pycache__ src/*.egg-info
