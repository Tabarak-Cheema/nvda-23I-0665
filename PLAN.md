# Four-hour sprint plan

Roll number: 23I-0665. The plan below is the initial time-box committed at
the start of the sprint. Each hour lists its concrete deliverables and the
exit criterion that had to hold before moving on.

## Hour 1 — Scaffold, data, validation, DVC

- Repository bootstrap: `README.md` skeleton, `PLAN.md`, `DECISIONS.md`,
  `.gitignore`, `.env.example` with every documented key, `Makefile`
  targets `train` and `test`, empty `src/` and `tests/` packages.
- Ingestion: `src/data/ingest.py` reads `data/all_stocks_5yr.csv`, filters
  to `Name == "NVDA"`, sorts by date and writes `data/nvda.csv`.
- Validation: schema + value checks (unique chronological dates; positive
  OHLC; `low <= open,close <= high`; non-negative integer volume) with a
  failure counter wired for later Prometheus export.
- DVC: `dvc init`, add both CSVs, declare the `ingest` stage in
  `dvc.yaml`, configure a local remote under `.dvcstore/`.
- Exit: `dvc repro ingest` green; `pytest tests/test_validation.py` green.

## Hour 2 — Features, training, MLflow, quality gate

- Features: lagged returns (`1,2,3,5,10`), rolling mean/std on close over
  `5,10,20` and RSI(14). Strictly past-only; label is sign of next-close
  minus current close with ties encoded as DOWN.
- Split: last 150 rows chronological holdout.
- Training: scikit-learn `GradientBoostingClassifier` from `params.yaml`;
  logged to MLflow (`nvda-direction`) with balanced accuracy and Brier
  score, confusion matrix and serialized model artifact.
- Quality gate: `src/train/promote.py` compares the candidate against
  `/models/current.json`; promote iff balanced accuracy >= 0.52 and Brier
  does not regress. Promotion writes a new model file and atomically
  swaps the `current.json` pointer.
- Exit: `make train` runs end-to-end with an MLflow run visible in the
  UI; `tests/test_promotion.py` covers both promote and reject paths.

## Hour 3 — API, agent, metrics, Dockerfile

- FastAPI service: `/health`, `/ready`, `/prediction/latest`,
  `/metrics`, `/agent/status`. Model loaded once at process start from
  `/models/current.json`; hot-reload on file change.
- Agent loop: deterministic policy over the actions `FETCH, VALIDATE,
  DRIFT_CHECK, PREDICT, SUBMIT, ABSTAIN, RETRAIN_REQUESTED, TRAIN,
  QUALITY_CHECK, PROMOTE, REJECT, ERROR`. In `offline` mode, synthesizes
  events from the local CSV; in `replay` mode, polls the central API.
- Prometheus metrics: the six required `nvda_*` series exposed via
  `prometheus_client`.
- Dockerfile: slim Python 3.11 base, non-root user, `pip install`
  pinned dependencies, `uvicorn` entry point.
- Exit: `docker build .` succeeds; `curl /metrics` returns the required
  names.

## Hour 4 — Compose, monitoring, CI, tests, docs freeze

- `compose.yaml` with `app`, `mlflow`, `prometheus`, `grafana`,
  `alertmanager`; named volumes for `evidence`, `models`, `mlflow`,
  `prometheus`, `grafana`, `alertmanager`.
- Monitoring configs: `prometheus.yml` scrape of `app:8000/metrics`,
  `alerts.yml` for drift and validation-failure rules,
  `alertmanager.yml` routing to Slack via `SLACK_WEBHOOK_URL`, Grafana
  provisioning with a prediction / drift dashboard.
- CI: `.github/workflows/ci.yml` runs `pytest`, builds the image and
  publishes to GHCR on `main`.
- Tests: validation, leakage, prediction contract, idempotence,
  promotion, rollback.
- Docs freeze: README, PLAN, DECISIONS, model manifest under
  `evidence/model_manifest.json`, `submission.json`, empty
  `prompts.jsonl` ready for live annotation.
- Exit: `docker compose up --build -d` boots, all five services healthy;
  CI green on push; final commit SHA recorded for submission.

## Plan evolution

The plan above was committed at the start of the sprint. The revisions
that were made during execution, and the commits that carried them, are
summarized below.

- Hour 2 — model family. The initial baseline was a logistic regression
  on the same feature set. Its calibration was poor (Brier score barely
  below the UP-fraction baseline) and the probability scores clustered
  near 0.5, which would have forced constant abstention under the agent
  policy. Switched to `GradientBoostingClassifier` with shallow trees;
  the quality-gate thresholds in `params.yaml` were set after this
  change.
- Hour 3 — drift detector. First implementation used a Kolmogorov–
  Smirnov test on close-to-close returns, but its p-values flipped
  between daily windows and would have triggered spurious retrains.
  Replaced with Population Stability Index on the same series, with a
  frozen threshold of 0.20 and a 60-sample minimum; the behavior is
  monotone in the measured distributional shift and matches what the
  policy records in `agent_events.jsonl`.
- Hour 3 — agent design. An LLM-driven planner was considered but
  dropped in favor of a deterministic policy loop. The decision is in
  `DECISIONS.md`; the main driver was reproducibility of the agent
  trace during the later replay.
- Hour 4 — registry. MLflow Model Registry was dropped in favor of a
  file-based `/models/current.json` pointer. This keeps the service
  functional even if the MLflow container is down and simplifies the
  atomic-swap promotion path.
