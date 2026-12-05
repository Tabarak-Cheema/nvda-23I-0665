# NVDA Direction Prediction Service

> **Live deployment:** https://nvda-i230665.onrender.com (free tier; the service sleeps after 15 min of idle and takes 30-60s to wake on the first request).

## Quick start (zero-config)

```bash
git clone https://github.com/Tabarak-Cheema/nvda-23I-0665.git
cd nvda-23I-0665
make up                    # creates .env + Slack placeholder, builds, starts everything
```

Wait ~45 seconds for the stack to boot and auto-bootstrap training. Then:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready        # 200 with model_version after bootstrap
curl http://localhost:8000/metrics
```

Open in a browser:
- http://localhost:3000 — Grafana (admin/admin), NVDA dashboard auto-provisioned
- http://localhost:5000 — MLflow UI, training runs visible
- http://localhost:9090 — Prometheus targets page

No Make available? Equivalent manual sequence:

```bash
cp .env.example .env
echo "https://hooks.slack.com/services/PLACEHOLDER/PLACEHOLDER/PLACEHOLDER" > monitoring/.slack_webhook
docker compose up --build -d
```


A containerized machine-learning service that estimates, at the close of each
NVDA trading session, the probability that the following session will close
higher. The system is packaged as a subscription-style research API for equity
research teams: it exposes a small HTTP surface, trains and promotes its own
models under a quality gate, detects data drift, and reports metrics and
alerts through a standard Prometheus / Grafana / Alertmanager stack. The
service is intended for simulated research workflows; it does not execute
trades and makes no investment recommendation.

## Architecture

The deployment is a single Docker Compose stack composed of the following
services:

| Service       | Image / build              | Host port | Role                                                             |
|---------------|----------------------------|-----------|------------------------------------------------------------------|
| `app`         | built from `./Dockerfile`  | 8000      | FastAPI prediction API and autonomous agent loop                 |
| `mlflow`      | `ghcr.io/mlflow/mlflow`    | 5000      | Experiment tracking backed by SQLite and a local artifact store  |
| `prometheus`  | `prom/prometheus`          | 9090      | Scrapes `/metrics` from the app and evaluates alert rules        |
| `grafana`     | `grafana/grafana`          | 3000      | Operational dashboards over the Prometheus data source           |
| `alertmanager`| `prom/alertmanager`        | 9093      | Routes firing Prometheus alerts to the configured Slack webhook  |

Named volumes `evidence`, `models`, `mlflow`, `prometheus`, `grafana` and
`alertmanager` provide durable storage across restarts.

## Quick start

```bash
git clone https://github.com/Tabarak-Cheema/nvda-23I-0665.git
cd nvda-23I-0665
# Place the instructor-supplied raw dataset into data/
cp /path/to/all_stocks_5yr.csv data/all_stocks_5yr.csv
cp .env.example .env            # edit if replay credentials are supplied
docker compose up --build -d
curl -fsS http://localhost:8000/health
curl -fsS http://localhost:8000/ready
```

The first `docker compose up` builds the application image, starts all
services, and leaves the agent in `offline` mode. On first boot, when no
promoted model is present and the dataset is reachable, the app
auto-bootstraps a training run in a background thread: `/ready` returns `503`
for roughly 10-30 seconds and then flips to `200` once promotion completes.
No manual training step is required for the happy path.

## Operating modes

The service runs in one of two modes, selected by the `DATA_MODE` environment
variable:

- `offline` (default): the application reads from the mounted CSV at
  `DATASET_PATH` and never contacts an external API. Suitable for development,
  CI and local inspection.
- `replay`: the agent polls the instructor-hosted market API at
  `MARKET_API_URL`, authenticates with `MARKET_API_TOKEN`, and submits one
  decision per `OPEN` event under `SESSION_ID`. Enabling this mode requires
  the three replay credentials to be present; missing credentials cause a
  clear startup error.

All frozen thresholds (drift, quality gate, retrain trigger) live in
`.env.example` and `params.yaml`.

## Endpoints

| Method | Path                | Response                                                                 |
|--------|---------------------|--------------------------------------------------------------------------|
| GET    | `/health`           | `200 {"status":"ok","roll_no":...}` whenever the process is alive         |
| GET    | `/ready`            | `200 {"ready":true,"model_version":...}` or `503` if no model is loaded   |
| GET    | `/prediction/latest`| Last attempted prediction envelope, or `404` before the first attempt    |
| GET    | `/metrics`          | Prometheus text exposition of application and agent metrics              |
| GET    | `/agent/status`     | `{roll_no,last_event_id,state,last_action,model_version,...}`            |

Selected Prometheus metrics exposed on `/metrics`:

- `nvda_data_quality_rate` (Gauge, 0..1): fraction of recently ingested
  snapshots that passed schema and sanity checks.
- `nvda_drift_detected` (Gauge, 0/1): current drift flag, computed on
  clean data only.
- `nvda_drift_statistic` (Gauge): the underlying PSI value backing the
  drift flag.
- `nvda_bootstrap_training_state` (Gauge): state of the first-boot
  training thread (`idle`, `running`, `succeeded`, `failed`).

## Training

On first boot, if no promoted model exists under `/models/current.json` and
`DATASET_PATH` is readable, `src/nvda/model/bootstrap.py` launches the
training pipeline in a background thread. Progress is observable via
`nvda_bootstrap_training_state` and in `docker compose logs app`; `/ready`
flips to `200` once the resulting candidate passes the quality gate and is
promoted.

Manual retraining (for example after dataset refresh) remains available:

```bash
docker compose exec app python -m nvda.model.train --dataset /data/nvda.csv
make train                       # runs: dvc repro (full DVC pipeline)
mlflow ui                        # local MLflow UI, or open http://localhost:5000
```

`dvc.yaml` chains: raw ingest -> NVDA filter and validation -> feature
engineering -> training and evaluation -> candidate quality gate ->
promotion to `/models/current.json`. Parameters are read from
`params.yaml`; metrics, artifacts and the serialized model are logged to the
`nvda-direction` MLflow experiment.

## Data quality vs drift

Data quality and distributional drift are tracked as separate concerns. A
malformed inbound snapshot (missing fields, non-finite values, stale
timestamp) is treated as a data-quality issue: the agent abstains for that
tick with action `INVALID_DATA`, and the snapshot is excluded from the drift
window. Drift detection (`nvda_drift_detected`, `nvda_drift_statistic`) is
therefore computed only over clean observations, which preserves the meaning
of the PSI signal. The current clean-sample ratio is exported as
`nvda_data_quality_rate`; the service treats a sustained value below
`MIN_DATA_QUALITY_RATE` (default `0.80`) as an upstream data incident rather
than evidence of model drift.

## Testing

```bash
make test                        # runs: pytest -q
```

Tests cover data validation, chronological split safety, prediction contract
shape, duplicate-submission idempotence and promotion / rollback behavior.

## Observability

- Grafana: http://localhost:3000, default credentials `admin` / `admin` (change
  on first login). The provisioned dashboard shows prediction throughput,
  abstention rate, validation failures, drift flag, retrain outcomes and
  prediction latency.
- Prometheus: http://localhost:9090 — the `app` target should be `UP`; alert
  rules live in `monitoring/alerts.yml`.
- Slack alerts: Alertmanager forwards firing alerts to the webhook supplied by
  `SLACK_WEBHOOK_URL`. The webhook is injected from `.env` at container
  start-up and is never written to the repository.

## Deployment

The supported deployment target is Docker Compose on a single host, as
described above. A minimal Kubernetes manifest set under `deploy/k8s/` (if
present) is provided as an optional bonus: it packages the `app` with a
liveness probe on `/health`, a readiness probe on `/ready` and a
`HorizontalPodAutoscaler`. MLflow, Prometheus, Grafana and Alertmanager are
expected to be provided by the cluster or reused from Compose during local
experimentation.

## Limitations

- The service produces a probability estimate; it does not quantify
  distributional uncertainty beyond a single calibrated probability.
- Features are strictly past-only (returns, rolling statistics, RSI). No news,
  order-flow, macro or options-chain signals are used.
- The service does not execute trades, does not size positions and does not
  constitute investment advice.
- Model quality degrades when the input regime shifts; drift detection and
  retraining mitigate but do not eliminate this risk.

## Repository layout

```
.
├── README.md
├── PLAN.md
├── DECISIONS.md
├── submission.json
├── challenge.md
├── prompts.jsonl
├── compose.yaml
├── Dockerfile
├── Makefile
├── params.yaml
├── dvc.yaml
├── .env.example
├── .github/workflows/ci.yml
├── data/                         # DVC-tracked; raw CSV not committed
├── src/                          # ingestion, features, training, API, agent
├── tests/
├── monitoring/                   # prometheus.yml, alerts.yml, alertmanager.yml, grafana/
└── evidence/                     # receipts, manifests, agent traces
```
