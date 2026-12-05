# DEPLOYMENT.md

Deployment guide for the NVDA Stock Direction Prediction service.

- Student roll number: 23I-0665
- Repository: https://github.com/Tabarak-Cheema/i230665-mlops-final-activity
- Stack: FastAPI application orchestrated with Docker Compose, with MLflow, Prometheus, Grafana, and Alertmanager.

This document is written for a reader who has never deployed anything before. Every command is shown explicitly. Follow the parts in order.

---

## Part 1 — Local deployment with Docker Compose

Audience: a student on a Windows laptop with Docker Desktop already installed.

### 1.1 Prerequisites check

1. Start Docker Desktop from the Windows Start menu. Wait until the Docker Desktop window shows the status "Engine running" at the bottom-left (about 30-60 seconds).
2. Open a PowerShell or Windows Terminal window and confirm Docker is reachable:

   ```powershell
   docker --version
   docker compose version
   ```

   Both commands should print version strings. If either fails, Docker Desktop is not fully started yet.
3. Clone the repository into a working folder and change into it:

   ```powershell
   git clone https://github.com/Tabarak-Cheema/i230665-mlops-final-activity.git
   cd i230665-mlops-final-activity
   ```
4. Confirm the NVDA dataset is present. The application expects a CSV at `data/nvda.csv` inside the repository:

   ```powershell
   dir data\nvda.csv
   ```

   If the file is missing, obtain it from the course materials and place it at that exact path before continuing.

### 1.2 Create the `.env` file

The services read configuration from a file named `.env` at the repository root. A template is committed as `.env.example`.

1. Copy the template:

   ```powershell
   copy .env.example .env
   ```
2. Open `.env` in a text editor (Notepad is fine) and review the values. For local, offline work the defaults are correct:

   - `ROLL_NO=23I-0665` identifies you in logs and metrics labels.
   - `DATA_MODE=offline` tells the app to read the local CSV rather than contact a central replay server.
   - `DATASET_PATH=/data/nvda.csv` is the path inside the container (the `data/` folder on your laptop is mounted there by Compose).
   - `EVIDENCE_PATH=/evidence` is where the app writes drift reports and evaluation artefacts.
   - Drift and quality thresholds (for example `DRIFT_PSI_THRESHOLD`, `QUALITY_MIN_ROWS`) control when the monitor flags a problem. Keep the defaults for the first run.

### 1.3 First build and start

Run the following from the repository root:

```powershell
docker compose up --build -d
```

What the flags mean:

- `up` starts all services defined in `docker-compose.yml`.
- `--build` rebuilds the `app` image from the local `Dockerfile` instead of reusing a cached image. You need this the first time and after any code change.
- `-d` runs the containers in the background ("detached") so you keep your terminal.

Expected timing: 5-10 minutes the first time, because Docker downloads the base images for Prometheus, Grafana, MLflow, and Alertmanager (several hundred MB in total) and then builds the app image. Subsequent starts take 10-30 seconds.

You can watch progress in a second terminal with:

```powershell
docker compose logs -f
```

Press Ctrl+C in that second terminal to stop tailing the logs. The containers keep running.

### 1.4 Verify each service

With the stack up, run these checks.

1. App health and readiness:

   ```powershell
   curl http://localhost:8000/health
   curl http://localhost:8000/ready
   curl http://localhost:8000/metrics
   ```

   `/health` should return HTTP 200 with a small JSON body. `/ready` returns `ready:false` with HTTP 503 for the first 10-30 seconds after boot while the auto-bootstrap training thread runs, then flips to HTTP 200 with a populated `model_version` once the candidate is promoted. `/metrics` returns a long text/plain response with Prometheus metrics.
2. Open each of the following URLs in a browser:

   - Grafana: http://localhost:3000 — default username `admin`, default password `admin`. Grafana will force you to set a new password on first login. Pick anything memorable; you will not share this password.
   - Prometheus: http://localhost:9090 — the "Status > Targets" page should list the `app` target as UP.
   - MLflow: http://localhost:5000 — the Experiments page loads even before any run exists.
   - Alertmanager: http://localhost:9093 — the Alerts page loads, initially empty.

### 1.5 Common first-run problems

- Port already in use (3000, 5000, 8000, 9090, or 9093). Another program on your laptop is using that port. Either stop that program, or edit the `ports:` section of `docker-compose.yml` to map a different host port (for example change `"3000:3000"` to `"3001:3000"` and then open http://localhost:3001).
- "Cannot connect to the Docker daemon." Docker Desktop is not running. Start it and wait for "Engine running".
- Containers are killed or very slow. Docker Desktop on Windows runs inside WSL2 and defaults to a small memory limit. Open Docker Desktop > Settings > Resources and raise the memory limit to at least 4 GB (6 GB is more comfortable), then click Apply & Restart.

### 1.6 First-boot auto-training

No manual training command is required for the first boot. When the `app` container starts and finds no promoted model under `/models/current.json`, it launches the training pipeline in a background thread (see `src/nvda/model/bootstrap.py`). Expect `/ready` to return HTTP 503 for roughly 10-30 seconds and then flip to HTTP 200 with a populated `model_version`.

You can watch the bootstrap thread in the application log:

```powershell
docker compose logs app
```

Look for log lines from `nvda.model.bootstrap` reporting the dataset shape, the candidate metrics, and a final promotion line. Retraining later (for example after refreshing `data/nvda.csv`) is still available with:

```powershell
docker compose exec app python -m nvda.model.train --dataset /data/nvda.csv
```

### 1.7 Confirm the model is live

```powershell
curl http://localhost:8000/ready
```

Once the bootstrap thread has promoted a model, the response includes `"ready": true` and a `model_version` field.

### 1.8 Open the Grafana dashboard

1. Go to http://localhost:3000 and log in.
2. In the left sidebar click Dashboards.
3. Open the folder named for this project and click the dashboard titled "NVDA Market Intelligence". It is provisioned automatically from the files under `grafana/` in the repository, so it appears without manual import.

### 1.9 Stopping the stack

To stop the containers but keep their volumes (recommended day-to-day):

```powershell
docker compose down
```

To also remove the named volumes (Prometheus history, Grafana settings, MLflow runs):

```powershell
docker compose down -v
```

Do not use `-v` normally. It deletes your MLflow experiment history and Grafana password. Use it only when you deliberately want a clean slate.

---

## Part 2 — GHCR image publishing (automatic via CI)

GHCR (GitHub Container Registry) is GitHub's built-in Docker image host at `ghcr.io`.

1. The workflow `.github/workflows/ci.yml` builds the app image and pushes `ghcr.io/<owner>/<repo>:latest` on every push to the `main` branch. No manual step is needed after the initial setup.
2. First-time setup — make the package public so that Render (Part 3) can pull it without a token:
   1. On GitHub, open your profile, then click Packages.
   2. Click the package named `i230665-mlops-final-activity`.
   3. Click Package settings on the right.
   4. Scroll to Danger Zone, click Change visibility, pick Public, and confirm.
3. Pull the image manually from any machine with Docker to confirm it works:

   ```powershell
   docker pull ghcr.io/tabarak-cheema/i230665-mlops-final-activity:latest
   ```

---

## Part 3 — Free cloud deployment (Render.com)

Render.com offers a free Docker-based web service tier that deploys from GHCR or directly from a Git repository and does not require a credit card.

### 3.1 Create a Render account

1. Open https://render.com in a browser.
2. Click Get Started (or Sign Up) in the top-right.
3. Choose Sign up with GitHub and authorise Render to access your repositories. When prompted, grant access to the `i230665-mlops-final-activity` repository (you can also grant access to all repositories if you prefer).
4. Confirm your email address via the link Render sends you.

### 3.2 Create the Web Service

1. In the Render dashboard, click the New button in the top-right and choose Web Service.
2. Select "Build and deploy from a Git repository" and click Next.
3. Find `i230665-mlops-final-activity` in the list and click Connect.

### 3.3 Configure the service

Fill in the form exactly as follows:

- Name: `nvda-mlops` (or any name you prefer).
- Region: pick the one geographically closest to you.
- Branch: `main`.
- Root Directory: leave blank.
- Runtime: `Docker`.
- Dockerfile Path: `./Dockerfile`.
- Instance Type: `Free`.
- Health Check Path: `/health`.

Leave all other fields at their defaults.

### 3.4 Environment variables

Scroll to the Environment Variables section and click Add Environment Variable for each key from `.env.example`. At minimum set:

- `ROLL_NO` = `23I-0665`
- `DATA_MODE` = `offline`
- `DATASET_PATH` = `/data/nvda.csv`
- `EVIDENCE_PATH` = `/evidence`
- `DRIFT_PSI_THRESHOLD` = value from `.env.example`
- `QUALITY_MIN_ROWS` = value from `.env.example`
- `MIN_DATA_QUALITY_RATE` = `0.80`
- any other threshold or feature-flag key listed in `.env.example`

These are what you will change later when the instructor provides replay credentials (see Part 4).

Click Create Web Service at the bottom. Render will pull the repository, build the Docker image, and start it. The first build usually takes 8-15 minutes. The build log streams on-screen; when the status badge turns green and reads "Live", the service is reachable at the URL shown at the top of the page, for example `https://nvda-mlops.onrender.com`.

### 3.5 Free-tier limitations (read this)

> Note on the free plan:
>
> - The service sleeps after 15 minutes of no incoming traffic. The next request wakes it; expect a 30-60 second cold start on that first request.
> - RAM is capped at 512 MB. The app fits, but training a model inside the Render container may fail; train locally and rely on the model baked into the image, or use a worker job for training.
> - The free tier has no persistent disk. Contents of `evidence/` and `models/` are lost on every redeploy. This is acceptable for the one-week assignment window but should be noted in your report.

### 3.6 Alternative free hosts (one week of uptime)

- Railway.app — one-time free trial credit (about $5) that covers roughly a week of continuous use of a small service. Deploys directly from the GitHub repo.
- Fly.io — free allowance covers a small shared-CPU VM; requires the `flyctl` CLI and a `fly.toml` config.
- Koyeb — free tier includes one small always-on web service built from a Dockerfile or GHCR image.

Paid plans on any of the above are not needed for this assignment.

---

## Part 4 — Making it the "replay" service for the lab

When the instructor provides the central replay URL, access token, and session ID:

1. In the Render dashboard, open your service and click Environment on the left.
2. Add or update these variables:

   - `DATA_MODE` = `replay`
   - `REPLAY_URL` = value provided by the instructor
   - `REPLAY_TOKEN` = value provided by the instructor
   - `REPLAY_SESSION_ID` = value provided by the instructor
3. Click Save Changes. Render queues a redeploy automatically. If it does not, click Manual Deploy > Deploy latest commit in the top-right.
4. Click Logs on the left and watch for the line `Replay agent started`. Subsequent log lines should show the agent fetching ticks from the central server.

---

## Part 5 — Smoke-test checklist

Run through this list immediately after any deploy (local or Render). Replace `BASE` with `http://localhost:8000` locally or `https://<your-service>.onrender.com` on Render.

- `GET BASE/health` returns HTTP 200.
- `GET BASE/ready` returns HTTP 200 with `ready: true` and a non-empty `model_version` (after at least one training run).
- `GET BASE/metrics` returns Prometheus text format and contains metric names beginning with `nvda_`.
- `GET BASE/agent/status` returns valid JSON describing the current agent state.
- Grafana loads at port 3000 (local) and the dashboard titled "NVDA Market Intelligence" opens and renders its panel titles.

If every item passes, the deployment is healthy.
