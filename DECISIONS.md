# Decision log

Each entry records the options considered, the choice made, the rationale
and the residual risks. Thresholds referenced here are the frozen values
in `params.yaml` and `.env.example`.

## Model family

- Options considered: logistic regression on engineered features;
  random forest; gradient boosting (scikit-learn
  `GradientBoostingClassifier`).
- Choice: gradient boosting, 200 trees, depth 3, learning rate 0.05,
  subsample 0.8, `random_state=42`.
- Rationale: on the chronological holdout, logistic regression
  underfit the non-linear interactions between lagged returns and
  rolling volatility and produced probabilities clustered near 0.5.
  Random forest matched gradient boosting on accuracy but calibrated
  worse under Brier score. Gradient boosting is CPU-friendly, trains
  in seconds on a few thousand NVDA rows and has a small artifact
  footprint.
- Risks: still a shallow tabular learner; cannot represent regime
  change; probabilistic output is only as calibrated as the training
  window. Mitigated by the drift detector and the quality gate.

## Features

- Options considered: raw OHLC lags; engineered returns and rolling
  statistics; technical indicators (RSI, MACD, Bollinger bands);
  exogenous features (macro, sector ETF, options-implied
  volatility).
- Choice: lagged log-returns (`1,2,3,5,10`), rolling mean and standard
  deviation on close over `5,10,20`, and RSI(14). All features are
  computed strictly from information available through session `t`.
- Rationale: these features are robust to split-adjustment, do not
  require any external data source, and respect the past-only
  requirement. Exogenous data would introduce a supply dependency the
  assignment explicitly disallows.
- Risks: the feature set is narrow; some predictive signal in
  microstructure or cross-asset flow is unobservable.

## Evaluation

- Options considered: random k-fold; expanding-window walk-forward;
  single chronological holdout of the last N rows.
- Choice: chronological holdout of the last 150 observations.
  Reported metrics: balanced accuracy (both classes present) and
  Brier score.
- Rationale: k-fold leaks future information into training. Walk-forward
  is more informative but materially slower and adds a second
  hyperparameter (window size) with little marginal signal on a
  single-ticker daily series. A 150-row holdout is roughly seven
  months of trading, enough to exercise several short-term regimes.
- Risks: a single holdout is sensitive to its last-window regime.
  Mitigated by the drift detector observing the live snapshot and
  triggering retraining when PSI crosses the threshold.

## Drift detector

- Options considered: Kolmogorov–Smirnov on returns; Jensen–Shannon
  divergence on binned returns; Population Stability Index on
  close-to-close returns.
- Choice: PSI on close-to-close returns, threshold 0.20, minimum 60
  samples per window.
- Rationale: PSI is monotonic in distributional shift, easy to log
  with a single scalar statistic, and interpretable against widely
  used industry thresholds (0.1 warn, 0.2 action). The minimum sample
  count avoids spurious triggers on small windows just after service
  start-up.
- Risks: PSI collapses multi-dimensional shift onto one feature;
  structural breaks in volume or intraday range are not directly
  observed. Partially covered by the data-validation failure counter,
  which fires on structural anomalies.

## Quality gate

- Options considered: no gate (always promote); accuracy threshold
  only; balanced accuracy + non-regression on Brier.
- Choice: candidate is promoted only if balanced accuracy on the
  chronological holdout is at least 0.52 and its Brier score is not
  worse than the incumbent's.
- Rationale: 0.52 is a meaningful floor above the noisy 0.50
  break-even on a binary daily task; the Brier non-regression check
  prevents the common failure mode in which a candidate is "more
  confident" but worse calibrated.
- Risks: the floor is close to noise on small holdouts; a lucky
  window may promote a weak model. The non-regression clause on
  Brier blunts this.

## Retraining trigger

- Options considered: scheduled daily retrain; retrain on every
  event; retrain only on drift.
- Choice: automatic retraining on `DRIFT_DETECTED`, provided at
  least 20 new labeled rows have accumulated since the incumbent's
  training cutoff.
- Rationale: time-based retraining wastes compute when the regime is
  stable; per-event retraining destabilizes the serving model. The
  20-label floor matches roughly one trading month and is the point
  at which a candidate can plausibly improve on the incumbent.
- Risks: under a slow drift, PSI may never cross the threshold while
  performance decays; the quality gate's holdout check is the second
  line of defense here.

## Promotion and rollback

- Options considered: in-place model overwrite; separate immutable
  model files with an updating pointer; MLflow Model Registry stage
  transitions.
- Choice: each promoted model is written to
  `/models/<version>/model.pkl` and `/models/current.json` is
  atomically replaced to point at the new version. On load failure
  the service reads the previous `current.json` entry preserved
  under `/models/previous.json`.
- Rationale: atomic symlink-style promotion gives bit-exact rollback
  with no coordinator. The service keeps serving the previous
  version even if the new artifact is corrupt.
- Risks: pointer and artifact can go out of sync if the volume is
  truncated mid-write; the load path checks the file hash against
  the pointer's recorded hash.

## Model registry

- Options considered: MLflow Model Registry; file-based registry on a
  shared volume.
- Choice: file-based registry under `/models`, with MLflow used only
  for experiment tracking.
- Rationale: offline-first operation must survive MLflow being down.
  A directory on a mounted volume is trivially inspectable from the
  host and from the evaluator's `docker compose logs` session.
- Risks: no built-in model lineage UI; mitigated by
  `evidence/model_manifest.json` which records path, version, hash,
  dataset hash, training cutoff and the MLflow run ID.

## Agent design

- Options considered: LLM-driven agent with tool calls; deterministic
  policy loop with explicit action enum.
- Choice: deterministic policy loop. Each OPEN event is processed by
  a state machine over the documented action set, with every
  transition recorded in `agent_events.jsonl`.
- Rationale: auditability and reproducibility of the agent trace
  during the later replay. The policy has no non-determinism from
  external LLM calls, no API key dependency and runs on CPU-only
  containers.
- Risks: policy cannot improvise around novel failure modes; the
  abstention path and the `ERROR` action cover the fallbacks.

## Idempotence

- Options considered: dedupe on `event_id` alone; composite key over
  session, event and roll number.
- Choice: receipts stored under the composite key
  `(session_id, event_id, roll_no)`; an accepted envelope is reused
  byte-for-byte on retry.
- Rationale: matches the central API's own uniqueness rule and
  survives a cross-session container restart; prevents a stale
  session from overwriting a fresh one.
- Risks: on-disk corruption of the receipts store would lose
  idempotence; mitigated by writing append-only JSON Lines with an
  fsync per record.

## Abstention policy

- Codes used: `INVALID_DATA` (snapshot fails validation),
  `INSUFFICIENT_DATA` (fewer rows than minimum feature window),
  `MODEL_UNAVAILABLE` (no current model or load failure),
  `DRIFT_UNSAFE` (PSI above threshold and candidate not yet
  promoted).
- Choice: abstain with explicit code rather than emit a low-
  confidence guess.
- Rationale: assignment scoring treats an abstention as a Brier-loss
  of 1 on scored events, equivalent to a maximally wrong
  prediction; but a fabricated prediction on unsafe data risks
  producing degenerate submissions and contaminating the audit
  trail. Explicit codes surface the root cause in dashboards.
- Risks: over-abstention lowers coverage; thresholds are chosen so
  that healthy operation does not abstain.

## Secrets hygiene

- Choice: no secret is committed. `.env` is gitignored;
  `.env.example` lists every key with offline-safe defaults.
  `SLACK_WEBHOOK_URL` is injected from the environment into
  Alertmanager at container start; `MARKET_API_TOKEN` is read by the
  app process and never logged.
- Rationale: assignment requires explicit secret hygiene and the
  evaluator should be able to inspect the repository without being
  granted the Slack webhook or the replay token.
- Risks: a developer running `docker compose logs` could print the
  environment; the app masks known secret keys in its own log
  formatter.

## Baseline comparison

- Choice: the common causal baseline is the historical UP fraction
  over the last 60 valid canonical transitions, clipped to
  `[0.05, 0.95]`.
- Rationale: identical to the instructor's scoring baseline, so the
  model's local Brier delta against it is directly comparable to
  the final grade signal.
- Risks: a degenerate regime in which the UP fraction is nearly 1 or
  0 saturates the baseline and compresses the measurable skill
  margin; the clipping bounds keep the Brier loss finite.
