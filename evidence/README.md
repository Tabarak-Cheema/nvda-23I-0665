# evidence/

Runtime artifacts produced by the service.

Files checked into git:
- `slack_delivery.json` — Alertmanager-to-Slack alert delivery evidence
- `README.md` — this file

Files produced at runtime (gitignored; the compose stack mounts this
directory as a persistent volume):
- `model_manifest.json` — most recent model provenance (DVC-tracked via
  the `train` stage; `cache: false` so it is a plain file on disk)
- `state.json` — agent state (last event, last action, model version, …)
- `predictions.jsonl` — one record per prediction attempt (including
  failures) with the exact envelope sent and receipt returned
- `agent_events.jsonl` — per-action trace (FETCH, VALIDATE, DRIFT_CHECK,
  TRAIN, QUALITY_CHECK, PROMOTE, PREDICT, SUBMIT, ABSTAIN, ERROR)
- `agent_receipts.jsonl` — receipts for the central `/v1/agent-events`
  POSTs

Secrets are never persisted in any of the files above.
