# Logging

Every request is logged by `core/karspark/auditlog.py` into `~/data/logs.db` (SQLite WAL), through an async
batched writer, so logging never slows a request. Every response carries `X-Request-Id`, the row's key.

## Tables

| table | one row per | contents |
|---|---|---|
| `requests` | HTTP or MCP call | request id, time, key, project, tier, IP, method, path, MCP tool, model, mode, requested and effective priority, status, error, total / queue / TTFT / generation ms, tokens in/out, bytes in/out, job id, stream |
| `bodies` | request | full request and response bodies (≤ 1 MiB each, longer ones truncated and flagged). Uploads and media outputs are not stored inline, only file ids. Streams store the assembled text and usage |
| `job_events` | job state change | state, actor (key or `system`), reason (e.g. "preempted by job_…, P0"), data |
| `scheduler_events` | scheduler action | `mode_request`, `mode_switch_start`, `mode_switch_done` (with seconds), `preempt`, `rate_limited`, `engine_failed`, `key_created`, `key_imported`, `error` |
| `engine_events` | engine change | state changes, `adopted`, `loaded` (with load seconds), errors |
| `resource_samples` | 10 s | memory used and available, GPU utilization, temperature, power |

Not logged: `/health`, `/metrics`, `/ui/static`. API keys are never logged (only the key id).

## Retention

`config/scheduler.yaml` keeps request and response bodies for 30 days (`bodies_days`) and request
metadata and events for 365 days (`meta_days`). Standalone uploads expire on their own tier schedule
(`retention_days`).

Spark's user crontab runs `~/bin/cleanup-job-artifacts` every hour at minute 40. It clears inputs,
outputs, and checkpoints from jobs that finished at least 48 hours earlier. Job records, idempotency,
and analytics remain available. `scripts/deploy.sh --cleanup-only spark` installs the script and
schedule while core stays live. On Spark, use `~/bin/cleanup-job-artifacts --check` for a plan or
`~/bin/cleanup-job-artifacts --apply` to run a sweep. Scheduled results are in
`journalctl -t karspark-job-cleanup`.

With core r40, the script uses the owner-only `POST /admin/cleanup` route. The route uses the
configured `job_artifact_days` and records an `artifact_cleanup` event with its cutoff and counts.

## Reading it

| who | how |
|---|---|
| any key | `GET /v1/usage?since=` (its own requests, tokens, jobs); `GET /v1/jobs/{id}/events` |
| owner | `GET /admin/logs/requests?key=&model=&since=&status=&path=&limit=`, `GET /admin/logs/requests/{id}` (with bodies), `GET /admin/logs/scheduler?since=` |
| owner | MCP `recent_requests`, `usage` per project |
| owner | `GET /metrics` (Prometheus: mode, engines, jobs by state and kind, streams, resources) |
| any key | `/ui` dashboard (asks for the key; owner keys see every project) |
| on the box | `sqlite3 ~/data/logs.db` (read-only: `sqlite3 -readonly`) |
