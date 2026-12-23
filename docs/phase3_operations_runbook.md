# MULE-X Phase 3 — Operations, Security & Disaster Recovery Runbook

## 1. Environments
- **Backend Phase 3 Runtime:** `.venv-phase3\Scripts\python.exe` (`requirements-phase3.txt` / `pyproject.toml`)
- **Phase 2 PyTorch Training Runtime (Isolated):** `.venv-phase2b\Scripts\python.exe`
- **Production Container Stack:** `docker-compose.yml` (`postgres:16-alpine` + `mulex-backend`)

## 2. Database & Migrations
- Local dev defaults automatically to SQLite WAL (`data/db/mulex.db`) with `PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;`.
- Production enforces explicit `DATABASE_URL` (`postgresql+psycopg://...`) and strong `JWT_SECRET_KEY` (`>= 32` chars).
- Run schema migrations before startup:
  ```powershell
  alembic upgrade head
  ```

## 3. Atomic Database Backup & Integrity Check
Create timestamped backups with `PRAGMA integrity_check` (SQLite) or `pg_dump` (PostgreSQL):
```powershell
.\.venv-phase3\Scripts\python.exe scripts/backup_phase3_db.py
```

## 4. Pre-Built Data Index & Offline Reports
- **Graph Index (`data/graph_v1/`):** `.\.venv-phase3\Scripts\python.exe scripts/build_phase3_graph_index.py`
- **OOF Model Benchmark (`output/evaluation_v2/`):** `.\.venv-phase3\Scripts\python.exe scripts/run_phase3_model_eval.py`
- **Drift Observatory Baseline (`output/monitoring_v1/`):** `.\.venv-phase3\Scripts\python.exe scripts/compute_phase3_drift_baseline.py`

## 5. Health & Prometheus Observability
- Liveness: `GET /health/live`
- Readiness (checks Serving Parquet store + Frozen Model files + Relational DB `SELECT 1`): `GET /health/ready`
- Prometheus metrics scrape: `GET /metrics` (`mulex_http_requests_total`, `mulex_http_request_duration_ms`)
