# MULE-X — Anti-Money Laundering (AML) Mule Intelligence Platform

A deployable full-stack AML investigation workbench and multi-bank machine learning engine for detecting, tracing, and auditing bank mule accounts across heterogeneous payment networks.

---

## Architecture Overview

MULE-X combines three tightly integrated layers:

1. **Evidence-First FastAPI Backend (`src/api/`, `src/services/`, `src/core/`):**
   - Sub-5 ms P50 account dossier lookups with centralized PII masking
   - Verifiable AML evidence ledgers, temporal burst/motif detection, and deterministic decision replay
   - Bounded Cytoscape.js bipartite counterparty & money-flow graph queries
   - Case management, JWT RBAC authentication, rate limiting, structured observability, and Alembic database migrations (PostgreSQL in production / SQLite WAL in local dev)
2. **Investigator Workbench Frontend (`frontend/src/`):**
   - React + TypeScript + Vite + Tailwind CSS operational UI
   - Paginated account triage queue, 360° account dossiers, interactive network graph workspace, money-flow explorer, transaction timelines, case drafts, and model intelligence dashboards
3. **Multi-Bank ML & Graph Scoring Engine (`src/fih26_engine/`, `src/research_engine/`, `src/ml/`):**
   - Leakage-free quarterly temporal validation and Positive-Unlabeled (PU) debiasing
   - Cross-bank directed payment-rail (`UPI + IMPS + NEFT + RTGS`) RRN graph construction and multi-hop propagation
   - Non-circular Track-B fraud money-trail tracing, digital takeover telemetry (`D3`), banking legitimacy anchors (`D4`), within-bank percentile normalization + ECOD anomaly heads, and calibrated LightGBM / XGBoost / CatBoost / Neural / GNN ensembles

---

## Code Tour (Where to Start)

| Area | Path | Description |
| :--- | :--- | :--- |
| **Backend API** | [`src/api/`](./src/api/) | FastAPI routers (`accounts`, `cases`, `operations`, `auth`, `health`, `monitoring`) |
| **Domain Services** | [`src/services/`](./src/services/) | Triage, evidence ledger, money flow, graph intelligence, PII masking, decision replay |
| **Core Config & Security** | [`src/core/`](./src/core/) | Pydantic settings, JWT/RBAC auth, SQLAlchemy models, structured logging |
| **Frontend Workbench** | [`frontend/src/`](./frontend/src/) | React + TypeScript pages, dossier tabs, and Cytoscape network workspace |
| **FIH 2026 ML Engine** | [`src/fih26_engine/`](./src/fih26_engine/) | Multi-bank feature engineering (`v3`–`v6`), directed RRN graph, GNN/GBDT pipelines, leakage tests |
| **Research & Temporal ML** | [`src/research_engine/`](./src/research_engine/) | Nested CV, Protocol A/B cutoff isolation, calibration, and temporal motif/transformer modules |
| **Serving Data Builder** | [`pipelines/build_serving_data.py`](./pipelines/build_serving_data.py) | Builds optimized serving artifacts for the FastAPI backend |
| **Database Migrations** | [`alembic/`](./alembic/) | Schema migrations for users, cases, notes, and audit logs |
| **Automated Tests** | [`tests/`](./tests/) | Phase 1–3 unit, API contract, RBAC, leakage-isolation, and E2E tests |
| **Docs & Audits** | [`docs/`](./docs/) & [`reports/`](./reports/) | Architecture reviews, API contracts, ablation reports, and security/operations runbooks |

---

## Core API Endpoints

| Method | Endpoint | Description | P50 Latency |
| :--- | :--- | :--- | :--- |
| `GET` | `/health/live` | Process liveness probe | `3.16 ms` |
| `GET` | `/health/ready` | Data store & model readiness probe | `3.07 ms` |
| `GET` | `/api/v1/accounts` | Paginated triage queue (search, risk tier, sort) | `115.12 ms` |
| `GET` | `/api/v1/accounts/{id}` | 360° Account & Customer Dossier (Masked PII) | `3.82 ms` |
| `GET` | `/api/v1/accounts/{id}/risk` | Risk tier and top explanatory factors | `3.83 ms` |
| `GET` | `/api/v1/accounts/{id}/evidence` | Verifiable AML indicators with rule provenance | `115.13 ms` |
| `GET` | `/api/v1/accounts/{id}/timeline` | Transaction activity buckets & anomaly burst windows | `486.07 ms` |
| `GET` | `/api/v1/accounts/{id}/network` | Bounded Cytoscape.js bipartite counterparty graph | `166.03 ms` |
| `GET` | `/api/v1/model-metrics` | Published leak-free model benchmarks | `4.83 ms` |

Interactive Swagger docs: `http://127.0.0.1:8000/docs` (schema snapshot in [`openapi.json`](./openapi.json)).

---

## Quickstart

### 1. Backend Server (Local Development)

```bash
cp .env.example .env
pip install -r requirements-phase3.txt

# Optional: rebuild serving artifacts if raw data is present
python pipelines/build_serving_data.py

# Start the FastAPI server on http://127.0.0.1:8000
python run_server.py
```

### 2. Frontend Workbench (React + Vite)

```bash
cd frontend
npm install
npm run dev
```

Opens on `http://127.0.0.1:5173`. See [`frontend/README.md`](./frontend/README.md) for frontend architecture and scripts.

### 3. Docker Compose (PostgreSQL + FastAPI Production Stack)

```bash
cp .env.example .env   # Set strong POSTGRES_PASSWORD and JWT_SECRET_KEY
docker compose up --build
```

### 4. Run Tests & Benchmarks

```bash
# Run full unit, contract, RBAC, leakage, and E2E test suites
pytest tests/ -v

# Run API latency benchmark suite
python scripts/benchmark_performance.py
```

---

## ML Benchmarks & Scientific Highlights

### Multi-Bank FIH 2026 Engine (`src/fih26_engine/`)
- **`793` engineered zero-leakage signals** across `D1` core banking, `D2A`–`D2E` raw per-bank ledgers, `D3` digital channel telemetry, `D4` lending/deposit legitimacy anchors, `D5` lite parity, and `S5` scam artefacts
- **`380.96M` raw payment legs** linked into a **`46.15M`-transfer** 5-bank directed RRN graph (`UPI + IMPS + NEFT + RTGS`)
- **Non-circular Track-B fraud money trail** (`0.995` ROC-AUC / `0.921` AP fraud-debit detector traced 1-hop & causal 2-hop)
- **Strict leakage controls:** Temporal cutoffs, fold-isolated Empirical-Bayes & graph propagation, PU-safe Stage-2/3 isolation, and automated compliance verification (`src/fih26_engine/tests_leakage_and_compliance.py`)

### FinShield Baseline Benchmarks (RBIH × IIT Delhi 2026)

| Metric | Public Score | Private Score |
| :--- | :---: | :---: |
| **AUC-ROC** | `0.9819` | `0.9813` |
| **F1 Score** | `0.8247` | `0.8151` |
| **Temporal IoU** | `0.2281` | `0.2392` |
| **Red Herring Avoidance (Avg / RH-6)** | — | `0.9343` / **`0.9968`** |

---

## Notes on Large Artifacts

Raw competition datasets (`MULE_X_COMPLETE_DATA/`, `data/`), local feature caches (`features/`), binary model weights (`models/`), virtual environments (`.venv*`), and submission archives (`submissions/`) are excluded via [`.gitignore`](./.gitignore) to keep the repository lightweight and reproducible.
