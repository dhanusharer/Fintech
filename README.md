# MULE-X — Anti-Money Laundering (AML) Mule Intelligence Platform

A deployable full-stack AML investigation workbench and multi-bank machine learning engine for detecting, tracing, and auditing bank mule accounts across heterogeneous payment networks.

> **Repository layout:** The full application and ML engine live inside [`AML-Mule-Detection-main/`](./AML-Mule-Detection-main/).

---

## Key Capabilities

- **Evidence-First FastAPI Backend (`Python`):** Sub-5 ms P50 account dossier lookups, centralized PII masking, verifiable AML evidence ledgers, temporal burst/motif detection, bipartite money-flow & counterparty network graphs, case management with JWT RBAC and audit trails, deterministic decision replay, and Alembic database migrations.
- **Investigator Workbench (`TypeScript / React / Vite`):** Interactive triage queue, 360° account dossiers, Cytoscape network graph workspace, money-flow explorer, transaction timelines, and model intelligence views.
- **Multi-Bank ML & Graph Engine (`Python / DuckDB / LightGBM / XGBoost / CatBoost / PyTorch`):** Leakage-free temporal validation, cross-bank directed payment-rail (`UPI + IMPS + NEFT + RTGS`) graph propagation, Positive-Unlabeled (PU) debiasing, and calibrated ensemble scoring.
- **Automated Verification (`pytest`):** Unit, API contract, leakage-isolation, security/RBAC, and end-to-end test suites.

---

## Code Tour (Where to Start)

| Area | Path | Description |
| :--- | :--- | :--- |
| **Backend API** | [`AML-Mule-Detection-main/src/api/`](./AML-Mule-Detection-main/src/api/) | FastAPI routers (`accounts`, `cases`, `operations`, `auth`, `health`, `monitoring`) |
| **Domain Services** | [`AML-Mule-Detection-main/src/services/`](./AML-Mule-Detection-main/src/services/) | Triage, evidence ledger, money flow, graph intelligence, PII masking, decision replay |
| **Core Config & Security** | [`AML-Mule-Detection-main/src/core/`](./AML-Mule-Detection-main/src/core/) | Pydantic settings, JWT/RBAC auth, database models, structured logging |
| **Frontend App** | [`AML-Mule-Detection-main/frontend/src/`](./AML-Mule-Detection-main/frontend/src/) | React + TypeScript pages, dossier views, and interactive network graph workspace |
| **FIH26 Multi-Bank ML Engine** | [`AML-Mule-Detection-main/src/fih26_engine/`](./AML-Mule-Detection-main/src/fih26_engine/) | Multi-bank feature engineering, directed RRN graph, GNN/GBDT pipelines, leakage guards |
| **Database Migrations** | [`AML-Mule-Detection-main/alembic/`](./AML-Mule-Detection-main/alembic/) | Schema migrations for case management, users, and audit logs |
| **Tests** | [`AML-Mule-Detection-main/tests/`](./AML-Mule-Detection-main/tests/) | Phase 1–3 unit, API contract, RBAC, leakage, and E2E tests |

---

## Quickstart

### 1. Backend (Local Development)

```bash
cd AML-Mule-Detection-main
cp .env.example .env
pip install -r requirements-phase3.txt

# Start the FastAPI server (Swagger UI at http://127.0.0.1:8000/docs)
python run_server.py
```

### 2. Frontend (React + Vite)

```bash
cd AML-Mule-Detection-main/frontend
npm install
npm run dev
```

### 3. Docker Compose (PostgreSQL + FastAPI Production Stack)

```bash
cd AML-Mule-Detection-main
cp .env.example .env   # Set strong POSTGRES_PASSWORD and JWT_SECRET_KEY
docker compose up --build
```

### 4. Run Tests

```bash
cd AML-Mule-Detection-main
pytest tests/ -v
```

---

## Detailed Documentation

See [`AML-Mule-Detection-main/README.md`](./AML-Mule-Detection-main/README.md) and [`AML-Mule-Detection-main/docs/`](./AML-Mule-Detection-main/docs/) for full API endpoint benchmarks, architecture reviews, scientific validation reports, and operations runbooks.
