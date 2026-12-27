# MULE-X — Evidence-First Financial Crime & Mule Account Intelligence Platform

<div align="center">

[![Version](https://img.shields.io/badge/version-3.0.0-1f6feb?style=for-the-badge)](./pyproject.toml)
[![Python](https://img.shields.io/badge/Python-3.11+-3776ab?style=for-the-badge&logo=python&logoColor=white)](./pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](./src/main.py)
[![React](https://img.shields.io/badge/React-19.3-61dafb?style=for-the-badge&logo=react&logoColor=black)](./frontend/package.json)
[![TypeScript](https://img.shields.io/badge/TypeScript-7.0-3178c6?style=for-the-badge&logo=typescript&logoColor=white)](./frontend/package.json)
[![DuckDB](https://img.shields.io/badge/DuckDB-1.1+-fff000?style=for-the-badge&logo=duckdb&logoColor=black)](./requirements-phase3.txt)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169e1?style=for-the-badge&logo=postgresql&logoColor=white)](./docker-compose.yml)

**An evidence-first, observability-aware Anti-Money Laundering (AML) investigation workbench and multi-bank machine learning platform for detecting, tracing, and auditing bank mule accounts across heterogeneous payment networks.**

[System Architecture](#complete-system-architecture) • [API Reference](#api-documentation) • [ML & Graph Engines](#ai-ml-temporal-and-graph-intelligence) • [Quickstart](#local-development-setup) • [Testing & Audits](#testing-auditing-and-validation)

</div>

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Project Objectives](#project-objectives)
4. [Key Features](#key-features)
5. [Complete System Architecture](#complete-system-architecture)
6. [Technology Stack](#technology-stack)
7. [Repository Directory Structure](#repository-directory-structure)
8. [Frontend Architecture](#frontend-architecture)
9. [Backend Architecture](#backend-architecture)
10. [Database Architecture and Relationships](#database-architecture-and-relationships)
11. [API Documentation](#api-documentation)
12. [Authentication, RBAC, Privacy and Security](#authentication-rbac-privacy-and-security)
13. [AI, ML, Temporal and Graph Intelligence](#ai-ml-temporal-and-graph-intelligence)
14. [Data Flow and Processing](#data-flow-and-processing)
15. [Prerequisites](#prerequisites)
16. [Installation Instructions](#installation-instructions)
17. [Local Development Setup](#local-development-setup)
18. [Environment Variables](#environment-variables)
19. [Database Configuration, Migrations and Backups](#database-configuration-migrations-and-backups)
20. [Running the Application](#running-the-application)
21. [API Testing](#api-testing)
22. [Testing, Auditing and Validation](#testing-auditing-and-validation)
23. [Docker and Containerized Deployment](#docker-and-containerized-deployment)
24. [Troubleshooting](#troubleshooting)
25. [Known Limitations and Epistemic Boundaries](#known-limitations-and-epistemic-boundaries)
26. [Future Improvements](#future-improvements)
27. [Contribution Guidelines and Git Workflow](#contribution-guidelines-and-git-workflow)
28. [License and Acknowledgements](#license-and-acknowledgements)

---

## Project Overview

**MULE-X** (`v3.0.0`) is a full-stack financial crime investigation platform engineered for **RBIH × IIT Delhi NFPC Phase 2** and **FIH 2026 Multi-Bank** anti-money laundering workloads. Rather than surfacing opaque risk scores, MULE-X couples leakage-audited machine learning models with verifiable rule evidence, counterparty visibility boundaries, causal money-flow reconstruction, deterministic verification workflows, and tamper-evident case governance.

The repository integrates **three production and research layers** in a single codebase:

1. **Evidence-First FastAPI Backend (`src/`):** Serves indexed account triage (`AccountStore`), streaming PyArrow transaction lookups (`TransactionReader`), DuckDB-backed multi-hop graph intelligence and causal money-flow tracing, uncertainty-aware counterparty resolution, deterministic verification actions, dual-dimension sensitivity simulations, cryptographic decision replay, JWT/Argon2 RBAC, hash-chained audit trails, and Prometheus observability (`/metrics`).
2. **Enterprise Investigator Workbench (`frontend/`):** A React 19 + TypeScript + Vite 8 operational UI featuring paginated triage queues, 360° account dossiers, Cytoscape.js interactive network graphs, money-flow explorers, transaction ledgers, persistent case management, live operational monitoring, and a confidentiality firewall that translates internal tiers into operational statuses without exposing sealed ML metrics to frontline investigators.
3. **Multi-Modal ML, Temporal and Multi-Bank Research Engines (`src/ml/`, `src/fih26_engine/`, `src/research_engine/`, `scripts/`):** Houses the production 128-feature leakage-free GBDT ensemble (`v7_GBDT_Ensemble`), the PyTorch Hierarchical Temporal Transformer and GBDT+Transformer Meta-Fusion pipeline, the 6-rule Temporal Motif Engine, the 5-bank FIH 2026 (`D1`–`D5` + `S5`) RRN graph and GNN/GBDT pipelines (`v3`–`v6`), and the Protocol A/B nested cross-validation research framework.

### Implementation Status Matrix

| Subsystem | Status | Verified Source Paths | Notes |
| :--- | :---: | :--- | :--- |
| **FastAPI v3 Backend & 40+ REST Endpoints** | Implemented | [`src/main.py`](./src/main.py), [`src/api/v1/`](./src/api/v1/) | 15 routers, SlowAPI rate limiting, Prometheus `/metrics`, OpenAPI snapshot |
| **JWT HS256 + Argon2 Auth, 3-Tier RBAC & Hash-Chained Audit** | Implemented | [`src/core/auth.py`](./src/core/auth.py), [`src/core/audit.py`](./src/core/audit.py) | `INVESTIGATOR`, `SUPERVISOR`, `ADMIN`; SHA-256 `audit_events` chain |
| **Relational Case DB (10 Tables) & Alembic Migrations** | Implemented | [`src/db/models.py`](./src/db/models.py), [`alembic/versions/0001_phase3_initial.py`](./alembic/versions/0001_phase3_initial.py) | PostgreSQL 16 in Docker/prod; SQLite WAL auto-fallback in dev |
| **DuckDB Graph Index, Graph Intelligence & Money Flow** | Implemented | [`src/ml/graph/edge_index_builder.py`](./src/ml/graph/edge_index_builder.py), [`src/services/graph_intelligence.py`](./src/services/graph_intelligence.py), [`src/services/money_flow.py`](./src/services/money_flow.py) | `5,608,271` edges indexed across `397.88M` transactions (`data/graph_v1/`) |
| **5 Strategic Differentiator Pillars (Evidence, Observability, Sensitivity, Verification, Replay)** | Implemented | [`src/services/evidence_ledger.py`](./src/services/evidence_ledger.py), [`observability.py`](./src/services/observability.py), [`sensitivity.py`](./src/services/sensitivity.py), [`verification.py`](./src/services/verification.py), [`replay.py`](./src/services/replay.py) | RFC-8785 canonical JSON, SHA-256 artifact/input/output verification |
| **React 19 + TypeScript Investigator Workbench** | Implemented | [`frontend/src/`](./frontend/src/) | Lazy routes, Cytoscape.js canvas, confidentiality layer, PDF/CSV exports |
| **Production 128-Feature GBDT Ensemble (`v7_GBDT_Ensemble`)** | Implemented | [`scripts/retrain_leakage_free_ensemble.py`](./scripts/retrain_leakage_free_ensemble.py), [`output/metrics.json`](./output/metrics.json) | Model binaries (`models/*.pkl`) and raw `data/` are `.gitignore`d |
| **Temporal Motif Engine & Hierarchical Temporal Transformer** | Implemented | [`src/ml/motifs/`](./src/ml/motifs/), [`src/ml/temporal/`](./src/ml/temporal/) | PyTorch training runs in isolated `.venv-phase2b` environment |
| **FIH 2026 Multi-Bank Engine & Research Validation Suite** | Implemented (Offline/Research) | [`src/fih26_engine/`](./src/fih26_engine/), [`src/research_engine/`](./src/research_engine/), [`audit/`](./audit/) | Requires offline competition datasets (`MULE_X_COMPLETE_DATA/`, `data/`) |
| **Model Drift Observatory (PSI / KS / JSD)** | Implemented | [`src/services/monitoring.py`](./src/services/monitoring.py), [`src/api/v1/monitoring.py`](./src/api/v1/monitoring.py) | Batch cohort baseline (`opening<=2023` vs `opening>=2024`); REST polling |
| **External Untouched Labeled Holdout & Double-Blind CAMS Trial** | Partially Implemented / Pending | [`docs/final_scientific_validation_report.md`](./docs/final_scientific_validation_report.md) | Internal 5-fold customer-grouped OOF verified; external post-cutoff labels pending |
| **Live Core Banking (CBS) / Streaming WebSocket Integration** | Not Implemented (Planned) | [`src/api/v1/operations.py`](./src/api/v1/operations.py) | Uses batch Parquet/DuckDB analytical backend + 15s REST polling |
| **CI/CD Automation Workflows (`.github/workflows/`)** | Not Implemented | — | Manual local test/lint/build commands; no GitHub Actions pipeline yet |

---

## Problem Statement

Detecting mule accounts in modern high-velocity payment networks (`UPI`, `IMPS`, `NEFT`, `RTGS`, `ATM`) suffers from five systemic engineering and governance failures in conventional AML systems:

1. **Post-Outcome Target Leakage:** Naive pipelines ingest post-detection enforcement signals (such as `freeze_date`, `account_status == "frozen"`, or ungrouped multi-account customer splits), inflating offline ROC-AUC while failing in pre-detection deployment.
2. **Opaque Black-Box Alerting:** Investigators receive an unexplained probability score without rule-level transaction provenance, counterparty visibility denominators, or actionable next verification steps.
3. **Single-Institution Network Blindspots:** Off-us counterparties (`CP_*`) terminate visibility at the bank boundary, yet standard graph tools silently conflate unobserved endpoints with clean destinations or invent synthetic links.
4. **Non-Reproducible Decisions & Fragile Audit Trails:** Point-in-time risk assessments cannot be bit-identically reconstructed months later during FIU-IND / PMLA regulatory audits if feature matrices, policies, or model artifacts drift.
5. **Cross-Bank Heterogeneity & Temporal Asymmetry:** Across multi-bank ecosystems, timestamp precision varies (second, minute, date-only), digital telemetry coverage is uneven, and naive global models leak across shared identity clusters (`PAN`, `Aadhaar`, mobile numbers).

---

## Project Objectives

- **Zero-Leakage Scientific Rigor:** Enforce customer-grouped / identity-cluster cross-validation (`StratifiedGroupKFold`), strict observation cutoffs (`2025-06-30T23:59:59Z`), removal of post-flag freeze columns, and cryptographic SHA-256 verification of all 11 protected serving and model artifacts.
- **Evidence-First Investigation Workflows:** Pair every prioritized account with typed assertions separating observed facts, derived behavioral indicators, model inferences, and explicit data gaps.
- **Bounded, Sub-Second Analytical Serving:** Deliver sub-10 ms warm P50 dossier/triage lookups over `160,153` accounts and bounded `k`-hop graph/money-flow queries over `397.88M` indexed transactions on commodity hardware.
- **Tamper-Evident Case Governance:** Persist cases, append-only investigator notes, verification tasks, decision replay snapshots, and SHA-256 hash-chained audit logs under 3-tier JWT RBAC.
- **Privacy & Confidentiality by Design:** Enforce centralized PII redaction (names, phones, addresses, PANs, IPs, GPS coordinates), CSV formula injection defense (CWE-1236), and an operational confidentiality layer in the frontend workbench.

---

## Key Features

### Operational Workbench and Case Governance
- **Prioritized Triage & Operations Console:** Paginated, filterable account triage (`/api/v1/accounts`), multi-dimensional deterministic prioritization (`/api/v1/investigations/queue` using `P1_IMMEDIATE`–`P4_ROUTINE`), and zero-score operational overview (`/api/v1/operations/overview`).
- **Persistent Case Lifecycle State Machine:** Full CRUD and transition enforcement (`NEW -> UNDER_REVIEW / VERIFICATION_REQUIRED -> ESCALATED -> CLOSED -> REOPENED`) with mandatory disposition codes (`FIU_IND_STR_RECOMMENDED`, `ENHANCED_MONITORING`, `FALSE_POSITIVE`, `CLEARED`, `UNRESOLVED_DATA_GAP`), append-only investigator notes, and verification task checklists.
- **Tamper-Evident Hash-Chained Audit Trail:** Every login, authorization denial, case state transition, note creation, manual entity verification, and drift alert acknowledgement appends a sequenced SHA-256 record (`audit_events`) verifiable end-to-end via `verify_audit_chain()`.
- **Masked Dossier Exports:** Client-side PDF dossier generation (`jspdf` + `html2canvas`) and RFC-4180 CSV export with CWE-1236 formula-injection neutralization.

### Five Strategic Differentiator Pillars
1. **Evidence Assertion Ledger (`/evidence-manifest`):** Separates `OBSERVED_FACT`, `DERIVED_INDICATOR`, `MODEL_INFERENCE`, and `DATA_GAP` assertions with explicit provenance and conflict surfacing (`EvidenceConflictItem`).
2. **Relationship & Field Observability Profile (`/observability`):** Quantifies internal vs. domestic external vs. foreign vs. unresolved counterparty ratios with exact denominators so investigators never mistake missing visibility for absence of risk.
3. **Dual-Dimension Visibility Sensitivity Lab (`/sensitivity-runs`):** Runs seeded controlled edge masking (`5%`, `10%`, `20%`, `40%`, random & degree-biased) in either `STRUCTURAL_NETWORK_ONLY` mode (`rescore_ml=False`, default) or live GBDT feature-perturbation re-scoring mode (`rescore_ml=True`), persisted in `sensitivity_runs`.
4. **Deterministic Next Verification Engine (`/verification-actions`):** Maps detected data gaps (`GAP_UNRESOLVED_ACCOUNT_ENDPOINTS`, `UNKNOWN_EXTERNAL_DOWNSTREAM_FLOWS`, `FACT_MOBILE_UPDATE_RECENCY`, candidate burst windows) to concrete banking checks (CBS Master Ledger, I4C/1930 Cybercrime Portal, C-KYC, Branch Biometric Logs) with owner roles and permissions.
5. **Cryptographic Decision Replay (`/replay-manifest`, `/cases/{case_id}/replay-verify`):** Captures RFC-8785 canonical JSON fingerprints (`input_features_hash`, model/dataset SHA-256 digests, policy version, git commit hash) and verifies point-in-time decision reproducibility against the live environment.

### Graph, Temporal and Money-Flow Intelligence
- **Multi-Hop Graph Intelligence (`/graph-intelligence`, `/graph/shared-clusters/{id}`):** DuckDB BFS extraction (1–3 hops, bounded up to 400 nodes) combined with NetworkX centrality, Louvain community detection, HHI concentration, round-trip cycle detection, and cross-account shared counterparty clustering.
- **Causal Money Flow Tracing (`/money-flows`):** Reconstructs 1–3 hop chronologically ordered inbound/outbound transaction chains within configurable time windows (`1`–`720` hours) with fungibility-aware attribution classification and gross/negative reconciliation.
- **Counterparty Identity Resolution (`/counterparties/resolution`, `/entities/{id}/verify-link`):** Classifies counterparties across a 5-class uncertainty-preserving taxonomy (`VERIFIED_INTERNAL_ACCOUNT`, `DOMESTIC_EXTERNAL_COUNTERPARTY`, `FOREIGN_COUNTERPARTY`, `UNRESOLVED_INTERNAL_LOOKING`, `UNKNOWN_ENDPOINT`) with persistent human verification overrides.
- **Temporal Motif Engine (`/motifs`, `/motif-summary`):** Detects 6 deterministic transaction motifs (`FAN_IN`, `FAN_OUT`, `RAPID_INFLOW_OUTFLOW`, `BURST_ACTIVITY`, `DORMANT_TO_ACTIVE`, `REPEATED_AMOUNT_PATTERN`) grouped into bounded episodes with explicit left-censoring and negative-posting isolation.

---

## Complete System Architecture

```mermaid
flowchart TB
    subgraph Client["Investigator Workbench Frontend (React 19 + TypeScript + Vite 8)"]
        UI_Pages["Pages: Overview, Accounts, Dossier, Graph, MoneyFlow, Transactions, Timeline, Cases, Monitoring, Model Intelligence"]
        UI_State["State & Data: TanStack Query v5 + Zustand (auth, triage, workspace)"]
        UI_Sec["Confidentiality Layer & Exports (PII Masking, CSV CWE-1236, jsPDF, Cytoscape.js)"]
        UI_Pages --> UI_State
        UI_Pages --> UI_Sec
    end

    subgraph API["FastAPI Backend Application (src/main.py — v3.0.0)"]
        MW["Middleware: CORS Policy Guard, Request ID/Timer, SlowAPI Rate Limiter, Prometheus /metrics"]
        Auth["Auth & RBAC: PyJWT HS256 + Argon2 (INVESTIGATOR / SUPERVISOR / ADMIN)"]
        Routers["15 API Routers (/health/*, /metrics, /api/v1/*)"]
        MW --> Auth --> Routers
    end

    subgraph Services["Domain Services Layer (src/services/)"]
        S_Triage["Triage, Prioritization & Investigation Package"]
        S_Pillars["Evidence Ledger, Observability, Verification, Sensitivity, Decision Replay"]
        S_Graph["Graph Intelligence (NetworkX), Money Flow Tracing & Entity Resolution"]
        S_Case["Case Management State Machine & SHA-256 Audit Chain"]
        S_Mon["Temporal Motifs, Timeline Localizer & Drift Observatory (PSI/KS/JSD)"]
    end

    subgraph Storage["Analytical & Persistent Data Tier"]
        MemStore["AccountStore (In-Memory Pandas Index + LRU Cache)"]
        ParquetTx["TransactionReader (PyArrow Filter Pushdown + 256-LRU)"]
        DuckGraph["DuckDB Graph Index (data/graph_v1/: 5.61M edges, 140.9K counterparties)"]
        RelDB["Relational DB (SQLAlchemy 2.x + Alembic: PostgreSQL 16 / SQLite WAL — 10 Tables)"]
        PolicyCfg["Versioned YAML/JSON Policies (configs/) & Frozen Models (models/)"]
    end

    subgraph OfflineML["Offline ML, Temporal & Multi-Bank Research Engines"]
        GBDT["Serving Core Trainer (128 Leakage-Free GBDT: LGB/XGB/CB)"]
        Trans["Hierarchical Temporal Transformer & Meta-Fusion (src/ml/temporal/)"]
        FIH["FIH 2026 5-Bank Engine (src/fih26_engine/: RRN Graph, Track-B, GNN, PU)"]
        Res["Research Engine (src/research_engine/: 16 Feature Mods, Nested CV, Protocol A/B)"]
    end

    UI_State -- "HTTPS / REST + Bearer JWT (/api/v1/*, /health/*)" --> MW
    Routers --> S_Triage
    Routers --> S_Pillars
    Routers --> S_Graph
    Routers --> S_Case
    Routers --> S_Mon

    S_Triage --> MemStore
    S_Triage --> PolicyCfg
    S_Pillars --> MemStore
    S_Pillars --> ParquetTx
    S_Pillars --> PolicyCfg
    S_Pillars --> RelDB
    S_Graph --> DuckGraph
    S_Graph --> RelDB
    S_Case --> RelDB
    S_Mon --> ParquetTx
    S_Mon --> RelDB

    GBDT -. "Generates serving predictions & model_registry.json" .-> PolicyCfg
    GBDT -. "Populates data/serving/*.parquet" .-> MemStore
    Trans -. "Exports OOF benchmarks (output/evaluation_v2/)" .-> S_Mon
    FIH -. "Offline multi-bank feature/audit reports" .-> Routers
    Res -. "Scientific validation & ablation audits" .-> PolicyCfg
```

---

## Technology Stack

### Backend & Data Engineering (`pyproject.toml` & `requirements-phase3.txt`)

| Category | Technology | Version / Constraint | Role in MULE-X |
| :--- | :--- | :--- | :--- |
| **Runtime** | Python | `>=3.11` (verified on `3.11.x`) | Core backend, data pipelines, and ML scripts |
| **Web Framework** | FastAPI + Uvicorn (`standard`) | `>=0.115.0` / `>=0.30.0` | Async ASGI REST API, OpenAPI 3.1 schema, lifespan management |
| **Validation & Settings** | Pydantic v2 + `pydantic-settings` | `>=2.10.0` / `>=2.6.0` | Typed API contracts (`src/schemas/`) & `.env` configuration |
| **Relational ORM & Migrations** | SQLAlchemy 2.x + Alembic + `psycopg[binary]` | `>=2.0.35` / `>=1.14.0` / `>=3.2.0` | 10 persistent case/audit/monitoring tables (PostgreSQL 16 / SQLite WAL) |
| **Analytical & Graph Query** | DuckDB + PyArrow + Pandas + NumPy | `>=1.1.0` / `>=16.0.0` / `>=1.5.3` / `>=1.23.5` | Out-of-core Parquet scans across 397.88M txns & 5.61M graph edges |
| **Graph Analytics** | NetworkX | `>=3.4.0` | Ego-graph centrality, Louvain communities, cycle detection |
| **Security & Governance** | PyJWT + `pwdlib[argon2]` + SlowAPI | `>=2.9.0` / `>=0.2.1` / `>=0.1.9` | HS256 JWT tokens, Argon2 password hashing, per-IP rate limiting |
| **Telemetry & Reporting** | `prometheus-client` + ReportLab + PyYAML | `>=0.20.0` / `>=4.2.0` / `>=6.0.1` | `/metrics` counters/histograms, PDF exports, YAML risk/motif policies |
| **Machine Learning (Serving)** | LightGBM / XGBoost / CatBoost / Scikit-learn / SciPy | `4.3.0` / `1.7.6`* / `1.2.5` / `>=1.1.3` / `>=1.10.1` | 128-feature GBDT ensemble, live sensitivity rescoring, PSI/KS/JSD drift |
| **Deep Learning (Isolated Env)** | PyTorch (isolated `.venv-phase2b`) | Isolated per runbook | Phase 2B Hierarchical Temporal Transformer & FIH26 GNN scripts |

> \* **Dependency Note:** `requirements-phase3.txt` and `pyproject.toml` pin `xgboost==1.7.6` for the Phase 3 backend runtime, whereas the legacy root `Requirements.txt` pins `xgboost==2.0.3`, `scikit-learn==1.4.2`, `shap==0.45.0`, `fastparquet==2024.2.0`, and `matplotlib==3.8.4`. Always use `requirements-phase3.txt` for running the FastAPI backend.

### Frontend (`frontend/package.json`)

| Category | Technology | Version | Role in MULE-X |
| :--- | :--- | :--- | :--- |
| **UI Core** | React + React DOM + TypeScript | `^19.3.1` / `~7.0.2` | Component architecture & strict typing (`src/types/api.d.ts`) |
| **Build & Bundler** | Vite + `@vitejs/plugin-react` | `^8.3.6` / `^6.1.2` | Dev server (`:5173`), `/api` + `/health` proxy, manual vendor chunking |
| **Styling & Icons** | Tailwind CSS + PostCSS + Lucide React | `^3.4.19` / `^1.78.0` | Utility-first layout, `clsx`, `tailwind-merge` |
| **Routing & State** | React Router DOM + TanStack React Query + Zustand | `^7.18.6` / `^5.108.4` / `^5.1.0` | Lazy route splitting, server-state caching, auth/triage/workspace stores |
| **HTTP Client** | Axios | `^1.21.1` | Shared `/api/v1` instance with automatic `Bearer` JWT injection |
| **Visualization & Exports** | Cytoscape.js + Recharts + jsPDF + html2canvas | `^3.35.0` / `^3.11.0` / `^4.2.1` / `^1.4.1` | Interactive bipartite & multi-hop graphs, timelines, masked PDF dossiers |
| **Testing & Linting** | Vitest + Testing Library + jsdom + Playwright + Oxlint | `^5.1.1` / `^16.3.3` / `^1.65.1` / `^1.90.0` | Unit/component tests, headless Chromium E2E, fast linting |

### Infrastructure & Containerization
- **Docker:** `python:3.11-slim` backend image ([`Dockerfile`](./Dockerfile))
- **Docker Compose:** `postgres:16-alpine` + `mulex-backend` with `pg_isready` healthcheck and automatic `alembic upgrade head` on startup ([`docker-compose.yml`](./docker-compose.yml))

---

## Repository Directory Structure

```text
Fintech/
├── alembic/                              # Alembic schema migration scripts
│   ├── env.py                            # Dynamic SQLAlchemy URL resolution from Settings
│   └── versions/
│       └── 0001_phase3_initial.py        # Initial 10-table Phase 3 relational schema
├── audit/                                # Independent scientific audit manifest & verification script
├── configs/                              # Versioned YAML/JSON rule & policy definitions
│   ├── feature_lineage_manifest_v1.json  # Feature lineage & provenance registry
│   ├── motif_rules_v1.yaml               # 6 temporal motif rules & episode grouping specs
│   ├── prioritization_policy_v1.yaml     # Deterministic P1–P4 queue policy
│   └── risk_policy.yaml                  # Risk tier cutoffs (0.85/0.68/0.40) & 5 AML rule configs
├── docs/                                 # 60+ architecture reviews, audit reports, benchmarks & runbooks
├── experiments/                          # Meta-model stacking experiments
├── feature_builders/                     # Legacy modular feature engineering scripts (NFPC)
├── frontend/                             # React 19 + TypeScript + Vite 8 Investigator Workbench
│   ├── scripts/run_browser_e2e.cjs       # 18-step Playwright headless Chrome E2E suite
│   ├── src/
│   │   ├── api/client.ts                 # Axios client + Bearer JWT interceptor
│   │   ├── app/query-client.ts           # TanStack Query client configuration
│   │   ├── components/                   # Common, dossier tabs (18), graph canvas (3), layout (2)
│   │   ├── pages/                        # 19 page components (12 active routes + legacy pages)
│   │   ├── services/operationsApi.ts     # Read-only operations endpoint client
│   │   ├── stores/                       # Zustand stores: auth-store, triage-store, workspace-store
│   │   ├── tests/                        # 7 Vitest unit/UI test suites
│   │   ├── types/                        # OpenAPI-generated api.d.ts, domain & phase3 types
│   │   └── utils/                        # confidentiality.ts, exportCsv.ts, exportPdf.ts, formatters.ts
│   ├── package.json
│   └── vite.config.ts
├── output/                               # Committed lightweight metrics & XAI summaries (large artifacts gitignored)
├── pipelines/
│   └── build_serving_data.py             # [LEGACY/DEPRECATED FOR SCORING] See safety warning below
├── reports/                              # Scientific audit, remediation (R0/R1), Protocol B & FIH26 sprint reports
├── scripts/                              # 30+ operational, indexing, training, benchmark & backup CLI scripts
│   ├── backup_phase3_db.py               # Atomic SQLite WAL / PostgreSQL pg_dump backup utility
│   ├── benchmark_performance.py          # API endpoint latency benchmark harness
│   ├── build_phase3_graph_index.py       # DuckDB out-of-core graph index builder (data/graph_v1/)
│   ├── compute_phase3_drift_baseline.py  # PSI/KS/JSD drift baseline & alert generator
│   ├── retrain_leakage_free_ensemble.py  # Canonical 128-feature leakage-free GBDT trainer
│   └── run_phase3_model_eval.py          # Unified 96,091-account GBDT/Transformer/Meta-Fusion benchmark
├── src/                                  # Main Python backend & ML package
│   ├── api/
│   │   ├── health.py                     # /health, /health/live, /health/ready
│   │   └── v1/                           # 14 versioned routers (accounts, auth, cases, entities, evidence,
│   │                                     # flows, graph, investigations, metrics, monitoring, network,
│   │                                     # operations, risk, timeline) + aggregator router.py
│   ├── core/                             # config.py, auth.py, audit.py, security.py, risk_policy.py,
│   │                                     # rate_limit.py, telemetry.py, exceptions.py, logging.py
│   ├── data/                             # store.py (AccountStore), transactions.py (TransactionReader)
│   ├── db/                               # models.py (10 ORM tables), session.py (PG/SQLite WAL engine)
│   ├── fih26_engine/                     # Multi-bank FIH 2026 ML/Graph/GNN pipelines (v3–v6, compliance tests)
│   ├── ml/                               # evaluation/, graph/, motifs/, temporal/ (PyTorch Transformer)
│   ├── research_engine/                  # 16 feature modules (mod_a–mod_p), nested_v3, protocol_b, r4
│   ├── schemas/                          # 19 Pydantic v2 request/response schema modules
│   ├── services/                         # 19 domain service implementations
│   └── main.py                           # FastAPI create_app() factory, lifespan, middleware & handlers
├── tests/                                # 40 pytest suites (Phase 1–3 unit, RBAC, API contracts, E2E, research)
├── .env.example                          # Environment variables template
├── Dockerfile                            # Production backend container (python:3.11-slim)
├── docker-compose.yml                    # PostgreSQL 16 + FastAPI multi-container stack
├── openapi.json                          # Frozen OpenAPI 3.1 API specification snapshot
├── pyproject.toml                        # Project metadata (mule-x v3.0.0) & pytest config
├── requirements-phase3.txt               # Unified Phase 3 runtime dependencies (recommended)
├── Requirements.txt                      # Legacy ML pipeline dependencies
├── run_server.py                         # Uvicorn server entrypoint
├── pipeline.py                           # [LEGACY/DEPRECATED] Original competition pipeline
└── train_model.py                        # [LEGACY/DEPRECATED] Original ungrouped trainer
```

---

## Frontend Architecture

The investigator frontend ([`frontend/src/`](./frontend/src/)) is a single-page React 19 application engineered for low-latency case inspection and strict information-governance separation.

### Routing and Lazy Code Splitting (`frontend/src/App.tsx`)

All routes use `React.lazy` + `Suspense`, and [`frontend/vite.config.ts`](./frontend/vite.config.ts) splits heavy visualization bundles into dedicated chunks (`vendor-charts` for Recharts, `vendor-graph` for Cytoscape.js, `vendor-pdf` for jsPDF/html2canvas).

| Route | Component | Purpose |
| :--- | :--- | :--- |
| `/overview` | `OverviewPage` | Executive operational metrics, channel/state breakdown, workflow counts, priority accounts |
| `/accounts` | `MuleAccountsPage` | Paginated account triage queue with search, tier filters, and status badges |
| `/accounts/:id` | `AccountDossierViewPage` | 360° account dossier with Evidence Ledger, Observability, Motifs, Verification, Sensitivity, Replay |
| `/graph`, `/graph/:id` | `NetworkGraphPage` | Interactive Cytoscape.js multi-hop network workspace with minimap & entity inspector |
| `/money-flow`, `/money-flow/:id` | `MoneyFlowPage` | Chronological 1–3 hop inbound/outbound money-flow path tracer & reconciliation totals |
| `/transactions` | `TransactionsPage` | Exact `source -> destination` transaction explorer with channel, type, date & amount filters |
| `/investigations` | `InvestigationsPage` | Multi-dimensional prioritized investigation queue (`P1_IMMEDIATE`–`P4_ROUTINE`) |
| `/timeline`, `/timeline/:id` | `EvidenceTimelinePage` | Daily/weekly inflow-outflow charts, candidate anomaly burst windows, temporal motif episodes |
| `/monitoring` | `LiveMonitoringPage` | Platform health, graph index ingestion status, REST polling (15s), audit & alert feed |
| `/cases`, `/cases/:caseId` | `CasesWorkspacePage` | Persistent RBAC case management, append-only notes, verification task checklist, replay verify |
| `/model-intelligence` | `ModelIntelligencePage` | Architecture stages, feature contribution shares, 5-fold leakage audit, SHA-256 artifact ledger |
| `/login` | `LoginPage` | JWT investigator/supervisor/admin authentication |

> **Legacy Route Redirects:** `/dashboard -> /overview`, `/triage -> /accounts`, `/observatory -> /monitoring`, `/models -> /model-intelligence`, and `/audit -> /monitoring` prevent direct navigation to legacy pages that exposed unsealed evaluation metrics.

### State Management & Confidentiality Firewall
- **Server State:** `@tanstack/react-query` (`src/app/query-client.ts`) manages request caching, cancellation (`AbortSignal`), and background polling.
- **Client Stores (`src/stores/`):**
  - `auth-store.ts`: Persists JWT (`mulex_auth_token`) and `AuthUser` profile in `localStorage`; consumed by Axios request interceptor in `src/api/client.ts`.
  - `triage-store.ts`: Manages search queries, risk tier filters, pagination, dark/light theme toggle, and 5-item recent account history.
  - `workspace-store.ts`: Tracks active account selection, state filters, sidebar collapse, reduced-motion preference, and transient toast notifications.
- **Confidentiality Firewall (`src/utils/confidentiality.ts`):** Maps internal model tiers into human operational statuses (`Investigation required`, `Flagged for review`, `Evidence identified`, `Routine monitoring`), strips regex-matched legacy numeric score suffixes (`GBDT=...`, `score=...`, `confidence=...`), preserves observed timestamp precision without inventing times, and pairs with `/api/v1/operations/*` so frontline investigators never confuse statistical scores with confirmed legal findings.
- **Export Security (`src/utils/exportCsv.ts`, `src/utils/exportPdf.ts`):** All CSV cells starting with `=`, `+`, `-`, `@`, `\t`, or `\r` are prefixed with a single quote (`'`) to prevent spreadsheet formula injection (CWE-1236). PDF dossiers render masked PII only.

---

## Backend Architecture

The FastAPI backend is assembled in [`src/main.py`](./src/main.py) via `create_app()` and launched by [`run_server.py`](./run_server.py).

### Startup Lifespan & Middleware Pipeline
1. **Startup Lifespan (`lifespan`):**
   - Runs `settings.validate_production_security()` (fails closed in `production` if `JWT_SECRET_KEY` is default or `< 32` characters).
   - Calls `init_db()` to initialize the SQLAlchemy engine and tables idempotently alongside Alembic migrations.
   - Calls `seed_default_dev_users(db)` to bootstrap local demo accounts only when `ENVIRONMENT != "production"`, `BOOTSTRAP_DEV_USERS=true`, and the `users` table is empty.
   - Calls `account_store.load()` to index `data/serving/account_dimension.parquet` and `account_predictions.parquet` into pre-sorted memory (logs a warning rather than crashing if serving parquets are absent, reporting `status: "degraded"` on `/health/ready`).
2. **HTTP Middleware Stack:**
   - `SlowAPIMiddleware`: Enforces per-IP rate limits (`RATE_LIMIT_HEAVY_PER_MINUTE`, default `60/minute`) on compute-heavy graph, money-flow, and investigation-package endpoints, returning HTTP `429`.
   - `CORSMiddleware`: Enforces `effective_cors_config()`, mathematically guaranteeing wildcard `*` is never paired with `allow_credentials=True`.
   - `request_timer_middleware`: Injects `X-Request-ID` and `X-Process-Time-Ms` headers, records Prometheus `mulex_http_requests_total` and `mulex_http_request_duration_ms`, and emits structured logs.
3. **Production Hardening:** When `ENVIRONMENT=production`, Swagger (`/docs`), ReDoc (`/redoc`), and `/openapi.json` are automatically disabled, `DATABASE_URL` is mandatory, and `AUTH_ENFORCE_READ_ENDPOINTS` defaults to `true`.
4. **Domain Exception Handlers:** Maps `AccountNotFoundError` -> `404`, `InvalidQueryError` -> `400`, `DatasetUnavailableError` -> `503`, and `MuleXError` -> `500`, passing all messages through `sanitize_error_message()` to strip host filesystem paths.

### Case Lifecycle State Machine (`src/services/case_management.py`)

```mermaid
stateDiagram-v2
    [*] --> NEW: POST /api/v1/cases
    NEW --> UNDER_REVIEW
    NEW --> VERIFICATION_REQUIRED
    NEW --> CLOSED

    UNDER_REVIEW --> VERIFICATION_REQUIRED
    UNDER_REVIEW --> ESCALATED
    UNDER_REVIEW --> CLOSED

    VERIFICATION_REQUIRED --> UNDER_REVIEW
    VERIFICATION_REQUIRED --> ESCALATED
    VERIFICATION_REQUIRED --> CLOSED

    ESCALATED --> CLOSED: Supervisor / Admin Decision
    CLOSED --> REOPENED: Reopen with Justification
    REOPENED --> UNDER_REVIEW
    REOPENED --> VERIFICATION_REQUIRED
    REOPENED --> ESCALATED
    REOPENED --> CLOSED
```

### Analytical Storage & Latency Optimizations
- **`AccountStore` (`src/data/store.py`):** Merges account dimension and prediction parquets at startup, pre-sorts descending by `model_score`, builds an `O(1)` `account_id -> row_idx` hash map, converts paginated slices via vectorized `to_dict(orient="records")`, and caches up to 128 paginated queries in an `OrderedDict` LRU cache.
- **`TransactionReader` (`src/data/transactions.py`):** Lazily opens a PyArrow multi-file dataset over `data/transactions/batch-*/*.parquet`, pushes `account_id` and date predicates down to Parquet row groups, projects only 8 required columns, preserves original signed amounts (classifying negative postings via `classify_negative_transaction()`), and retains a 256-entry LRU cache.
- **DuckDB Pre-Aggregated Graph Index (`data/graph_v1/`):** Built out-of-core across all 396 transaction partitions (`397,875,323` transactions scanned in `507s` -> `5,608,271` directed edges and `140,956` counterparties, `239.41 MB`), powering sub-second multi-hop BFS graph queries and causal flow traces without scanning raw transactions per request.

---

## Database Architecture and Relationships

Persistent case, user, audit, replay, entity verification, sensitivity, model registry, and drift monitoring state is managed via **SQLAlchemy 2.x** ([`src/db/models.py`](./src/db/models.py), [`src/db/session.py`](./src/db/session.py)) and versioned with **Alembic** ([`alembic/versions/0001_phase3_initial.py`](./alembic/versions/0001_phase3_initial.py)).

- **Production Database:** PostgreSQL 16 via `psycopg[binary]` (`pool_size=10`, `max_overflow=20`, `pool_pre_ping=True`).
- **Local Development Fallback:** SQLite (`data/db/mulex.db`) configured automatically with `PRAGMA journal_mode=WAL;`, `PRAGMA synchronous=NORMAL;`, `PRAGMA foreign_keys=ON;`, and `PRAGMA busy_timeout=5000;`.

```mermaid
erDiagram
    users ||--o{ cases : "created_by / assigned_to"
    users ||--o{ case_notes : "authored_by"
    users ||--o{ case_verification_tasks : "updated_by"
    users ||--o{ entity_verification_links : "verified_by"
    cases ||--o{ case_notes : "has_append_only"
    cases ||--o{ case_verification_tasks : "tracks_actions"
    cases ||--o{ decision_replay_snapshots : "captures_replay"

    users {
        string user_id PK
        string username UK
        string full_name
        string password_hash
        string role
        string department
        boolean is_active
        datetime created_at
    }

    cases {
        string case_id PK
        string account_id
        string case_status
        string disposition
        string priority_tier
        string assigned_to FK
        string created_by FK
        string policy_version
        string model_version
        float risk_score_snapshot
        text summary
        datetime created_at
        datetime updated_at
    }

    case_notes {
        string note_id PK
        string case_id FK
        string author_id FK
        string author_username
        string author_role
        string note_type
        text content
        text evidence_refs_json
        boolean is_internal_only
        datetime created_at
    }

    case_verification_tasks {
        string task_id PK
        string case_id FK
        string action_id
        string action_type
        string owner_role
        string priority
        string status
        text resolution_note
        string updated_by FK
        datetime updated_at
    }

    decision_replay_snapshots {
        string snapshot_id PK
        string case_id FK
        string account_id
        string created_by
        string model_version
        text model_artifact_hashes_json
        string input_features_hash
        string dataset_snapshot_id
        string temporal_cutoff
        string preprocessing_version
        string policy_version
        text evidence_manifest_json
        text actions_snapshot_json
        text final_decision_json
        text runtime_env_json
        datetime created_at
    }

    entity_verification_links {
        string link_id PK
        string account_id
        string counterparty_id
        string resolved_classification
        string verification_status
        text justification
        string verified_by FK
        datetime created_at
    }

    audit_events {
        string event_id PK
        int seq_no UK
        string actor_id
        string actor_role
        string action
        string resource_type
        string resource_id
        text previous_state_json
        text new_state_json
        text auth_context_json
        text supporting_refs_json
        string prev_event_hash
        string event_hash UK
        datetime created_at
    }

    sensitivity_runs {
        string run_id PK
        string account_id
        string strategy
        float mask_rate
        int seed
        boolean ml_rescored
        text payload_json
        string created_by
        datetime created_at
    }

    model_registry_snapshots {
        string snapshot_id PK
        string model_name
        string model_version
        string artifact_sha256
        text metrics_json
        string validation_scope
        datetime recorded_at
    }

    monitoring_alerts {
        string alert_id PK
        string dimension
        string metric_name
        float metric_value
        float threshold_value
        string severity
        string window_label
        text message
        boolean acknowledged
        string acknowledged_by
        datetime created_at
    }
```

> **Schema Constraints & Indexing:** `case_verification_tasks` enforces `UniqueConstraint("case_id", "action_id", name="uq_case_action")`. `cases` includes composite index `ix_cases_status_priority (case_status, priority_tier)`. `audit_events` enforces unique `seq_no` and `event_hash` linking each row cryptographically to `prev_event_hash` (genesis hash: 64 zeros).

---

## API Documentation

Interactive OpenAPI documentation is served at `http://127.0.0.1:8000/docs` (non-production) and snapshotted in [`openapi.json`](./openapi.json).

> **Authentication Notation:**
> - `Public`: Accessible without JWT.
> - `Read-Auth`: Optional in local dev (`AUTH_ENFORCE_READ_ENDPOINTS=false`), strictly requires valid Bearer JWT in production (`AUTH_ENFORCE_READ_ENDPOINTS=true`).
> - `JWT (Roles)`: Always requires Bearer JWT with one of the specified RBAC roles.

### System Health & Telemetry

| Method | Endpoint | Auth | Description | Warm P50* |
| :--- | :--- | :---: | :--- | :---: |
| `GET` | `/health` | Public | Aggregate serving, model artifact, and DB health status | `3.05 ms` |
| `GET` | `/health/live` | Public | Lightweight process liveness probe | `3.79 ms` |
| `GET` | `/health/ready` | Public | Checks `AccountStore`, 5 required `models/*` files, and DB `SELECT 1` | `3.05 ms` |
| `GET` | `/metrics` | Public | Prometheus exposition (`mulex_http_requests_total`, `mulex_http_request_duration_ms`) | — |

### Authentication & User Management (`/api/v1/auth`)

| Method | Endpoint | Auth | Description |
| :--- | :--- | :---: | :--- |
| `POST` | `/api/v1/auth/login` | Public | Authenticate with `username`/`password` (Argon2); returns HS256 JWT + logs `USER_LOGIN` |
| `GET` | `/api/v1/auth/me` | JWT (Any) | Return current authenticated user claims |
| `GET` | `/api/v1/auth/users` | JWT (`SUPERVISOR`, `ADMIN`) | List all registered workbench users |
| `POST` | `/api/v1/auth/users` | JWT (`ADMIN`) | Create a new user account & append `USER_CREATED` audit event |

### Accounts, Dossiers, Evidence, Temporal & Differentiators (`/api/v1/accounts`)

| Method | Endpoint | Auth | Description | Warm P50* |
| :--- | :--- | :---: | :--- | :---: |
| `GET` | `/api/v1/accounts` | Read-Auth | Paginated triage queue (`query`/`search`, `risk_tier`, `account_status`, `split`, `page`, `page_size`, `sort_by`, `sort_desc`) | `9.71 ms` |
| `GET` | `/api/v1/accounts/{account_id}` | Read-Auth | 360° Account, Customer & Branch Dossier with centralized PII masking | `8.24 ms` |
| `GET` | `/api/v1/accounts/{account_id}/risk` | Read-Auth | Model score, policy risk tier, and point-in-time explanatory factors | `8.86 ms` |
| `GET` | `/api/v1/accounts/{account_id}/evidence` | Read-Auth | Verifiable rule indicators (`STRUCT-01`, `PASSTHRU-02`, `BURST-03`, `PROFILE-04`) | `15.93 ms` |
| `GET` | `/api/v1/accounts/{account_id}/timeline` | Read-Auth | Daily or weekly inflow/outflow buckets & candidate anomaly burst window (`frequency=daily\|weekly`) | `474.43 ms` |
| `GET` | `/api/v1/accounts/{account_id}/network` | Read-Auth | Bounded 1-hop Cytoscape.js bipartite counterparty graph (`max_counterparties=1..50`, default `30`) | `60.66 ms` |
| `GET` | `/api/v1/accounts/{account_id}/observability` | Read-Auth | Relationship & field observability profile with explicit denominators | — |
| `GET` | `/api/v1/accounts/{account_id}/evidence-manifest` | Read-Auth | Typed evidence assertions (`OBSERVED_FACT`, `DERIVED_INDICATOR`, `MODEL_INFERENCE`, `DATA_GAP`) | — |
| `GET` | `/api/v1/accounts/{account_id}/verification-actions` | Read-Auth | Deterministic gap-to-action verification recommendations with roles & systems | — |
| `GET` | `/api/v1/accounts/{account_id}/sensitivity-runs` | Read-Auth | Default controlled edge-masking scenarios (`5%`–`40%`, fixed seeds, `rescore_ml=false`) | — |
| `POST` | `/api/v1/accounts/{account_id}/sensitivity-runs` | Read-Auth | Execute custom sensitivity run (supports `rescore_ml=true` live GBDT perturbation) | — |
| `GET` | `/api/v1/accounts/{account_id}/sensitivity-runs/{run_id}` | Read-Auth | Retrieve cached or DB-persisted sensitivity run by `run_id` | — |
| `GET` | `/api/v1/accounts/{account_id}/replay-manifest` | Read-Auth | RFC-8785 canonical replay manifest with SHA-256 artifact, input, and output digests | — |
| `GET` | `/api/v1/accounts/{account_id}/motifs` | Read-Auth | Paginated temporal motif instances & episodes (`max_events`, `motifs_offset/limit`, `episodes_offset/limit`, `motif_type`, `deduplicate_transaction_refs`) | — |
| `GET` | `/api/v1/accounts/{account_id}/motif-summary` | Read-Auth | Lightweight temporal motif counts, rule evaluation statuses, and history coverage | — |

### Graph Intelligence, Money Flow, Entity Resolution & Investigation Packages

| Method | Endpoint | Auth / Rate Limit | Description |
| :--- | :--- | :---: | :--- |
| `GET` | `/api/v1/accounts/{account_id}/graph-intelligence` | Read-Auth (`60/min`) | Bounded `k`-hop (`1..3`) DuckDB + NetworkX graph analytics (`max_nodes=10..400`, `start_ts`, `end_ts`), Louvain communities, cycles & shared counterparties |
| `GET` | `/api/v1/graph/shared-clusters/{account_id}` | Read-Auth | Cross-account shared counterparty cluster links |
| `GET` | `/api/v1/accounts/{account_id}/money-flows` | Read-Auth (`60/min`) | Causal multi-hop money flow tracer (`direction=both\|outbound\|inbound`, `max_hops=1..3`, `window_hours=1..720`, `min_amount`) |
| `GET` | `/api/v1/accounts/{account_id}/counterparties/resolution` | Read-Auth | 5-class uncertainty-preserving counterparty resolution & conflicts (`limit=1..200`) |
| `POST` | `/api/v1/entities/{counterparty_id}/verify-link` | JWT (All Staff) | Record human counterparty verification override + audit event |
| `GET` | `/api/v1/accounts/{account_id}/investigation-package` | Read-Auth (`60/min`) | Unified Evidence-to-Decision investigation package assembling dossier, evidence, conflicts, graph, flows & actions |
| `GET` | `/api/v1/investigations/queue` | Read-Auth | Multi-dimensional prioritized queue (`priority_tier`, `risk_tier`, `split`, `search`, `page`, `page_size`) |
| `GET` | `/api/v1/policy` | Read-Auth | Live risk thresholds (`risk_policy.yaml`) and prioritization rules (`prioritization_policy_v1.yaml`) |

### Persistent Case Management & Replay Verification (`/api/v1/cases`)

| Method | Endpoint | Auth | Description |
| :--- | :--- | :---: | :--- |
| `POST` | `/api/v1/cases` | JWT (All Staff) | Create persistent investigation case, seed verification tasks, and capture initial Decision Replay snapshot |
| `GET` | `/api/v1/cases` | JWT (All Staff) | List cases filtered by `case_status`, `priority_tier`, `assigned_to`, `account_id` |
| `GET` | `/api/v1/cases/{case_id}` | JWT (All Staff) | Retrieve case detail, append-only notes, verification tasks, and replay snapshots |
| `PATCH` | `/api/v1/cases/{case_id}` | JWT (All Staff) | Transition case status, assign investigator, set disposition, or update priority |
| `POST` | `/api/v1/cases/{case_id}/notes` | JWT (All Staff) | Append immutable investigation note (`OBSERVATION`, `EVIDENCE_LINK`, `SUPERVISOR_DIRECTIVE`) |
| `PATCH` | `/api/v1/cases/{case_id}/tasks/{action_id}` | JWT (All Staff) | Update verification action status (`PENDING`, `IN_PROGRESS`, `COMPLETED`, `WAIVED`) |
| `GET` | `/api/v1/cases/{case_id}/audit` | JWT (All Staff) | Retrieve case audit trail and verify hash-chain integrity |
| `GET` | `/api/v1/cases/{case_id}/replay-verify` | JWT (All Staff) | Re-verify stored case Decision Replay snapshot against live artifacts and features |

### Model Metrics, Drift Monitoring & Enterprise Operations

| Method | Endpoint | Auth | Description |
| :--- | :--- | :---: | :--- |
| `GET` | `/api/v1/model-metrics` | Read-Auth | Published validation benchmarks dynamically read from `models/model_registry.json` |
| `GET` | `/api/v1/model-metrics/benchmark` | Read-Auth | Unified 96,091-account OOF comparison (GBDT vs. Temporal Transformer vs. Meta-Fusion) |
| `GET` | `/api/v1/monitoring/summary` | Public / Monitoring | Multi-dimension PSI / KS / JSD drift observatory & active alerts |
| `POST` | `/api/v1/monitoring/recompute` | JWT (`SUPERVISOR`, `ADMIN`) | Recompute empirical drift baseline and synchronize `monitoring_alerts` |
| `POST` | `/api/v1/monitoring/alerts/{alert_id}/acknowledge` | JWT (`SUPERVISOR`, `ADMIN`) | Acknowledge drift alert and record audit event |
| `GET` | `/api/v1/operations/overview` | Read-Auth | Operational KPIs, workflow breakdown, channel/state aggregates (zero ML scores) |
| `GET` | `/api/v1/operations/transactions` | Read-Auth | Exact `source -> destination` transaction explorer with negative-posting semantics |
| `GET` | `/api/v1/operations/accounts/{account_id}/entities` | Read-Auth | Genuine linked Customer, Branch, and co-customer sibling accounts |
| `GET` | `/api/v1/operations/monitoring/feed` | Read-Auth | Platform health, graph ingestion metadata, REST polling status & sanitized operational alerts |
| `GET` | `/api/v1/operations/model-intelligence` | Read-Auth | Architecture stages, relative feature gain shares, 5-fold leakage audit & SHA-256 ledger (zero ML scores) |

> \* Measured warm P50 latencies from [`docs/performance_benchmark_report.md`](./docs/performance_benchmark_report.md) (`160,153` indexed accounts, Python 3.11, `fastapi.testclient.TestClient`; cold timeline scan `~528 ms`, cached `< 1.5 ms`; concurrency `C=16` sustained `308.1 req/s` with `0` errors).

---

## Authentication, RBAC, Privacy and Security

### JWT & Password Security (`src/core/auth.py`)
- **Tokens:** `PyJWT` (`HS256`, configurable expiry via `JWT_EXPIRE_MINUTES`, default `480` minutes) carrying `sub`, `username`, `full_name`, `role`, `department`, `iat`, and `exp`.
- **Password Hashing:** `pwdlib.PasswordHash.recommended()` (Argon2).
- **Production Fail-Closed Guard:** `Settings.validate_production_security()` aborts startup when `ENVIRONMENT=production` if `JWT_SECRET_KEY` contains the local default or is shorter than 32 characters, or if `DATABASE_URL` is unset.

### Role-Based Access Control (RBAC) Matrix

| Capability | `INVESTIGATOR` | `SUPERVISOR` | `ADMIN` |
| :--- | :---: | :---: | :---: |
| Analytical Read Endpoints (when `AUTH_ENFORCE_READ_ENDPOINTS=true`) | Yes | Yes | Yes |
| Create/Update Cases, Append Notes, Update Verification Tasks, Verify Entities | Yes | Yes | Yes |
| List Users (`/api/v1/auth/users`) | No (`403`) | Yes | Yes |
| Recompute Drift Baseline & Acknowledge Alerts (`/api/v1/monitoring/*`) | No (`403`) | Yes | Yes |
| Create Users (`POST /api/v1/auth/users`) | No (`403`) | No (`403`) | Yes |

All denied authorization attempts automatically append an `AUTHZ_DENIED` event to `audit_events`. In non-production environments with `BOOTSTRAP_DEV_USERS=true`, three demo accounts (`investigator1`, `supervisor1`, `admin1`) are seeded automatically when the `users` table is empty (see [`src/core/auth.py`](./src/core/auth.py)).

### Centralized PII Masking (`src/core/security.py`, `src/services/enrichment_masking.py`)

| PII Field | Utility Function | Transformation Example |
| :--- | :--- | :--- |
| Customer Name | `mask_name()` | `Rohan Sharma` -> `R**** S****` |
| Phone Number | `mask_phone()` | `9876543210` -> `+91 ******3210` |
| Street Address | `mask_address()` | Retains city/state suffix only (`***, City, State`) |
| PAN Identifier | `mask_pan()` | `ABCDE1234F` -> `AB****34F` |
| IP Address | `mask_ip()` | `192.168.1.45` -> `192.168.***.***` |
| GPS Coordinates | `mask_coordinates()` | Rounded to 1 decimal place (~11 km regional precision) |
| Exception Strings | `sanitize_error_message()` | Strips Windows/Unix paths (`[REDACTED_PATH]`) |

### Cryptographic Hash-Chained Audit Log (`src/core/audit.py`)
Every state-changing operation writes an `AuditEventRecord` whose `event_hash` is the SHA-256 digest over canonical sorted JSON of `(seq_no, event_id, actor_id, actor_role, action, resource_type, resource_id, previous_state_json, new_state_json, auth_context_json, supporting_refs_json, prev_event_hash, created_at)`. `verify_audit_chain()` recomputes every hash sequentially from `GENESIS_HASH` (`0` × 64) to detect any post-hoc tampering.

---

## AI, ML, Temporal and Graph Intelligence

### 1. Production Serving Core (`v7_GBDT_Ensemble`)
- **Canonical Trainer:** [`scripts/retrain_leakage_free_ensemble.py`](./scripts/retrain_leakage_free_ensemble.py)
- **Dataset Scope:** `96,091` labeled accounts (`2,683` mules, `2.792%` prevalence) + `64,062` unlabelled test accounts (`160,153` total indexed in `AccountStore`).
- **Validation Protocol:** 5-fold `StratifiedGroupKFold` grouped strictly on `customer_id` (`95,820` unique customers; zero multi-account customer leakage).
- **Leakage Exclusion:** Explicitly removes 4 post-flag freeze columns (`f_account_frozen`, `f_ever_frozen`, `f_freeze_unfreeze`, `f_days_frozen`) plus 21 leaky target-encoded prefix families, retaining **128 leakage-free features**.
- **Architecture:** Weighted ensemble of **LightGBM (`0.60`) + XGBoost (`0.35`) + CatBoost (`0.05`)** with `power(0.85)` score calibration and optimal F1 threshold `0.46` ([`output/metrics.json`](./output/metrics.json)).

#### 4-Way Controlled Feature Ablation (`docs/final_scientific_validation_report.md`)

| Configuration | Disjoint Feature Set | Features | ROC-AUC | Average Precision | Best F1 | Recall@Top-1% | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Prevalence Baseline** | Constant base rate (`2.79%`) | 0 | `0.50000` | `0.02792` | `0.05433` | `0.0115` | `0.0000` |
| **Target Permutation Null** | Shuffled labels (`y_perm`) | 128 | `0.50657` | `0.02848` | `0.05433` | `0.0108` | `0.0031` |
| **A. Behavioral Only** | Behavioral | 58 | `0.86971` | `0.40506` | `0.46092` | `0.2460` | `0.0388` |
| **B. Behavioral + Temporal** | Behavioral + Temporal | 86 | `0.93596` | `0.67415` | `0.72093` | `0.2948` | `0.0043` |
| **C. Behavioral + Relational** | Behavioral + Relational (no temporal) | 75 | `0.93764` | `0.67861` | `0.73654` | `0.2926` | `0.0063` |
| **D. Beh + Temp + Rel** | Behavioral + Temporal + Relational | 103 | `0.95113` | `0.73479` | `0.79269` | `0.2941` | `0.0050` |
| **E. Full Leakage-Free (Single LGB)** | All 4 disjoint groups | 128 | `0.95274` | `0.74281` | `0.79628` | `0.2974` | `0.0053` |

> **Key Scientific Finding:** Adding 17 relational graph features to pure behavioral features yields `+0.06793` ROC-AUC and `+0.27355` Average Precision; adding them on top of temporal features yields a further `+0.01517` ROC-AUC and `+0.06064` AP.

### 2. Hierarchical Temporal Transformer & Meta-Fusion (`src/ml/temporal/`, `src/ml/evaluation/`)
[`src/ml/temporal/transformer_model.py`](./src/ml/temporal/transformer_model.py) implements a compact PyTorch architecture designed for 4 GB VRAM GPUs:
1. `EventEmbeddingLayer`: Numeric projection (`41` dims -> `64`) + 8 categorical embeddings + learnable `Time2Vec` (`17` dims over `delta_t_log1p_sec`) + sinusoidal intra-chunk positional encoding -> `d_model=128`.
2. `ChunkTemporalEncoder`: 3-layer Pre-LN `TransformerEncoder` (`4` heads, `d_ff=256`, `dropout=0.15`, `max_seq_len=256`) with padding-aware masks.
3. `Token GatedMILPooling` + `AccountMILAggregator`: Cross-chunk temporal context + gated Multiple-Instance Learning (MIL) pooling into an account-level logit.

#### Unified 96,091-Account 5-Fold Customer-Grouped OOF Benchmark (`docs/phase3_report.md`)

| Model Variant | Pooled AP | Pooled ROC-AUC | P@2500 / R@2500 | FP/1000 (`@0.50`) | Brier / 10-bin ECE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Frozen GBDT OOF (`v7_GBDT_Ensemble`)** | `0.746302` | `0.950779` | `0.8100` / `0.7548` | `8.149` (`783` FP) | `0.012351` / `0.038698` |
| **Temporal Transformer (Raw)** | **`0.765911`** | `0.951398` | `0.8400` / `0.7827` | `4.548` (`437` FP) | Uncalibrated (withheld) |
| **Temporal Transformer (Fold-Local Platt OOF)** | **`0.765911`** | `0.951398` | `0.8400` / `0.7827` | `4.517` (`434` FP) | `0.007214` / **`0.000178`** |
| **Meta-Fusion (`GBDT + Transformer` OOF)** | `0.762559` (Mean Fold `0.769105`) | **`0.952814`** | **`0.8464` / `0.7887`** | **`4.402`** (`423` FP) | **`0.007212`** / `0.001268` |

Top-3,000 alert recall increases from `0.8390` (`2,251` positives, GBDT) to `0.9053` (`2,429` positives, Meta-Fusion) while cutting false positives at `0.50` by 46% (`783 -> 423`).

### 3. Temporal Motif Detection Engine (`src/ml/motifs/`)
Configured via [`configs/motif_rules_v1.yaml`](./configs/motif_rules_v1.yaml) (cutoff `2025-06-30T23:59:59Z`, history start `2020-07-01T00:00:00Z`, `BANK_INTEREST` and negative postings isolated from gross flows):
- **Policy-Aligned Rules:** `MOTIF_RAPID_INFLOW_OUTFLOW_V1` (24h, drain ratio `0.75–1.50`), `MOTIF_BURST_ACTIVITY_V1` (24h, `>=3.0x` baseline velocity, `>=60d` history), `MOTIF_DORMANT_TO_ACTIVE_V1` (`>=90d` inactivity gap, `>=120d` history).
- **Experimental Rules:** `MOTIF_FAN_IN_V1` (`>=5` senders in 24h, `>=10k INR`), `MOTIF_FAN_OUT_V1` (`>=5` receivers in 24h, `>=10k INR`), `MOTIF_REPEATED_AMOUNT_V1` (`>=5` identical amounts `>=500 INR` within 72h).
- **Episode Grouping (`episode_v1.0`):** Merges overlapping/adjacent motifs within 72h–168h gaps into bounded investigative episodes.

### 4. Multi-Bank FIH 2026 Engine (`src/fih26_engine/`)
An offline cross-bank ML and graph pipeline built across **5 heterogeneous banks** (`D2A` Sahyadri National Bank, `D2B` Meridian Bank, `D2C` Unnati SFB, `D2D` Deccan Urban Co-op, `D2E` Swift Payments Bank) spanning `D1` Core Banking (`1,177,060` accounts / `1,151,692` eval accounts / `445.90M` transactions), `D3` Digital Channel Context, `D4` Lending & Deposits, `D5` Lite parity (`176,157` accounts verified 100% D1 subset with zero duplicate injection), and `S5` Scam Artefacts:
- **Pipelines (`v3`–`v6`):** `emergency_opt/`, `emergency_ap/`, `fih26_ap_sprint/`, `rank1_sprint/`, `v4_breakthrough/` (directed cross-bank RRN graph & non-circular Track-B fraud money trail), `v5_private_dominance/` (D3 digital & shell mules, multigraph temporal GNN, PU-debiased variational Pareto), and `v6_godmode/` (sub-quarter boundary PPR, transductive semi-supervised models, Lagrangian Exact-AP Pareto calibration — [`reports/fih26_v6/v6_sprint_summary.json`](./reports/fih26_v6/v6_sprint_summary.json) reports `v6_FINAL_Selected_Core` Mean AUC `0.97821`, Clean AP `0.75822`, `11/11` protected SHA-256 match).
- **Adversarial Compliance Guards ([`src/fih26_engine/tests_leakage_and_compliance.py`](./src/fih26_engine/tests_leakage_and_compliance.py)):** Enforces `BANNED_DIRECT_ACCOUNT_FEATURES`, zero cross-fold PAN/mobile/Aadhaar/identity-cluster overlap (`max_folds == 1`), federated `D2` isolation (separating `xbnk_*` global signals), post-snapshot preservation (`60,418` rows), and `11/11` legacy SHA-256 verification.

### 5. Research Validation Engine (`src/research_engine/`)
Provides 16 modular DuckDB feature builders (`mod_a_txn_stats.py` through `mod_p_interactions.py`), nested cross-validation (`nested_v3/`), Protocol A vs. Protocol B cutoff isolation (`protocol_b/`, `protocol_b_r4/` with Optuna tuning and calibration suites), host RAM/disk circuit breakers (`DUCKDB_MEMORY_LIMIT="3500MB"`, `8.0 GiB` disk floor), and independent scientific verification (`audit/run_independent_audit_verification.py`).

---

## Data Flow and Processing

```mermaid
flowchart LR
    Raw["Raw Banking Parquets (data/: accounts, customers, branch, 396 txn partitions)"]
    Cut["Temporal Cutoff & Semantics Guard (<= 2025-06-30, Isolate Negative Postings & BANK_INTEREST)"]

    subgraph OfflineBuilds["Offline Artifact Builders"]
        Train["scripts/retrain_leakage_free_ensemble.py (128 Leakage-Free GBDT)"]
        GraphIdx["scripts/build_phase3_graph_index.py (DuckDB Out-of-Core Edge Index)"]
        DriftJob["scripts/compute_phase3_drift_baseline.py (PSI / KS / JSD)"]
        EvalJob["scripts/run_phase3_model_eval.py (GBDT + Transformer + Meta-Fusion)"]
    end

    subgraph ServingArtifacts["Local Serving & Model Stores"]
        S_Parq["data/serving/ (account_dimension.parquet, account_predictions.parquet)"]
        G_Parq["data/graph_v1/ (edges.parquet, counterparties.parquet, manifest.json)"]
        M_Art["models/ (lgb/xgb/cb .pkl, feature_cols.pkl, model_registry.json)"]
        O_Art["output/ (evaluation_v2/, monitoring_v1/, sensitivity_v2/)"]
    end

    Backend["FastAPI Backend (AccountStore + TransactionReader + Services + SQLAlchemy DB)"]
    Frontend["React 19 Workbench (Confidentiality Firewall + Cytoscape + Case UI)"]

    Raw --> Cut
    Cut --> Train
    Cut --> GraphIdx
    Train --> S_Parq
    Train --> M_Art
    GraphIdx --> G_Parq
    S_Parq --> DriftJob --> O_Art
    M_Art --> EvalJob --> O_Art
    S_Parq --> Backend
    G_Parq --> Backend
    M_Art --> Backend
    O_Art --> Backend
    Raw -- "PyArrow Pushdown Scans" --> Backend
    Backend <--> Frontend
```

> **CRITICAL SAFETY WARNING — Legacy / Deprecated Scripts:**
> - **Do NOT run `pipeline.py` or `train_model.py`** against production artifacts. Both are explicitly marked `[LEGACY / DEPRECATED]` in source headers because they use ungrouped `StratifiedKFold`, pseudo-labeling, and do not strip the 4 post-flag freeze features.
> - **Do NOT run `pipelines/build_serving_data.py` over existing `account_predictions.parquet`.** Lines 115–183 of that legacy script generate heuristic scores conditioned on `train_labels`. Use [`scripts/retrain_leakage_free_ensemble.py`](./scripts/retrain_leakage_free_ensemble.py) for genuine leakage-free model training and serving prediction rebuilds.

---

## Prerequisites

- **Python:** `3.11+` (`pyproject.toml` requires `>=3.11`)
- **Node.js & npm:** Node `20+` / `22+` (verified on `v22.14.0`) for building and running `frontend/`
- **Git:** For repository operations and Decision Replay commit provenance
- **Docker & Docker Compose (optional):** Required only for containerized PostgreSQL 16 + FastAPI deployment
- **Hardware Baseline:** `16 GB` RAM recommended for full-corpus serving (`~965 MB` single-worker RSS for `160,153` indexed accounts) and DuckDB out-of-core graph/research jobs; `>= 8 GB` free disk enforced by research/FIH26 guardrails
- **Datasets & Model Artifacts (for full live serving):** Raw banking parquets (`data/`), feature matrices (`features/`), binary model weights (`models/*.pkl`), and FIH26 multi-bank data (`MULE_X_COMPLETE_DATA/`) are excluded via [`.gitignore`](./.gitignore). Without them, the backend still boots in `degraded` health mode and unit/contract tests that mock or isolate fixtures run cleanly.

---

## Installation Instructions

### 1. Backend Environment (Phase 3 Unified Runtime)

**Linux / macOS:**
```bash
python3.11 -m venv .venv-phase3
source .venv-phase3/bin/activate
pip install --upgrade pip
pip install -r requirements-phase3.txt
```

**Windows (PowerShell):**
```powershell
python -m venv .venv-phase3
.\.venv-phase3\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-phase3.txt
```

> **Optional — Isolated PyTorch Environment (Temporal Transformer / GNN):** Per [`docs/phase3_operations_runbook.md`](./docs/phase3_operations_runbook.md), PyTorch training scripts (`src/ml/temporal/`, `scripts/run_phase2*.py`) are run in a separate virtual environment (`.venv-phase2b`) with CUDA-enabled `torch` installed so the core FastAPI serving runtime remains lightweight.

### 2. Frontend Dependencies

```bash
cd frontend
npm install
cd ..
```

---

## Local Development Setup

### 1. Configure Environment Variables

```bash
cp .env.example .env
```

In local development (`ENVIRONMENT=development`), `DATABASE_URL` can remain commented out to use the automatic SQLite WAL database (`data/db/mulex.db`), and `BOOTSTRAP_DEV_USERS=true` seeds the three local RBAC roles (`investigator1`, `supervisor1`, `admin1`) automatically on first startup.

### 2. Run Database Migrations

```bash
alembic upgrade head
```

### 3. Start Backend and Frontend Servers

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**
```bash
python run_server.py
```

**Terminal 2 — React + Vite Dev Server (`http://127.0.0.1:5173`):**
```bash
cd frontend
npm run dev
```

Vite proxies `/api/*` and `/health/*` requests automatically to `http://127.0.0.1:8000` ([`frontend/vite.config.ts`](./frontend/vite.config.ts)).

---

## Environment Variables

All settings are validated via Pydantic `BaseSettings` in [`src/core/config.py`](./src/core/config.py) and templated in [`.env.example`](./.env.example).

| Variable | Default | Required in Prod | Description |
| :--- | :--- | :---: | :--- |
| `ENVIRONMENT` | `development` | Yes (`production`) | Runtime mode (`development`, `staging`, `production`); disables `/docs` and enforces strict auth/DB/JWT checks in `production` |
| `DEBUG` | `false` | No | Enables Uvicorn hot reload in `run_server.py` |
| `LOG_LEVEL` | `INFO` | No | Structured logging verbosity |
| `HOST` | `127.0.0.1` | Yes (`0.0.0.0` in Docker) | Bind interface for Uvicorn |
| `PORT` | `8000` | No | HTTP listening port |
| `API_PREFIX` | `/api/v1` | No | Base prefix for all versioned API routes |
| `DATABASE_URL` | `None` (SQLite WAL in dev) | **Yes** | SQLAlchemy URL (e.g., `postgresql+psycopg://user:pass@host:5432/mulex`) |
| `POSTGRES_USER` | `mulex` | Docker Compose | PostgreSQL username for `docker-compose.yml` |
| `POSTGRES_PASSWORD` | *(must be set)* | **Yes (Docker)** | PostgreSQL password; `docker-compose.yml` fails if unset |
| `POSTGRES_DB` | `mulex` | Docker Compose | PostgreSQL database name |
| `JWT_SECRET_KEY` | *(dev fallback)* | **Yes (`>=32` chars)** | HS256 signing key; startup aborts in `production` if default or `< 32` chars |
| `JWT_ALGORITHM` | `HS256` | No | JWT signing algorithm |
| `JWT_EXPIRE_MINUTES` | `480` | No | Bearer token lifetime in minutes (8 hours default) |
| `AUTH_ENFORCE_READ_ENDPOINTS` | `None` (`false` dev / `true` prod) | Yes (`true`) | Requires valid Bearer JWT on analytical `GET` endpoints when `true` |
| `BOOTSTRAP_DEV_USERS` | `true` | No (ignored in prod) | Seeds demo accounts in empty non-production `users` table |
| `RATE_LIMIT_ENABLED` | `true` | No | Enables SlowAPI rate limiting middleware |
| `RATE_LIMIT_HEAVY_PER_MINUTE` | `60/minute` | No | Per-IP rate limit for graph intelligence, money-flow, and investigation-package routes |
| `MASK_PII` | `true` | No | Controls centralized PII masking behavior |
| `CORS_ALLOWED_ORIGINS` | `http://127.0.0.1:5173,...` | Yes | Comma-separated explicit allowed origins (never paired with credentials if `*`) |
| `CORS_ALLOW_CREDENTIALS` | `false` | No | Enables CORS credentials only when origins contain no wildcard `*` |

---

## Database Configuration, Migrations and Backups

### Running Migrations
Alembic reads the effective database URL directly from `src.core.config.settings.effective_database_url()` ([`alembic/env.py`](./alembic/env.py)):

```bash
# Apply all migrations up to head (0001_phase3_initial)
alembic upgrade head

# Inspect current migration revision
alembic current

# Roll back initial schema (destructive — non-production only)
alembic downgrade base
```

### Atomic Backups & Integrity Verification
[`scripts/backup_phase3_db.py`](./scripts/backup_phase3_db.py) performs an online SQLite backup followed by `PRAGMA integrity_check;`, or executes `pg_dump` when `DATABASE_URL` points to PostgreSQL:

```bash
python scripts/backup_phase3_db.py --backup-dir backups/db
```

---

## Running the Application

### Optional Offline Index & Evaluation Builders (When Raw Data Is Provisioned)

```bash
# 1. Build DuckDB out-of-core graph index -> data/graph_v1/
python scripts/build_phase3_graph_index.py

# 2. Compute empirical drift baseline -> output/monitoring_v1/
python scripts/compute_phase3_drift_baseline.py

# 3. Run unified 96,091-account OOF model benchmark -> output/evaluation_v2/
python scripts/run_phase3_model_eval.py

# 4. (Only if retraining) Canonical 128-feature leakage-free GBDT ensemble
python scripts/retrain_leakage_free_ensemble.py
```

### Verify Startup Health & Telemetry

```bash
curl -s http://127.0.0.1:8000/health/live
curl -s http://127.0.0.1:8000/health/ready
curl -s http://127.0.0.1:8000/metrics | grep mulex_http
```

---

## API Testing

### 1. Authenticate and Acquire a Bearer JWT

```bash
TOKEN=$(curl -s -X POST http://127.0.0.1:8000/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"investigator1","password":"<dev-password-from-src/core/auth.py>"}' \
  | python -c "import sys,json; print(json.load(sys.stdin)['access_token'])")

curl -s http://127.0.0.1:8000/api/v1/auth/me \
  -H "Authorization: Bearer $TOKEN"
```

### 2. Query Triage Queue, 360° Dossier & Differentiator Endpoints

```bash
# Paginated triage queue (Critical accounts)
curl -s "http://127.0.0.1:8000/api/v1/accounts?risk_tier=CRITICAL&page=1&page_size=10" \
  -H "Authorization: Bearer $TOKEN"

# 360-degree masked dossier, evidence manifest & verification actions
curl -s "http://127.0.0.1:8000/api/v1/accounts/ACCT_156301" -H "Authorization: Bearer $TOKEN"
curl -s "http://127.0.0.1:8000/api/v1/accounts/ACCT_156301/evidence-manifest" -H "Authorization: Bearer $TOKEN"
curl -s "http://127.0.0.1:8000/api/v1/accounts/ACCT_156301/verification-actions" -H "Authorization: Bearer $TOKEN"
curl -s "http://127.0.0.1:8000/api/v1/accounts/ACCT_156301/replay-manifest" -H "Authorization: Bearer $TOKEN"
```

### 3. Query Graph Intelligence, Money Flows & Temporal Motifs

```bash
# 2-hop NetworkX graph intelligence
curl -s "http://127.0.0.1:8000/api/v1/accounts/ACCT_156301/graph-intelligence?hops=2&max_nodes=120" \
  -H "Authorization: Bearer $TOKEN"

# Causal multi-hop money flow trace (72h window, >= 1,000 INR)
curl -s "http://127.0.0.1:8000/api/v1/accounts/ACCT_156301/money-flows?direction=both&max_hops=3&window_hours=72&min_amount=1000" \
  -H "Authorization: Bearer $TOKEN"

# Paginated temporal motifs & grouped episodes
curl -s "http://127.0.0.1:8000/api/v1/accounts/ACCT_156301/motifs?motifs_limit=25&episodes_limit=10" \
  -H "Authorization: Bearer $TOKEN"
```

### 4. Execute Persistent Case Workflow & Replay Verification

```bash
# Create case (captures Decision Replay snapshot & seeds verification tasks)
curl -s -X POST http://127.0.0.1:8000/api/v1/cases \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "account_id": "ACCT_156301",
    "priority_tier": "P1_IMMEDIATE",
    "summary": "Rapid pass-through burst and unresolved counterparty review",
    "initial_note": "Initiated L1 triage review from evidence ledger."
  }'

# Verify stored case replay integrity & audit hash chain
curl -s "http://127.0.0.1:8000/api/v1/cases/<CASE_ID>/replay-verify" -H "Authorization: Bearer $TOKEN"
curl -s "http://127.0.0.1:8000/api/v1/cases/<CASE_ID>/audit" -H "Authorization: Bearer $TOKEN"
```

---

## Testing, Auditing and Validation

The repository includes **40 backend pytest files**, **7 frontend Vitest suites**, an **18-step headless Playwright browser E2E script**, and dedicated leakage/performance audit scripts.

### Backend Test Suites (`pytest`)

```bash
# Full backend regression suite (Phase 1–3, RBAC, API contracts, motifs, replay, research isolation)
pytest tests/ -v

# Targeted Phase 3 security, cases, graph, money-flow & telemetry suites
pytest tests/test_phase3_*.py -v

# Targeted leakage-isolation & research validation suites
pytest tests/research_engine/ -v

# Phase 1C E2E tiers (happy path, boundary faults, pairwise combinations, full workflows)
pytest tests/e2e_phase1c/ -v
```

### Frontend Unit Tests, Linting, Type-Checking & Browser E2E

```bash
cd frontend

# Run all 7 Vitest suites (dossier, evidence ledger UI, CSV/PDF export security, formatters, motifs, observability, triage store)
npm test

# Static lint with Oxlint
npm run lint

# Strict TypeScript check + production Vite bundle
npm run build

# 18-step Playwright headless Chromium E2E suite (requires live backend + frontend dev server)
node scripts/run_browser_e2e.cjs
```

### Performance, Leakage & Scientific Verification Scripts

```bash
# API endpoint latency & concurrency benchmark
python scripts/benchmark_performance.py
python scripts/benchmark_phase1_2.py

# FIH 2026 adversarial leakage, identity isolation & 11/11 SHA-256 compliance check
python -m src.fih26_engine.tests_leakage_and_compliance

# Independent scientific audit verification
python audit/run_independent_audit_verification.py
```

---

## Docker and Containerized Deployment

[`Dockerfile`](./Dockerfile) builds the `python:3.11-slim` backend image and runs `alembic upgrade head && python run_server.py` on startup. [`docker-compose.yml`](./docker-compose.yml) orchestrates **PostgreSQL 16 (`postgres:16-alpine`)** and **MULE-X FastAPI (`mulex-backend`)** with enforced production security (`AUTH_ENFORCE_READ_ENDPOINTS=true`).

### 1. Prepare Production `.env`

```bash
cp .env.example .env
# Edit .env and set strong values for:
#   POSTGRES_PASSWORD=<strong-password>
#   JWT_SECRET_KEY=<random-secret-at-least-32-characters>
```

### 2. Build and Launch the Stack

```bash
docker compose up --build -d
docker compose ps
docker compose logs -f backend
```

### 3. Mounted Volumes in `docker-compose.yml`

| Host Path | Container Path | Mode | Purpose |
| :--- | :--- | :---: | :--- |
| `./data` | `/app/data` | `rw` | Serving parquets, transaction partitions, and DuckDB `graph_v1/` |
| `./models` | `/app/models` | `ro` | Frozen GBDT model artifacts and `model_registry.json` |
| `./output` | `/app/output` | `rw` | Evaluation benchmarks, sensitivity cohorts, and drift reports |
| `./configs` | `/app/configs` | `ro` | Versioned risk, motif, and prioritization YAML policies |

> **Deployment Scaling Note:** [`docs/performance_benchmark_report.md`](./docs/performance_benchmark_report.md) documents that each worker loads `AccountStore` independently (`~965 MB` RSS per process). On Windows hosts (which lack copy-on-write `fork()`), running `N` Uvicorn workers multiplies RAM linearly (`~3.9 GB` for 4 workers). In production Linux containers, size container memory limits accordingly (`>= 2 GB` per worker) and place a reverse proxy (e.g., Nginx/Traefik) in front of both the backend (`:8000`) and the built static frontend bundle (`frontend/dist/`).

---

## Troubleshooting

| Symptom / Error | Root Cause | Resolution |
| :--- | :--- | :--- |
| `GET /health/ready` returns `"status": "degraded"` with `serving_data_ready: false` or `model_artifacts_ready: false` | Large Parquet datasets (`data/serving/`) and model binaries (`models/*.pkl`) are excluded by `.gitignore` on fresh clones. | Provision `data/serving/account_dimension.parquet`, `account_predictions.parquet`, and `models/*.pkl`, or run `scripts/retrain_leakage_free_ensemble.py` when raw data is present. |
| `RuntimeError: Unsafe or missing JWT_SECRET_KEY for production environment.` | `ENVIRONMENT=production` fails closed if `JWT_SECRET_KEY` is still the dev default or `< 32` characters. | Set a cryptographically random `JWT_SECRET_KEY` (`>= 32` chars) in `.env` or container environment. |
| `RuntimeError: DATABASE_URL must be explicitly set when ENVIRONMENT=production.` | Production mode prohibits falling back to local SQLite. | Export `DATABASE_URL=postgresql+psycopg://...` and run `alembic upgrade head`. |
| `401 Unauthorized` on `GET /api/v1/accounts` in staging/prod | `AUTH_ENFORCE_READ_ENDPOINTS` defaults to `true` when `ENVIRONMENT=production`. | Authenticate via `POST /api/v1/auth/login` and pass `Authorization: Bearer <token>`. |
| `429 Too Many Requests` on graph or money-flow routes | SlowAPI rate limit (`RATE_LIMIT_HEAVY_PER_MINUTE=60/minute`) exceeded from client IP. | Back off requests or adjust `RATE_LIMIT_HEAVY_PER_MINUTE` for internal batch jobs. |
| `ModuleNotFoundError: No module named 'torch'` when running Phase 2 temporal scripts | PyTorch is intentionally isolated outside `requirements-phase3.txt` to keep backend containers lean. | Create `.venv-phase2b` and install PyTorch separately for `src/ml/temporal/` training scripts. |
| `DISK CIRCUIT BREAKER` during FIH26 or research runs | Research and FIH26 configs enforce an `8.0 GiB` minimum free disk reserve before DuckDB temp spills. | Free disk space or clean transient spill directories (`output/fih26/duckdb_tmp`, `output/research_v2/_duckdb_tmp`). |

---

## Known Limitations and Epistemic Boundaries

Full governance disclosures are maintained in [`docs/final_known_limitations.md`](./docs/final_known_limitations.md) and [`docs/phase3_report.md`](./docs/phase3_report.md):

1. **Statistical Suspicion Is Not Legal Proof:** High model risk scores indicate statistical deviation from baseline behavior; they never authorize automated account freezes or statutory STR filings without corroborative evidence and human officer review.
2. **Internal Cross-Validation vs. Untouched External Holdout:** All NFPC benchmarks (`0.95078` GBDT ROC-AUC, `0.76591` Transformer AP, `0.95281` Meta-Fusion ROC-AUC) come from 5-fold customer-grouped OOF over `96,091` labeled accounts; the `64,062` test accounts remain unlabelled and no post-July-2025 external ground-truth holdout is bundled.
3. **Single-Institution Visibility Boundary:** In NFPC serving data, ~75.7% of counterparties (`CP_*`) and `6,827` `UNRESOLVED_INTERNAL_LOOKING` identifiers terminate visibility at the reporting bank's boundary (`AMBIGUOUS_FLOW`).
4. **Pending External Practitioner Field Trial:** The Deterministic Next Verification Engine (`src/services/verification.py`) has `0%` duplicate actions and `100%` evidence linkage, but has not yet undergone a double-blind time-motion trial with certified CAMS officers; MULE-X makes no empirical claims of "hours saved."
5. **Batch Analytical Backend (No Live CBS / WebSocket Stream):** Live monitoring (`/api/v1/operations/monitoring/feed`) operates via 15-second REST polling over Parquet/DuckDB snapshots and SQLAlchemy state rather than a live core banking event bus.
6. **Tamper-Evident vs. Tamper-Proof Storage:** SHA-256 hash chaining (`audit_events`) and Decision Replay provide cryptographic *tamper-evidence*; physical *tamper-proof* WORM/HSM persistence requires deployment-level storage infrastructure.
7. **No Automated CI/CD Pipeline Yet:** No `.github/workflows/` CI definitions are currently committed; test, lint, and type-check suites must be executed locally before opening pull requests.

---

## Future Improvements

- **CI/CD Automation:** Add GitHub Actions workflows for `pytest`, `vitest`, `oxlint`, `tsc -b && vite build`, Alembic migration dry-runs, and Docker image verification.
- **External Post-Cutoff Holdout Evaluation:** Validate frozen GBDT, Temporal Transformer, and Meta-Fusion artifacts against an untouched post-July-2025 labeled cohort and conduct a structured CAMS practitioner evaluation of verification actions.
- **Shared-Memory Analytical Serving:** Transition `AccountStore` from per-process Pandas DataFrames to memory-mapped DuckDB / Apache Arrow shared memory to support 8+ backend workers without linear RAM multiplication.
- **Streaming Event Ingestion & WebSocket Telemetry:** Add Kafka/Redpanda transaction ingestion and WebSocket push updates for real-time alert feeds alongside batch Parquet replay.
- **Production Container for Frontend + Reverse Proxy:** Add a multi-stage Node -> Nginx Dockerfile service to `docker-compose.yml` for one-command full-stack container deployment.
- **Licensing & Governance Metadata:** Add an explicit open-source or institutional `LICENSE` file and `CODEOWNERS` policy.

---

## Contribution Guidelines and Git Workflow

Contributions should maintain strict scientific integrity, zero-leakage guarantees, and clean separation between operational code and offline research pipelines.

### Branching & Pull Request Workflow

1. **Fork and sync with upstream `main`:**
   ```bash
   git fetch upstream
   git checkout main
   git merge upstream/main
   ```
2. **Create a focused feature or documentation branch:**
   ```bash
   git checkout -b feat/<short-description>   # or fix/..., docs/...
   ```
3. **Follow repository guardrails:**
   - Never mutate the 11 SHA-256 protected serving/model artifacts without governance review and `tests_leakage_and_compliance.py` sign-off.
   - Never commit raw datasets (`data/`, `MULE_X_COMPLETE_DATA/`), binary checkpoints (`models/*.pkl`), `.env` secrets, or local SQLite databases.
   - Keep frontend investigator routes compliant with the confidentiality firewall (`src/utils/confidentiality.ts`).
4. **Verify before committing:**
   ```bash
   pytest tests/ -v
   cd frontend && npm run lint && npm test && npm run build
   ```
5. **Commit using Conventional Commits** (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`), push to your fork (`origin`), and open a Pull Request against `dhanusharer/Fintech` (`main`).

---

## License and Acknowledgements

### License
No `LICENSE` file is currently present in this repository. All rights remain with the repository author(s) unless and until a license is explicitly added. Please contact the repository maintainer before commercial redistribution or third-party reuse.

### Acknowledgements
- **Challenge Datasets & Problem Benchmarks:** Reserve Bank Innovation Hub (RBIH) × IIT Delhi NFPC Phase 2 and FIH 2026 Multi-Bank Financial Crime Detection initiatives.
- **Core Open-Source Ecosystem:** FastAPI, SQLAlchemy, Alembic, DuckDB, Apache Arrow, NetworkX, LightGBM, XGBoost, CatBoost, PyTorch, React, Vite, TanStack Query, Zustand, Cytoscape.js, Recharts, and Tailwind CSS.
