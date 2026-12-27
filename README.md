# MULE-X — Evidence-First Mule Account Intelligence & Investigation Platform

MULE-X is a **mule-account detection and financial-crime investigation platform** that combines account-level risk intelligence, transaction and counterparty analysis, graph and money-flow exploration, evidence provenance, and investigator workflows.

The repository contains three connected engineering areas:

- **Investigator application:** a React and TypeScript web workbench for triage, account dossiers, network exploration, timelines, and model intelligence.
- **API and domain services:** a FastAPI application backed by SQLAlchemy, with authentication and role-based access control, evidence and graph services, case workflows, and operational telemetry.
- **Detection and research pipelines:** feature engineering, model training and evaluation, temporal validation, graph analysis, leakage controls, and serving-data preparation.

> **Project status and scope:** MULE-X is an engineering and investigation workbench. A repository-level README cannot certify regulatory compliance, production readiness, or model effectiveness. Review the project’s release-readiness, security, validation, and known-limitations documents before using it in a real financial institution.

---

## Contents

- [Problem and objectives](#problem-and-objectives)
- [Capabilities](#capabilities)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [Repository layout](#repository-layout)
- [Backend architecture](#backend-architecture)
- [Frontend architecture](#frontend-architecture)
- [Detection and research components](#detection-and-research-components)
- [Data and storage](#data-and-storage)
- [API overview](#api-overview)
- [Security and privacy](#security-and-privacy)
- [Requirements](#requirements)
- [Local development](#local-development)
- [Environment configuration](#environment-configuration)
- [Database migrations](#database-migrations)
- [Docker deployment](#docker-deployment)
- [Testing and quality checks](#testing-and-quality-checks)
- [Operational notes and limitations](#operational-notes-and-limitations)
- [Contributing](#contributing)
- [License](#license)

---

## Problem and objectives

Mule accounts can be used to receive, move, and redistribute funds across payment channels and account networks. Investigating an account therefore requires more than a single risk score: analysts need context about the account, activity over time, counterparties, fund movement, evidence sources, and the history of investigative decisions.

MULE-X is designed to bring these signals into a common workflow. Its engineering objectives include:

1. Prioritize accounts for analyst review using risk and operational signals.
2. Present account and customer context with privacy-aware masking.
3. Explain risk indicators and retain provenance for evidence used in investigations.
4. Explore transaction relationships, counterparties, and bounded money-flow paths.
5. Support investigator and supervisor workflows with role-aware access.
6. Preserve decision and case activity for review and verification.
7. Develop and evaluate detection models with explicit temporal and leakage controls.

These objectives describe the system's intended use. The actual availability of each capability depends on its implementation, configuration, and required data/model artifacts.

## Capabilities

The repository implements or contains components for the following areas:

| Area | What the repository provides |
|---|---|
| Account triage | Paginated account queue and risk-oriented account summaries |
| Account dossier | Account/customer context and related analytical views |
| Evidence and motifs | Evidence-ledger, evidence provenance, and temporal pattern services |
| Transaction timelines | Account activity and transaction timeline endpoints |
| Network intelligence | Bounded account-counterparty graph responses suitable for Cytoscape.js |
| Money-flow analysis | Services and API routes for tracing transaction flows |
| Investigations and cases | Case-management endpoints, notes, tasks, and audit-related operations |
| Authentication and authorization | JWT-based authentication and Investigator, Supervisor, and Admin roles |
| Model intelligence | Model metrics, monitoring, sensitivity, and operational endpoints |
| Research and training | Feature engineering, model training/evaluation, temporal validation, and graph research code |
| Investigator UI | React pages for dashboard, triage, account dossiers, network workspace, and model intelligence |

Some interface functions and backend services have different persistence or release maturity. In particular, inspect the case-management and known-limitations documentation before treating browser-side working drafts as authoritative backend case records.

## Architecture

### High-level system view

```mermaid
flowchart TB
    Analyst["Investigator / Supervisor / Admin"]
    UI["React + TypeScript Workbench"]
    API["FastAPI Application"]
    Auth["JWT Authentication + RBAC"]
    Routes["Versioned API Routers"]
    Services["Domain Services"]
    Store["Serving Data + Model Artifacts"]
    DB[("SQLAlchemy Database\nPostgreSQL / SQLite WAL")]
    Research["Research & Model Pipelines"]
    Evidence["Evidence, Timeline, Graph\n& Money-flow Results"]
    Telemetry["Request Metrics & Logs"]

    Analyst --> UI
    UI --> API
    API --> Auth
    API --> Routes
    Routes --> Services
    Services --> Store
    Services --> DB
    Services --> Evidence
    Research --> Store
    API --> Telemetry
    Evidence --> UI
```

### Typical request lifecycle

1. An analyst opens the workbench and selects an account or investigation.
2. The frontend sends an HTTP request to the FastAPI service.
3. The API router applies the relevant authentication dependency and validates query/body data through Pydantic schemas.
4. A domain service retrieves serving information, model outputs, transaction/graph data, or persistent workflow records.
5. The response is serialized through the declared response schema. Privacy masking and error sanitization are applied by the relevant backend components.
6. Request identifiers, latency measurements, and operational metrics are recorded by the API middleware.

### Architectural boundaries

- **Serving data and evaluation data are separate concerns.** Do not move training labels into inference features.
- **The relational database stores application workflow state.** Analytical account, transaction, and model artifacts are loaded from configured data/model locations.
- **The frontend is an operational client, not the source of model truth.** Backend responses and the actual configured data artifacts determine what can be displayed.
- **CORS is not authentication.** API authentication and authorization are handled separately through JWT/RBAC dependencies.

## Technology stack

The following technologies are visible in the repository's source, manifests, or configuration.

| Layer | Technologies |
|---|---|
| API | Python 3.11+, FastAPI, Uvicorn, Pydantic v2, Pydantic Settings |
| Persistence | SQLAlchemy 2.x, Alembic, PostgreSQL, SQLite WAL development fallback |
| Authentication | PyJWT, pwdlib/Argon2, role-based authorization |
| API operations | SlowAPI rate limiting, Prometheus client, structured application logging |
| Data processing | NumPy, Pandas, PyArrow, DuckDB, SciPy |
| Machine learning | scikit-learn, LightGBM, XGBoost, CatBoost, Joblib |
| Graph analysis | NetworkX and repository graph services |
| Frontend | React, TypeScript, Vite, React Router, TanStack Query, Zustand |
| Visualization | Cytoscape.js, Recharts |
| Frontend styling | Tailwind CSS |
| Testing | pytest, Vitest, Testing Library, Playwright (present in frontend development dependencies) |
| Deployment | Docker, Docker Compose, PostgreSQL container |

Versions and constraints should be taken from `requirements-phase3.txt`, `pyproject.toml`, `frontend/package.json`, and the Dockerfile. The legacy `Requirements.txt` is a separate ML-oriented dependency list and is not the runtime requirements file used by the Docker image.

## Repository layout

The repository is organized around the following major areas (some generated data and model artifacts may be omitted from a Git checkout):

| Path | Responsibility |
|---|---|
| `src/main.py` | FastAPI application factory, middleware, lifecycle, and router registration |
| `src/api/` | Health endpoints and versioned API routers |
| `src/core/` | Settings, authentication, security helpers, logging, telemetry, and shared application concerns |
| `src/db/` | SQLAlchemy models and database session/engine setup |
| `src/schemas/` | Pydantic request and response contracts |
| `src/services/` | Domain services for triage, evidence, graph intelligence, money flow, investigations, monitoring, and workflow operations |
| `src/data/` | Serving-data access and analytical stores |
| `src/ml/` | Model and motif-related runtime components |
| `src/fih26_engine/` | Multi-bank feature engineering and graph/model research components |
| `src/research_engine/` | Research workflows and evaluation protocols |
| `pipelines/` | Data preparation and serving-data build pipelines |
| `configs/` | Versioned risk, motif, and prioritization policy/configuration files |
| `frontend/` | React/TypeScript investigator workbench |
| `alembic/` | Database migration environment and revisions |
| `tests/` | Backend unit, integration, API contract, security, and workflow tests |
| `docs/` | Architecture, data, scientific validation, security, audit, and release reports |
| `audit/` | Independent audit manifests, results, and verification tooling |
| `models/`, `data/`, `output/` | Runtime data/model/output locations; contents may be locally provisioned and are not necessarily versioned |

For the detailed frontend scripts and client configuration, see [frontend/README.md](frontend/README.md).

## Backend architecture

### Application entry point

- `run_server.py` starts Uvicorn and serves `src.main:app`.
- `src/main.py` creates the FastAPI app, configures middleware and exception handlers, validates production security settings, initializes the database, seeds development users when enabled, and attempts to load the account serving store.
- Interactive OpenAPI documentation is enabled outside production at `/docs` and `/redoc`.

### API routing

The versioned router is assembled in `src/api/v1/router.py`. It includes routers for:

- Authentication
- Cases
- Monitoring
- Accounts
- Entities
- Flows
- Investigations
- Risk
- Evidence
- Timeline
- Network
- Graph
- Metrics
- Operations

Health probes are registered separately under `/health`.

### Domain services

The `src/services/` package separates API transport concerns from domain operations. Key service areas include:

- `triage.py` — account triage behavior
- `evidence.py` and `evidence_ledger.py` — evidence construction and provenance
- `graph_intelligence.py` and `network.py` — relationship and network analysis
- `money_flow.py` — money-flow construction and analysis
- `case_management.py` — persistent investigation case operations
- `entity_resolution.py` — entity/counterparty resolution
- `timeline.py` — transaction timeline behavior
- `verification.py` and `replay.py` — verification and decision replay
- `monitoring.py`, `observability.py`, and `prioritization.py` — operational monitoring and prioritization

See each module and its schemas for exact inputs, outputs, and validation constraints.

## Frontend architecture

The `frontend/` directory contains the React/TypeScript workbench. Its package scripts are:

| Command | Description |
|---|---|
| `npm run dev` | Start Vite development server |
| `npm run build` | Run TypeScript project build and Vite production build |
| `npm run test` | Run Vitest |
| `npm run lint` | Run Oxlint |
| `npm run preview` | Preview the built frontend |

The checked-in frontend README describes the following user-facing areas:

- Dashboard and account triage
- Account dossier with evidence, motif, timeline, money-flow, and case-note views
- Cytoscape-based network workspace
- Case/governance workspace
- Model intelligence and monitoring views

The frontend API client is in `frontend/src/api/client.ts`. Confirm its backend base URL and any environment-specific behavior before deploying the UI outside local development.

## Detection and research components

The repository contains model and research code in `src/fih26_engine/`, `src/research_engine/`, `src/ml/`, and top-level training utilities.

The broader detection workflow represented in the repository includes:

1. Preparing structured account, customer, product, branch, and transaction inputs.
2. Engineering account-level, temporal, counterparty, and graph-derived signals.
3. Training or evaluating tabular and other model components.
4. Applying time-aware validation and leakage-isolation checks.
5. Writing inference/serving artifacts for consumption by the backend.
6. Exposing selected risk, explanation, monitoring, and model metrics through API services.

The codebase includes LightGBM, XGBoost, CatBoost, scikit-learn, PyTorch-related test coverage, and graph/research components. Do not assume every research experiment or optional model artifact is required for the basic API process; inspect the relevant pipeline entry point and artifact manifest for a particular experiment.

### Reproducibility and model claims

Model metrics in reports are tied to their dataset snapshots, validation protocols, feature versions, and evaluation scripts. They are not universal performance guarantees. Consult the relevant reports under `docs/` and the research-engine implementation before quoting a score or comparing model versions.

## Data and storage

### Application database

The database layer is implemented with SQLAlchemy. `src/db/session.py` configures:

- PostgreSQL when `DATABASE_URL` is provided.
- A local SQLite database at `data/db/mulex.db` when no database URL is set outside production.
- SQLite WAL and related pragmas for local concurrency behavior.
- Schema creation for development/test bootstrap and Alembic migrations for managed schema changes.

Production configuration requires an explicit `DATABASE_URL`.

### Analytical and serving data

The application settings define locations for:

- Serving data under `data/serving/`
- Evaluation data under `data/evaluation/`
- Model artifacts under `models/`
- Runtime output under `output/`
- Policy configuration under `configs/`

The repository's data dictionary documents the expected dataset entities and fields. Raw datasets, local caches, and binary model weights may be intentionally excluded from version control. Obtain them only from an authorized source and follow the data owner's access and handling requirements.

### Entity relationships

At a conceptual level, account/customer/branch/product metadata and account transactions are joined through their declared identifiers. Transaction counterparties are represented as relationship entities for graph and money-flow analysis. Consult [docs/data_dictionary.md](docs/data_dictionary.md) for the documented field catalog and join keys.

## API overview

The API prefix defaults to `/api/v1`. Exact request fields and response models are defined in `src/api/` and `src/schemas/`; use the running OpenAPI document as the authoritative endpoint contract for the configured checkout.

### System endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Combined application/data/model/database health |
| GET | `/health/live` | Process liveness |
| GET | `/health/ready` | Readiness checks for serving data, model artifacts, and database |

### Versioned route groups

| Router group | Prefix / area | Purpose |
|---|---|---|
| Authentication | `/api/v1/auth` | Login, current-user information, user administration |
| Accounts | `/api/v1/accounts` | Account queue and account dossier |
| Network | `/api/v1/accounts/{account_id}/network` | Bounded account-counterparty graph |
| Cases | `/api/v1/cases` | Case workflow and related operations |
| Evidence, timeline, risk | Account-scoped routes | Evidence, temporal views, and risk information |
| Graph and flows | Graph/flow routes | Graph intelligence and money-flow analysis |
| Investigations | Investigation routes | Investigation workflow operations |
| Monitoring, metrics, operations | Operational routes | Model/operational telemetry and platform operations |

Example local API documentation URL: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

> **Contract accuracy:** This overview intentionally describes router groups rather than publishing an unverified exhaustive endpoint table. The generated OpenAPI schema from the running application is the source of truth for exact paths, parameters, payloads, and status codes.

## Security and privacy

Security-relevant implementation areas include:

- JWT bearer authentication and role checks for Investigator, Supervisor, and Admin roles.
- Argon2 password hashing through `pwdlib`.
- Production validation that rejects the known development JWT secret or a signing key shorter than the configured minimum.
- Optional enforcement of authentication for analytical GET routes, enabled by default in production.
- Rate limiting through SlowAPI.
- Explicit CORS origin configuration.
- Centralized masking helpers for names, phone numbers, addresses, IP addresses, PAN-like identifiers, and geographic coordinates.
- Error-message sanitization and request IDs.
- Audit-event recording in authentication and workflow operations.

**Deployment requirements:**

- Replace all development secrets with securely generated values.
- Set `ENVIRONMENT=production` and explicitly configure `DATABASE_URL`.
- Set a strong unique `JWT_SECRET_KEY` (at least 32 characters; use a secret manager in deployed environments).
- Set `POSTGRES_PASSWORD` to a strong database credential.
- Review CORS origins and authentication enforcement for the deployment topology.
- Never commit `.env`, credentials, real customer data, or model artifacts containing sensitive information.
- Treat CORS as a browser-origin policy, not a substitute for authentication or authorization.

The presence of security helpers does not replace an independent security assessment or operational controls.

## Requirements

### Backend

- Python **3.11 or newer** (the Dockerfile uses Python 3.11).
- pip and a virtual-environment tool.
- Data and model artifacts appropriate to the workflows you intend to run.
- PostgreSQL for a PostgreSQL-backed deployment; SQLite is used as the non-production fallback when `DATABASE_URL` is unset.

The backend runtime dependency manifest is `requirements-phase3.txt`. The project also contains `pyproject.toml` and a separate legacy/model-oriented `Requirements.txt`; do not interchange these files without checking the purpose of the environment.

### Frontend

- Node.js and npm compatible with the versions required by the installed Vite/TypeScript packages.
- The frontend dependencies and scripts are declared in `frontend/package.json`.

## Local development

### 1. Clone and enter the repository

```bash
git clone https://github.com/dhanusharer/Fintech.git
cd Fintech
```

For a fork-based contribution, clone your fork URL instead and configure the original repository as `upstream`.

### 2. Create a Python environment

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

### 3. Install backend dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-phase3.txt
```

### 4. Configure environment variables

```bash
# macOS / Linux
cp .env.example .env

# Windows PowerShell
Copy-Item .env.example .env
```

Edit `.env` before running in a shared or production-like environment. See [Environment configuration](#environment-configuration).

### 5. Start the backend

```bash
python run_server.py
```

The default local address is [http://127.0.0.1:8000](http://127.0.0.1:8000). In non-production environments, interactive API docs are available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

The application startup initializes the configured database, optionally seeds development users when enabled and the user table is empty, and attempts to load the serving account store. A successful process start does not necessarily mean all analytical data/model artifacts are ready; inspect `/health/ready`.

### 6. Start the frontend

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

The frontend README documents the expected local Vite URL as [http://127.0.0.1:5173](http://127.0.0.1:5173). Confirm the effective Vite port and API URL in the running environment.

### 7. Build and test the frontend

```bash
cd frontend
npm run build
npm run test
npm run lint
```

## Environment configuration

Copy `.env.example` to `.env` and set values appropriate to your environment.

| Variable | Purpose | Notes |
|---|---|---|
| `ENVIRONMENT` | Runtime environment | Use `development` locally; production changes security behavior |
| `DEBUG` | Debug/reload behavior | Keep disabled in production |
| `LOG_LEVEL` | Logging verbosity | Example: `INFO` |
| `HOST`, `PORT` | Backend bind address | Docker sets host to `0.0.0.0` |
| `API_PREFIX` | Versioned API prefix | Defaults to `/api/v1` |
| `DATABASE_URL` | SQLAlchemy connection string | Required in production; PostgreSQL recommended |
| `POSTGRES_USER` | Docker PostgreSQL user | Used by Compose |
| `POSTGRES_PASSWORD` | Docker PostgreSQL password | Required by Compose; replace the example |
| `POSTGRES_DB` | Docker PostgreSQL database | Used by Compose |
| `JWT_SECRET_KEY` | JWT signing secret | Use a unique secret of at least 32 characters |
| `JWT_ALGORITHM` | JWT signing algorithm | Template default is `HS256` |
| `JWT_EXPIRE_MINUTES` | Token lifetime | Template default is 480 minutes |
| `AUTH_ENFORCE_READ_ENDPOINTS` | Protect analytical GET routes | Production defaults to enforced unless explicitly overridden |
| `BOOTSTRAP_DEV_USERS` | Seed development accounts | Non-production only |
| `RATE_LIMIT_ENABLED` | Enable rate limiting | Template default is enabled |
| `RATE_LIMIT_HEAVY_PER_MINUTE` | Heavy-route rate limit | Template default is `60/minute` |
| `MASK_PII` | PII masking setting | Template default is enabled |
| `CORS_ALLOWED_ORIGINS` | Allowed browser origins | Comma-separated explicit origins |
| `CORS_ALLOW_CREDENTIALS` | CORS credential behavior | Do not combine wildcard origins with credentials |

The application settings in `src/core/config.py` are authoritative for defaults and behavior. The example environment file is a template, not a secret store.

### Development users

The authentication module contains local development seed identities and passwords. They are for local development only and must never be reused in shared, staging, or production environments. Disable development-user bootstrapping where appropriate and create controlled accounts through the intended administrative workflow.

## Database migrations

Alembic is configured through `alembic.ini` and the `alembic/` directory.

Common migration commands:

```bash
# Show the current database revision
alembic current

# Apply migrations
alembic upgrade head

# Show migration history
alembic history
```

Ensure that `DATABASE_URL` points to the intended database before running migration commands. Back up important databases before applying schema changes. Development startup also contains a schema bootstrap path; use the migration history and deployment procedure to manage persistent environments consistently.

## Docker deployment

The repository includes a Dockerfile and Docker Compose configuration for a PostgreSQL-backed backend stack.

1. Copy the environment template.
2. Set strong `POSTGRES_PASSWORD` and `JWT_SECRET_KEY` values.
3. Start the services.

```bash
cp .env.example .env
docker compose up --build
```

Compose defines:

- **postgres** — PostgreSQL 16 Alpine with a persistent named volume and readiness health check.
- **backend** — the FastAPI service, built from the repository Dockerfile, dependent on PostgreSQL health.

The Dockerfile installs `requirements-phase3.txt`, exposes port 8000, applies Alembic migrations at container start, and launches `run_server.py`. The Compose file mounts selected data, model, output, and configuration directories from the host. Supply the required data/model artifacts and verify their access permissions before expecting readiness checks to pass.

The Compose file does not define the React frontend as a container service; run/build the frontend separately or provide your own deployment configuration.

## Testing and quality checks

The repository includes backend tests under `tests/`, including coverage for:

- API contracts and pagination
- Authentication and role-based access control
- Evidence provenance and observability
- Graph, entity-resolution, and money-flow behavior
- Decision replay and verification
- Temporal/model pipeline and leakage controls
- Case and investigation workflows

Run the backend suite from the repository root:

```bash
python -m pytest tests/ -v
```

Run frontend checks from `frontend/`:

```bash
npm run test
npm run build
npm run lint
```

Additional research, browser, or benchmark scripts may require optional datasets, model artifacts, browser installations, or other local resources. Inspect each script's arguments and prerequisites before running it. A test directory existing in the repository is not evidence that every test has been executed successfully in your environment.

## Operational notes and limitations

- **Data and model files:** Large source datasets, generated features, model weights, and outputs may be excluded from Git. Obtain approved data/artifacts separately.
- **Readiness:** `/health/ready` checks serving data, required model files, and database connectivity. A process that responds to `/health/live` can still be analytically unready.
- **Authentication:** Analytical read-route enforcement defaults to production behavior; local development may allow unauthenticated reads depending on settings. Do not expose a development deployment to untrusted networks.
- **Case workflow maturity:** Some frontend case-note experiences are documented as local working drafts in project audit/limitation material. Confirm which workflows are backed by persistent API records before relying on them for institutional or statutory record-keeping.
- **Model evaluation:** Scores depend on dataset snapshots and validation protocols. Review scientific validation and leakage reports for context.
- **Production use:** Complete security, privacy, data-governance, deployment, monitoring, and model-risk reviews before handling real customer information or using model outputs in operational decisions.

Useful technical documents:

- [Data dictionary](docs/data_dictionary.md)
- [Final known limitations](docs/final_known_limitations.md)
- [Final release readiness report](docs/final_release_readiness_report.md)
- [Final scientific validation report](docs/final_scientific_validation_report.md)
- [Final security and privacy checklist](docs/final_security_privacy_checklist.md)
- [Frontend README](frontend/README.md)

## Contributing

Contributions should be small, reviewable, and supported by tests or documentation.

1. Fork the repository.
2. Clone your fork and add the original repository as `upstream`.
3. Create a focused feature or documentation branch.
4. Keep changes scoped to the contribution.
5. Run relevant tests and checks.
6. Commit with a descriptive message.
7. Push to your fork and open a Pull Request against the original repository's `main` branch.

Example:

```bash
git remote add upstream https://github.com/dhanusharer/Fintech.git
git fetch upstream
git checkout -b docs/your-change upstream/main

# Make your changes and run the relevant checks

git add README.md
git commit -m "docs: improve project documentation"
git push -u origin docs/your-change
```

In a Pull Request, explain the motivation, summarize the changes, list verification performed, and disclose any limitations or unverified steps. Do not include secrets, private datasets, generated caches, or unrelated formatting changes.

## License

No license file was confirmed during this documentation pass. Until a license is added by the repository maintainers, do not assume the project is available for unrestricted reuse, redistribution, or modification.