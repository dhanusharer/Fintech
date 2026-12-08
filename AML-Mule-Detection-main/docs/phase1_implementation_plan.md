# MULE-X Phase 1 Implementation Plan

**Objective:** Implement Phase 1: Backend Foundation & Data API Layer  
**Target Completion:** Production-Ready Baseline  
**Governing Standard:** Correctness, Traceability, PII Protection, Bounded-Memory Execution

---

## 1. Roadmap & Milestone Sequence

```mermaid
flowchart TD
    M1["Milestone 1: Inspection & Readiness Docs\n(Completed)"] --> M2["Milestone 2: Core Infra & Contracts\n(pydantic-settings, schemas, logging, errors)"]
    M2 --> M3["Milestone 3: Serving Data Preparation\n(pipelines/build_serving_data.py -> data/serving/)"]
    M3 --> M4["Milestone 4: Data Access Layer\n(src/data/store.py & transactions.py)"]
    M4 --> M5["Milestone 5: Domain Services\n(triage, evidence, timeline, network)"]
    M5 --> M6["Milestone 6: FastAPI Application & Routers\n(API v1, Swagger, Health probes)"]
    M6 --> M7["Milestone 7: Test Suite & Performance Benchmarks\n(Unit, Integration, Contract, Security tests)"]
```

---

## 2. Detailed Milestone Specifications

### Milestone 2: Core Configuration, Schemas & Risk Policy
* Create `src/core/config.py`: Environment-driven settings with `pydantic-settings` (data paths, model paths, logging level, PII masking toggles, API prefix).
* Create `src/core/logging.py`: Structured logging formatting with execution timing and sensitive data masking.
* Create `src/core/exceptions.py`: Custom domain exceptions with uniform HTTP status mapping.
* Create `src/core/risk_policy.py` & `configs/risk_policy.yaml`: Versioned risk policy. Decouples raw model scores from risk tiers (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`) without hardcoding arbitrary boundaries.
* Create `src/schemas/`:
  * `account.py`: `AccountSummary`, `AccountDossier` (centralized PII masking for names, phone, address).
  * `risk.py`: `RiskAssessment` (score, tier, model version, policy version, scoring timestamp).
  * `evidence.py`: `InvestigativeIndicator`, `EvidenceReport` (provenance, rule versions, observed values).
  * `timeline.py`: `TimelineBucket`, `TimelineResponse`, `AnomalyCandidateWindow`.
  * `graph.py`: `CytoscapeNode`, `CytoscapeEdge`, `CytoscapeGraphResponse`.
  * `metrics.py`: `ModelMetricsResponse`, `HealthResponse`.

### Milestone 3: Serving Data Generation Pipeline
* Implement `pipelines/build_serving_data.py`:
  * Materializes `data/serving/account_dimension.parquet`: Inner join of `accounts` (160,153) + `linkage` + `customers` + `demographics` + `accounts-additional` + `branch`.
  * Computes or loads precomputed ensemble predictions from `models/` into `data/serving/account_predictions.parquet`.
  * Extracts precomputed behavioral indicators into `data/serving/account_evidence.parquet`.
  * Isolates `data/evaluation/train_labels.parquet` so training labels cannot leak into inference features.

### Milestone 4: Analytical Store & Transaction Data Access
* Implement `src/data/store.py`: Loads the compact `account_dimension.parquet` (~40 MB) and predictions into memory at startup. Provides $<10\text{ms}$ index lookups.
* Implement `src/data/transactions.py`: PyArrow streaming reader that takes `account_id`, pushes down projection and filter across transaction partitions, and retrieves chronological transaction rows in bounded memory.

### Milestone 5: Domain Services Layer
* `src/services/triage.py`: Sorting, searching, and filtering of accounts by risk tier, branch, and status.
* `src/services/evidence.py`: Generates structured indicators (`structuring_like_pattern`, `rapid_pass_through_indicator`, `dormancy_burst_indicator`, `fan_in_out_indicator`) with explicit thresholds and limitations.
* `src/services/timeline.py`: Aggregates transactions into daily/weekly buckets; detects candidate anomaly burst windows.
* `src/services/network.py`: Constructs a bounded Cytoscape-compatible bipartite network (`AccountNode` $\leftrightarrow$ `CounterpartyNode`) with edge amounts, transaction count weights, and direction.

### Milestone 6: FastAPI REST API
* `src/api/v1/accounts.py`: `GET /api/v1/accounts`, `GET /api/v1/accounts/{account_id}`.
* `src/api/v1/risk.py`: `GET /api/v1/accounts/{account_id}/risk`.
* `src/api/v1/evidence.py`: `GET /api/v1/accounts/{account_id}/evidence`.
* `src/api/v1/timeline.py`: `GET /api/v1/accounts/{account_id}/timeline`.
* `src/api/v1/network.py`: `GET /api/v1/accounts/{account_id}/network`.
* `src/api/v1/metrics.py`: `GET /api/v1/model-metrics`.
* `src/api/health.py`: `GET /health/live`, `GET /health/ready`.
* `src/main.py`: Application factory, CORS middleware, global exception handlers.

### Milestone 7: Automated Test Suite & Benchmarking
* Unit tests for config, PII masking, schemas, and risk policy.
* Integration tests for store lookups and PyArrow transaction streaming.
* Contract tests validating OpenAPI schema and HTTP status codes.
* Security tests verifying PII masking and label isolation.
* Performance benchmark script measuring latency (P50, P95, P99) and memory usage.

---

## 3. Definition of Done Checklist

- [x] Dataset inventory, referential integrity, and join coverage audited.
- [x] Four foundation documents written and committed to `docs/`.
- [ ] Core configuration and Pydantic v2 schemas implemented.
- [ ] Serving data materialized and isolated from evaluation labels.
- [ ] In-memory account store and PyArrow transaction streamer operational.
- [ ] Triage, evidence, timeline, and network services operational.
- [ ] FastAPI v1 endpoints and Swagger docs accessible at `/docs`.
- [ ] Automated test suite (unit, integration, contract, security) passing 100%.
- [ ] Performance benchmarks recorded and documented.
