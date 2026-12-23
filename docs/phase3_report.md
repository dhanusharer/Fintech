# MULE-X — Phase 3 Architecture, Implementation & Verification Report
## Advanced Intelligence, Investigation & Production Expansion (Workstreams 1–10)

**Status:** **`PHASE 3 IMPLEMENTED & VERIFIED`**

---

## 1. Executive Summary

Phase 3 transforms MULE-X (`v3.0.0`) from an unauthenticated single-account analytical workbench into an integrated, persistent, security-hardened financial crime investigation platform across **all ten workstreams (Stages 3.0 + 3A–3J)** while strictly preserving all **11 protected GBDT/serving artifacts**, `configs/motif_rules_v1.yaml`, and `data/temporal_sequences_v1/`.

---

## 2. Workstream Implementation Matrix

| Stage | Workstream | Primary Backend Modules | Primary Frontend / Ops |
|---|---|---|---|
| **3.0** | Security, RBAC & DB Persistence (WS10 Core) | `src/db/{session,models}.py`, `alembic/`, `src/core/{auth,audit,rate_limit}.py`, `src/api/v1/auth.py` | `LoginPage.tsx`, `auth-store.ts`, `docker-compose.yml` (`postgres:16-alpine`), `pyproject.toml`, `.venv-phase3` |
| **3A** | Graph Intelligence Engine (WS1) | `src/ml/graph/edge_index_builder.py`, `src/services/graph_intelligence.py`, `src/api/v1/graph.py` | `data/graph_v1/` (`397,875,323` txns indexed -> `5,608,271` edges), `MoneyFlowTab.tsx` |
| **3B** | Counterparty Identity Resolution (WS3) | `src/services/entity_resolution.py`, `src/schemas/entity_resolution.py`, `src/api/v1/entities.py` | Uncertainty-preserving 5-class taxonomy + manual audit verification |
| **3C** | Money Flow Tracing Engine (WS2) | `src/services/money_flow.py`, `src/schemas/money_flow.py`, `src/api/v1/flows.py` | Causal multi-hop path reconstruction + fungibility attribution tiers |
| **3D–3E** | Evidence-to-Decision & Prioritization (WS5, WS7) | `src/services/{investigation_package,prioritization}.py`, `configs/prioritization_policy_v1.yaml`, `src/api/v1/investigations.py` | Dynamic `TriageQueue.tsx` (`/api/v1/policy`), explicit `EvidenceConflictItem` surfacing |
| **3F** | Case Management & Decision Replay (WS8) | `src/services/case_management.py`, `src/schemas/cases.py`, `src/api/v1/cases.py` | Persistent `CaseDraftsPage.tsx` & `CaseNotesView.tsx` replacing browser `localStorage` |
| **3G** | Advanced Model Evaluation (WS4) | `src/ml/evaluation/benchmark_suite.py`, `scripts/run_phase3_model_eval.py`, `/api/v1/model-metrics/benchmark` | `ModelObservatory.tsx` cross-modal benchmark table (`96,091` accts) |
| **3H** | Dual Visibility Sensitivity (WS6) | `src/services/sensitivity.py`, `scripts/run_phase3_sensitivity_cohort.py` | `AccountDossierPage.tsx` (`Run Real GBDT Re-Scoring`), DB-persisted runs |
| **3I** | Model Monitoring & Drift (WS9) | `src/services/monitoring.py`, `src/api/v1/monitoring.py`, `scripts/compute_phase3_drift_baseline.py` | `ModelObservatory.tsx` PSI/KS/JSD drift table & alert acknowledgement |
| **3J** | Telemetry, Masking & Backups (WS10 Final) | `src/core/telemetry.py` (`/metrics`), `src/services/enrichment_masking.py`, `scripts/backup_phase3_db.py` | `docs/phase3_operations_runbook.md` |

---

## 3. Verified Analytical & Empirical Outputs

### 3.1 DuckDB Full-Corpus Graph Index (`data/graph_v1/`)
Built out-of-core across all `396` transaction partitions in **`507.004s`**:
- **Scanned:** `397,875,323` transactions (`356` post-cutoff rows `> 2025-06-30T23:59:59Z` excluded; `4,855,825` `BANK_INTEREST` postings separated; `1,960,227` negative postings isolated without `.abs()`).
- **Graph Footprint:** `5,608,271` directed edges (`239.41 MB`), `160,153` accounts, `140,956` counterparties (`3.27 MB` lookup table), `contains_target_labels: false`.
- **Counterparty Taxonomy Breakdown:** `105,683` `DOMESTIC_EXTERNAL_COUNTERPARTY`, `27,446` `VERIFIED_INTERNAL_ACCOUNT`, `1,000` `FOREIGN_COUNTERPARTY`, `6,827` `UNRESOLVED_INTERNAL_LOOKING`.

### 3.2 Stage 3G Unified 96,091-Account OOF Model Benchmark (`output/evaluation_v2/benchmark_summary.json`)
Evaluated strictly within identical 5 customer-grouped folds (`2,683` positives, prevalence `0.027921`; **no untouched labelled holdout split**):

| Model Variant | Pooled AP | Pooled ROC-AUC | P@2500 / R@2500 | FP/1000 (`@0.50`) | Brier / 10-bin ECE |
|---|---:|---:|---:|---:|---:|
| **Frozen GBDT OOF** | `0.746302` | `0.950779` | `0.8100` / `0.7548` | `8.149` (`783` FP) | `0.012351` / `0.038698` |
| **Temporal Transformer (Raw)** | **`0.765911`** | `0.951398` | `0.8400` / `0.7827` | `4.548` (`437` FP) | Withheld (Uncalibrated) |
| **Temporal Transformer (Fold-Local Platt OOF)** | **`0.765911`** | `0.951398` | `0.8400` / `0.7827` | `4.517` (`434` FP) | `0.007214` / **`0.000178`** |
| **Meta-Fusion (`GBDT + Transformer` OOF)** | `0.762559` (Mean Fold `0.769105`) | **`0.952814`** | **`0.8464` / `0.7887`** | **`4.402`** (`423` FP) | **`0.007212`** / `0.001268` |

- Top-3,000 alert recall rises from **`0.8390`** (`2,251` positives, GBDT) to **`0.9053`** (`2,429` positives, Meta-Fusion), while false positives at `0.50` drop from `783` to `423`.

### 3.3 Stage 3H Dual-Dimension Sensitivity & Stage 3I Drift Baseline
- **Structural vs. Predictive Separation (`src/services/sensitivity.py`):** Default `rescore_ml=False` strictly preserves `STRUCTURAL_NETWORK_ONLY` (`ml_model_rescored=False`). Interactive `rescore_ml=True` and the 500-account cohort script (`output/sensitivity_v2/cohort_sensitivity_summary.json`) perturb transaction-derived features using empirical edge/volume/degree retention and re-run the frozen 5-fold GBDT ensemble (`AP delta`: `-0.0218` at `10%` random masking, `-0.0408` at `20%` random, `-0.0576` at `20%` degree-biased, `-0.0800` at `40%` severe loss; baseline cohort reflects deployed ensemble fit rather than strict OOF).
- **Drift Observatory (`output/monitoring_v1/drift_report.json`):** Temporal cohort check (`opening<=2023` vs `opening>=2024`) yields `overall_status: WATCH` across `4` tracked distributions (`PSI`, `KS`, `JSD`), persisted in `monitoring_alerts`.

---

## 4. Known Scope Boundaries & Governance Disclosures
1. Internal 5-fold customer-grouped CV only (`343` customer bridges); `64,062` `test_accounts` remain untouched and unlabelled.
2. External `CP_*` endpoints (`~75.7%` of counterparties) and `6,827` `UNRESOLVED_INTERNAL_LOOKING` IDs remain unobservable past the bank boundary (`AMBIGUOUS_FLOW`).
3. Interactive Playwright browser E2E against live running Docker containers was not executed in this verification pass (React `oxlint`, `vitest`, `tsc -b && vite build`, FastAPI `TestClient` integration tests, Alembic migration, backup verification, and full pytest suites were executed directly).
