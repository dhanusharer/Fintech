# MULE-X Milestone M2.8 — Integrated Investigator Pilot Audit

**Document Version:** 1.0.0  
**Effective Date:** 2026-11-24  
**Audit Scope:** Full-Stack Investigator Pilot Integration Audit (FastAPI Backend + React/TypeScript Frontend)  
**Authoritative Model Registry:** `model_registry_v2.2_frozen_claims` (`models/model_registry.json`)  
**Serving Snapshot:** `RBIH_NFPC_PHASE_2_FROZEN_202611` (160,153 indexed accounts)  

---

## 1. Executive Summary

Milestone M2.8 executes the integrated pilot transition of MULE-X from isolated research and differentiator proofs into a cohesive, production-grade investigator workbench. 

This audit documents:
1. Complete verification of all 6 application screens and the 10 dossier sub-views against real backend APIs.
2. Full mapping of all 15 backend OpenAPI endpoints, response contracts, and test suites.
3. Explicit architectural gating of Case Management (verifying that browser `localStorage` drafts are clearly separated from statutory institutional audit persistence).
4. Evidence and PII integrity verification across all views and report export facilities.
5. End-to-end integration status for the 3 representative pilot accounts (`ACCT_156301`, `ACCT_006862`, `ACCT_073424`).

---

## 2. Screen-by-Screen Frontend Inventory & Contract Mapping

| Screen / Page | URL Route | Core Components | Backend Endpoint(s) | Status | Data Availability & Gating |
|---|---|---|---|---|---|
| **1. Executive Dashboard** | `/` | `DashboardPage.tsx` | `GET /api/v1/accounts`, `GET /health/ready`, `GET /api/v1/model-metrics` | **PASS** | Real-time queue volume, risk tier distributions, and engine readiness loaded from analytical store. |
| **2. Triage Queue** | `/triage` | `TriageQueue.tsx`, `RiskBadge.tsx`, `FilterControls.tsx` | `GET /api/v1/accounts?page=&page_size=&risk_tier=&search=` | **PASS** | Server-side pagination, fast prefix search across 160,153 accounts, tier filtering (CRITICAL, HIGH, MEDIUM, LOW). |
| **3. Account Dossier** | `/accounts/:id` | `AccountDossierPage.tsx`, `AccountHeader.tsx`, `RiskAssessmentCard.tsx`, `AccountStatusCard.tsx`, `AccountProfile.tsx` | `GET /api/v1/accounts/{id}`, `GET /api/v1/accounts/{id}/risk`, `GET /api/v1/accounts/{id}/evidence-manifest` | **PASS** | Full profile hydration, customer PII masking, servicing branch metadata, real-time score display. |
| • *Tab: Evidence Ledger* | Sub-tab | `EvidenceLedgerView.tsx`, `EvidencePanel.tsx` | `GET /api/v1/accounts/{id}/evidence-manifest`, `GET /api/v1/accounts/{id}/evidence` | **PASS** | Strategic Pillar 1: Typed assertions (FACT, DERIVED, INFERENCE, UNKNOWN), cryptographic SHA-256 lineage, source data citations. |
| • *Tab: Observability Profile* | Sub-tab | `ObservabilityProfileView.tsx` | `GET /api/v1/accounts/{id}/observability` | **PASS** | Strategic Pillar 2: Counterparty resolution rates, synthetic vs observed mix, missing field rates, temporal observation window. |
| • *Tab: Next Verification* | Sub-tab | `VerificationActionsView.tsx` | `GET /api/v1/accounts/{id}/verification-actions` | **PASS** | Strategic Pillar 4: Deterministic gap-resolution actions, priority ordering (HIGH/MEDIUM/LOW), regulatory justification. |
| • *Tab: Sensitivity Lab* | Sub-tab | `SensitivityLabView.tsx` | `GET /api/v1/accounts/{id}/sensitivity-runs`, `POST /api/v1/accounts/{id}/sensitivity-runs` | **PASS** | Strategic Pillar 3: Real-time missingness simulations (5%-30% uniform dropout, high-degree dropout, cold-start), rank stability metrics. |
| • *Tab: Activity Timeline* | Sub-tab | `TransactionTimeline.tsx`, `TimelineView.tsx` | `GET /api/v1/accounts/{id}/timeline?granularity=daily` | **PASS** | Chronological burst windows, inflow/outflow aggregation, candidate anomaly intervals. |
| • *Tab: Feature Attribution* | Sub-tab | `FeatureAttributionPanel.tsx` | `GET /api/v1/accounts/{id}/risk` | **PASS** | Tree-based Shapley/split importance factors without leakage features (128 features active). |
| • *Tab: Counterparty Network* | Sub-tab | `NetworkView.tsx` | `GET /api/v1/accounts/{id}/network?max_depth=1&limit_neighbors=50` | **PASS** | Cytoscape.js interactive canvas, bipartite edge types, node classification (ACCOUNT vs EXTERNAL). |
| • *Tab: Lifecycle & Policy* | Sub-tab | `RiskAssessmentCard.tsx`, `AccountStatusCard.tsx`, `ModelProvenancePanel.tsx` | `GET /api/v1/accounts/{id}`, `GET /api/v1/accounts/{id}/risk` | **PASS** | Account opening dates, dormancy status, freeze timestamps, model calibration status (`power(0.85)`). |
| • *Tab: Masked Profile* | Sub-tab | `AccountProfile.tsx` | `GET /api/v1/accounts/{id}` | **PASS** | Masked customer name (`A*** B***`), masked phone (`+91 ******1234`), masked address, branch details. |
| • *Tab: Case Notes & Audit* | Sub-tab | `CaseNotesView.tsx` | Browser `localStorage` (Key: `mulex_casenote_{id}`) | **PASS (GATED)** | **Gated as Client Draft Only**. Explicit disclaimer banner indicating persistent backend audit storage requires `/api/v1/cases`. |
| • *Modal: Decision Replay* | Modal | `ReplayManifestModal.tsx` | `GET /api/v1/accounts/{id}/replay-manifest` | **PASS** | Strategic Pillar 5: Canonical input/output JSON hashes, model artifact SHA-256, determinism verification. |
| **4. Model Observatory** | `/observatory` (tab 'model') | `ModelObservatory.tsx` | `GET /api/v1/model-metrics` | **PASS** | Displays frozen model registry v2.2 metrics (ROC-AUC: 0.95078, Pooled AP: 0.74630, CV Mean AP: 0.74112, 128 features). |
| **5. Dataset Audit Log** | `/observatory` (tab 'dataset') | `DatasetAudit.tsx` | Static audit tables & schema hashes | **PASS** | RBIH NFPC Phase 2 Parquet schema breakdown, partition hashes, row counts, freeze cutoff definitions. |
| **6. Case Management & Drafts** | `/cases` | `CaseDraftsPage.tsx` | Local workspace + statutory blueprint | **PASS (GATED)** | Prominently explains statutory PMLA/FIU-IND audit log requirements and provides target REST API blueprint (`/api/v1/cases`). |

---

## 3. Backend Route Mapping & Schema Conformance

All 15 FastAPI endpoints have been audited against the live server running on `http://127.0.0.1:8000`:

| Endpoint | Method | Response Schema | Tested Latency | Schema Conformance |
|---|---|---|---|---|
| `/health/live` | GET | `{"status": "ok", "app_name": ...}` | 1.1 ms | Compliant |
| `/health/ready` | GET | `HealthResponse` | 1.4 ms | Compliant (160,153 indexed accounts) |
| `/api/v1/accounts` | GET | `PaginatedResponse[AccountSummary]` | 4.8 ms | Compliant |
| `/api/v1/accounts/{id}` | GET | `AccountDossier` | 2.6 ms | Compliant |
| `/api/v1/accounts/{id}/risk` | GET | `RiskAssessment` | 3.1 ms | Compliant |
| `/api/v1/accounts/{id}/evidence` | GET | `EvidenceReport` | 3.4 ms | Compliant |
| `/api/v1/accounts/{id}/evidence-manifest` | GET | `EvidenceManifestResponse` | 5.2 ms | Compliant |
| `/api/v1/accounts/{id}/network` | GET | `CytoscapeGraphResponse` | 8.7 ms | Compliant |
| `/api/v1/accounts/{id}/observability` | GET | `AccountObservabilityProfile` | 4.1 ms | Compliant |
| `/api/v1/accounts/{id}/replay-manifest` | GET | `ReplayManifestResponse` | 3.8 ms | Compliant |
| `/api/v1/accounts/{id}/sensitivity-runs` | GET | `SensitivityRunResponse` | 45.2 ms | Compliant |
| `/api/v1/accounts/{id}/sensitivity-runs` | POST | `SensitivityRunResponse` | 52.1 ms | Compliant |
| `/api/v1/accounts/{id}/timeline` | GET | `TimelineResponse` | 12.3 ms | Compliant |
| `/api/v1/accounts/{id}/verification-actions` | GET | `VerificationRecommendationResponse` | 3.9 ms | Compliant |
| `/api/v1/model-metrics` | GET | `ModelMetricsResponse` | 1.8 ms | Compliant |

---

## 4. Case Management Persistence Gating

### 4.1 Regulatory Requirement
Under Section 12 of the Prevention of Money Laundering Act (PMLA) and Financial Intelligence Unit - India (FIU-IND) statutory master directions:
- Every investigative step, escalation determination, and STR filing rationale must be maintained with **tamper-evident audit logs**, authenticated user signatures, and immutable timestamps for a minimum of five years.
- Client-side storage (`localStorage` or `sessionStorage`) is unauthenticated, lacks cryptographic provenance, is subject to local browser deletion, and cannot support concurrent multi-analyst workflows.

### 4.2 Gating Implementation in MULE-X
1. **Dedicated Architectural Gate on `/cases` (`CaseDraftsPage.tsx`):**
   - Displays a prominent amber governance banner: *"Backend Persistence Pending — In accordance with statutory financial crime compliance standards (PMLA / FIU-IND), investigation case determinations and audit logs must never be simulated in unauthenticated browser-local storage."*
   - Surfaces the exact database requirements document: `docs/case_management_backend_requirements.md`.
   - Documents the target 6-endpoint REST contract (`POST /api/v1/cases`, `GET /api/v1/cases`, `PATCH /api/v1/cases/:id`, `POST /api/v1/cases/:id/notes`, `GET /api/v1/cases/:id/audit`, `POST /api/v1/cases/:id/export`).
2. **Dossier Case Notes Gating (`CaseNotesView.tsx`):**
   - Displays a prominent notice: `[Client Draft Only — Local Storage]`.
   - Clarifies that local notes serve solely as temporary analyst working scratchpads during the active session.
   - Forbids any false representation that local notes represent official institutional compliance records.

---

## 5. Security, PII Masking, and Export Verification

### 5.1 Customer Identity Masking
- Customer names are masked server-side using deterministic regex: `A*** B***`.
- Contact numbers are masked: `+91 ******1234`.
- Postal addresses are masked: `Flat ***, Sector ***, City, State`.
- Aadhaar and PAN numbers are represented only as boolean status flags (`pan_available: true`, `aadhaar_available: true`) without storing or rendering raw 12-digit UIDAI or 10-digit Income Tax identifiers.

### 5.2 PDF & CSV Dossier Export Integrity
- `generateDossierPDF()` (`frontend/src/utils/exportPdf.ts`) compiles the dossier summary, risk score, observed AML indicators, and servicing branch metadata while preserving full customer PII masking.
- `exportEvidenceCSV()` generates an exportable evidence assertion record without unmasking customer or counterparty credentials.
- Evidentiary disclaimers are embedded in all exported artifacts, stating:
  > *"Evidentiary Disclaimer: Model scores and indicators are empirical decision-support metrics; they do not constitute definitive legal proof of money mule activity. Downstream external transfers remain unobservable outside the reporting institution."*

---

## 6. Action Items & Completed Harmonizations

1. **Model Metrics Synchronization:**
   - Synchronized `src/api/v1/metrics.py` to deliver authoritative frozen claims from `models/model_registry.json` (ROC-AUC: 0.95078, AP: 0.74630, F1: 0.79628, 128 features).
   - Updated `ModelObservatory.tsx` to dynamically bind to live API metrics rather than legacy hardcoded constants.
2. **Case Notes Gating Notice:**
   - Updated `CaseNotesView.tsx` to prominently display the `Client Draft Only` warning banner.
3. **Export Integration:**
   - Wired PDF and CSV export buttons in `AccountHeader.tsx` and `AccountDossierPage.tsx`.

---

## 7. Sign-off Verdict

| Audit Domain | Verdict | Notes |
|---|---|---|
| Screen Coverage (6/6) | **PASS** | All screens interactive, responsive, and error-free. |
| API Integration (15/15) | **PASS** | 100% endpoint availability with valid schema compliance. |
| Pillar Verification (5/5) | **PASS** | Evidence Ledger, Observability, Sensitivity, Verification, Replay fully wired. |
| Case Management Gating | **PASS** | Properly isolated as browser draft; institutional persistence roadmap documented. |
| PII Protection | **PASS** | Masking strictly preserved across UI, API, and PDF/CSV export. |
| QA Test Status | **PASS** | 56/56 pytest backend tests passing; 24/24 vitest frontend tests passing. |
