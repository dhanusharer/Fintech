# MULE-X Phase 2.1 — Frontend Architecture Review & Gap Analysis

**Document Version:** 2.1.0  
**Date:** November 23, 2026  
**Author:** Principal Frontend Architect & Financial Crime Product Engineer  
**Target Systems:** MULE-X Analytical Engine (`FastAPI v1.2.0`) & Frontend Workbench (`React 18 + Vite`)

---

## 1. Executive Review & System Context

MULE-X is built upon the frozen **RBIH NFPC Phase 2** dataset, encompassing:
- **160,153 verified accounts**
- **397,800,000 transactions** distributed across 396 parquet partitions
- **140,957 distinct counterparty identifiers**
- Heterogeneous graph topology (`ACCOUNT`, `UNRESOLVED_ACCOUNT_ENDPOINT`, `EXTERNAL_COUNTERPARTY`, `FOREIGN_COUNTERPARTY`)

The FastAPI backend serves as the **sole authoritative source of truth** for:
1. Model risk scores and risk tiers
2. Point-in-time behavioral AML evidence and rule calibrations
3. Transaction timelines and aggregation buckets
4. Bounded graph relationships and node classifications

The frontend must **never independently fabricate, extrapolate, or reinterpret** these values.

---

## 2. Comprehensive Architectural Gap Analysis

The following matrix identifies discrepancies between theoretical blueprints and actual backend/frontend realities, with prioritized corrections for Phase 2.1:

| Area | Existing Implementation | Gap | Proposed Correction | Priority |
| :--- | :--- | :--- | :--- | :---: |
| **API Type Safety** | Hand-crafted TypeScript interfaces in `types/index.ts` | Prone to drift from backend Pydantic models; risk of runtime deserialization mismatches | Auto-generate types from live `openapi.json` using `openapi-typescript` (`src/types/api.d.ts`) | **P0** |
| **Data Fetching & State** | Direct `axios` calls inside individual component `useEffect` hooks | No automated caching, background revalidation, query deduplication, or request cancellation; prop-drilling | Migrate to **TanStack Query (React Query v5)** with unified query keys and dedicated API client | **P0** |
| **Client UI State** | Ad-hoc `useState` per page; URL search params loosely synced | Inconsistent filter persistence across navigation; lack of global search state | Introduce **Zustand** store for triage filters, active drawer state, and user theme selection | **P0** |
| **Triage Data Volume** | Client table requests pagination with fixed page sizes | Risk of attempting full 160k dataset transfer if misconfigured | Enforce server-side pagination (`page`, `page_size`, `risk_tier`, `search`); debounce search input (350ms) | **P0** |
| **Case Management** | Local browser `localStorage` notes | LocalStorage is non-collaborative, unauthenticated, non-persisted, and non-compliant with audit standards | Formally decouple: label local notes as "Local Draft / Session Prototype" and document backend requirements in `docs/case_management_backend_requirements.md` | **P1** |
| **Information Architecture** | 4 tabs with direct navigation | Missing high-level overview dashboard; confusing train/test cohort filters in analyst triage | Build dedicated `/dashboard` overview screen; isolate train/test split info to restricted view | **P1** |
| **Heterogeneous Graph** | Hardcoded bipartite assumptions in preliminary docs | Backend data includes verified internal account-to-account edges and unmapped endpoints | Graph visualizer must explicitly render heterogeneous node taxonomy and state observation boundaries | **P1** |
| **Model Metrics Representation** | Static cards in preliminary design | Overfitting risk; power transform calibration needs clear validation protocol badges | Pull metrics dynamically from `/api/v1/model-metrics`; display explicit verification statuses | **P1** |
| **Export Integrity** | Client-side jsPDF generator | Client PDF claimed to be "tamper-evident", which requires server-side cryptographic signatures | Revise nomenclature to "Institutional Case Summary PDF"; re-apply strict field masking in export engine | **P2** |

---

## 3. OpenAPI Contract Synchronization Audit

Inspection of `http://localhost:8000/openapi.json` confirmed 9 operational endpoints:
1. `GET /health/live` — Service heartbeat
2. `GET /health/ready` — Serving store index readiness (160,153 accounts indexed)
3. `GET /api/v1/accounts` — Server-paginated account summaries with `risk_tier`, `search`, `page`, `page_size`
4. `GET /api/v1/accounts/{account_id}` — 360° Profile & Branch dossier
5. `GET /api/v1/accounts/{account_id}/risk` — Point-in-time score, tier, calibration status, top factors
6. `GET /api/v1/accounts/{account_id}/evidence` — Structured rule-based AML indicators and typologies
7. `GET /api/v1/accounts/{account_id}/timeline` — Time-bucketed transactions (inflow/outflow/balance)
8. `GET /api/v1/accounts/{account_id}/network` — Heterogeneous Cytoscape-formatted graph
9. `GET /api/v1/model-metrics` — GBDT ensemble hyperparameters, weights, ROC-AUC, ECE, Brier score

**Contract Synchronization Policy:**
- `openapi-typescript` generates `src/types/api.d.ts`.
- Domain types in `src/types/index.ts` re-export and alias generated types to guarantee 100% compile-time synchronicity.

---

## 4. UI/UX Architecture & Theme Foundation

The UI/UX architecture adheres to enterprise financial intelligence standards:
- **Theme:** Institutional slate/navy dark theme by default, with accessible high-contrast borders and clear typography.
- **Color Discipline:** Red/amber accents are reserved exclusively for risk and alert indicators; structural elements remain neutral.
- **Density:** High information density without visual clutter, optimized for multi-monitor financial crime analyst desks.
- **Accessibility:** Semantic HTML tables, ARIA labels on all interactive controls, keyboard-navigable pagination, and color-independent indicator badges.

---

## 5. Milestone Delivery Phasing

* **Milestone 2.1 (Current):** Architecture review, OpenAPI type sync, TanStack Query + Zustand setup, base layout, and navigation.
* **Milestone 2.2 (Current):** `/dashboard` (overview & distribution) and `/triage` (server-paginated queue with debounced search & tier filters).
* **Milestone 2.3 (Next):** 360° Account Case Dossier (`/accounts/:id`), Evidence Explorer & Provenance.
* **Milestone 2.4 (Next):** Activity Timeline with Candidate Anomaly Overlay.
* **Milestone 2.5 (Next):** Heterogeneous Cytoscape Graph Explorer.
* **Milestone 2.6 (Next):** Model & Data Observatory.
* **Milestone 2.7 (Future/Gated):** Persistent Backend Case Management.
* **Milestone 2.8 (Future):** Hardening, E2E Testing & Reporting.
