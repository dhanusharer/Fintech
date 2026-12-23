# MULE-X Phase 2.1 — Master Implementation Plan & Engineering Roadmap

**Document Version:** 2.1.0 (Master Execution Blueprint)  
**Target Systems:** MULE-X Analytical Platform (`React 18 + Vite 8 + TypeScript + Tailwind CSS`)  
**Backend:** FastAPI v1.2.0 (`http://localhost:8000/api/v1`)

---

## 1. Principles & Architectural Guardrails

1. **Evidence-First, Not Score-First:** Triage and dossier views prominently display behavioral indicators and transaction facts alongside empirical model risk scores.
2. **Zero Information Distortion & Truthful Graphing:** Graph visualizations strictly enforce heterogeneous node typing without fabricating unobservable external counterparties or multi-hop fund trails.
3. **No Unauthenticated Persistence Simulation:** Case notes and status changes remain transparently labelled as local prototype drafts until backend `/api/v1/cases` is active.
4. **Zero Raw PII Exposure:** Deterministic masking enforced on all client screens, tables, and PDF export engines.
5. **Strict Incremental Delivery:** Implementation proceeds in phased, verifiable milestones. M2.1 and M2.2 are implemented and tested first before advanced graph or case workflows.

---

## 2. Milestone Roadmap Breakdown

```mermaid
flowchart TD
    M2_1["M2.1: Scaffolding, OpenAPI Types, Layout & Theme"] --> M2_2["M2.2: Dashboard & Server-Side Triage Queue"]
    M2_2 --> M2_3["M2.3: 360° Account Case Dossier & Evidence Explorer"]
    M2_3 --> M2_4["M2.4: Activity Timeline & Anomaly Scrubbing"]
    M2_4 --> M2_5["M2.5: Heterogeneous Cytoscape Graph Explorer"]
    M2_5 --> M2_6["M2.6: Model & Data Observatory"]
    M2_6 --> M2_7["M2.7: Case Management (Gated Backend)"]
    M2_7 --> M2_8["M2.8: Hardening, E2E Testing & Reporting"]
```

### Milestone M2.1: Scaffolding, Contracts & Base Layout (Active)
- Scaffold robust directory layout in `frontend/src/`
- Generate TypeScript types from backend OpenAPI JSON using `openapi-typescript`
- Install and configure TanStack Query v5 + Zustand v5
- Implement central Axios client with request cancellation, error interceptors, and timeout handling
- Build institutional navigation layout with dark/light theme switching and system status indicator
- **Acceptance:** `npm run build` exits 0; generated types match backend schemas; backend connectivity verified.

### Milestone M2.2: Dashboard & Server-Paginated Triage (Active)
- Screen 1: `/dashboard` — High-level investigation overview, account scale metrics, risk tier distribution, top-priority queue, and dataset snapshot metadata.
- Screen 2: `/triage` — High-throughput server-paginated triage table (25 accounts/page), debounced search by account ID, risk-tier filtering (`ALL`, `CRITICAL`, `HIGH`, `MEDIUM`, `LOW`), and one-click dossier navigation.
- **Acceptance:** Zero client-side full-dataset downloads; all numbers sourced dynamically from backend; responsive filters with Zustand store persistence.

### Milestone M2.3: 360° Account Case Dossier & Evidence Explorer
- Screen 3: `/accounts/:accountId` — Account overview banner, KYC & branch cards, structured AML evidence table, and model feature attributions.
- **Acceptance:** PII masked by default; empirical score disclaimers clearly visible.

### Milestone M2.4: Activity Timeline with Anomaly Scrubbing
- Time-series transaction volume charts (Recharts) with inflow/outflow bars, net flow line, and heuristic anomaly window callouts.
- **Acceptance:** Chronological ordering verified; heuristic disclaimers present.

### Milestone M2.5: Heterogeneous Cytoscape Graph Explorer
- Force-directed Cytoscape.js canvas with heterogeneous node taxonomy (`ACCOUNT`, `EXTERNAL_COUNTERPARTY`, `FOREIGN_COUNTERPARTY`, `UNRESOLVED_ACCOUNT_ENDPOINT`).
- **Acceptance:** Bounded node traversal; prominent notice that external counterparty transfers are unobservable.

### Milestone M2.6: Model & Data Observatory
- Screen 4: `/observatory` — Model hyperparameters, ensemble weights, calibration comparison table, reliability diagram, and dataset audit ledger.
- **Acceptance:** Verification status badges (`Verified`, `Pending Independent Validation`, `Experimental`).

### Milestone M2.7: Persistent Case Management (Backend Gated)
- Connect to `/api/v1/cases` once database persistence is active.

### Milestone M2.8: Hardening, E2E Testing & Audit Sign-Off
- Production bundle optimization, Playwright E2E suites, accessibility audit, and PDF export validation.
