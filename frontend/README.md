# MULE-X Investigator Workbench (Frontend)

React + TypeScript + Vite web application for the **MULE-X Anti-Money Laundering (AML) Intelligence Platform**.

## Features

- **Triage & Dashboard (`src/pages/DashboardPage.tsx`):** Prioritized account queue with search, tier filters, and operational telemetry.
- **360° Account Dossier (`src/pages/AccountDossierPage.tsx`, `src/components/dossier/`):** Masked KYC profile, verifiable AML evidence ledger, temporal motif & transaction timelines, money-flow explorer, case notes, and deterministic decision-replay modal.
- **Interactive Network Workspace (`src/components/graph/NetworkWorkspace.tsx`):** Bounded Cytoscape.js counterparty & payment-flow visualization with minimap and node inspection.
- **Case Management & Governance (`src/pages/CasesWorkspacePage.tsx`, `src/pages/ModelIntelligencePage.tsx`):** Case drafting, RBAC-protected workflows, dataset audit views, and model provenance/monitoring dashboards.

## Local Development

```bash
npm install
npm run dev
```

Runs the Vite dev server on `http://127.0.0.1:5173`, connecting to the FastAPI backend on `http://127.0.0.1:8000` (configured in [`src/api/client.ts`](./src/api/client.ts)).

## Build & Type-Check

```bash
npm run build
```

TypeScript API contract types are generated from [`openapi.json`](./openapi.json) into [`src/types/api.d.ts`](./src/types/api.d.ts).
