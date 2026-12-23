# MULE-X Differentiator API Contract & Endpoint Audit

**Sprint:** Differentiation Resolution Sprint — Milestone F  
**Audit Date:** November 23, 2026  
**Auditor:** Principal Backend Reviewer & API Standards Architect  
**Status:** PASS — Full Specification & Integration Alignment  

---

## 1. Executive Summary

This audit independently inspects all API endpoints serving the five strategic product pillars of MULE-X. Each route was audited for:
1. **Schema Conformity & Pydantic Validation:** All request and response models conform to strict schemas.
2. **Deterministic Response Contracts:** Fields contain verifiable data types, explicit denominators, and standardized quality profiles.
3. **Endpoint Registration & OpenAPI Alignment:** Mounted under `/api/v1/accounts` with complete docstrings, HTTP status codes, and tags.
4. **Error Handling & Boundary Conditions:** Non-existent account IDs consistently trigger `404 Not Found` with structured JSON detail.
5. **Stateful Run Caching:** Sensitivity runs support on-demand POST execution as well as persistent in-memory caching retrieved via `GET /{account_id}/sensitivity-runs/{run_id}`.

---

## 2. Differentiator Route Catalog & Contract Specification

| Differentiator Pillar | Method | Endpoint Path | Response Model | HTTP Status Codes |
| :--- | :--- | :--- | :--- | :--- |
| **Pillar 1: Evidence Ledger** | `GET` | `/api/v1/accounts/{account_id}/evidence-manifest` | `EvidenceManifestResponse` | `200 OK`, `404 Not Found` |
| **Pillar 2: Network Observability** | `GET` | `/api/v1/accounts/{account_id}/observability` | `AccountObservabilityProfile` | `200 OK`, `404 Not Found` |
| **Pillar 3: Sensitivity Lab (Default)** | `GET` | `/api/v1/accounts/{account_id}/sensitivity-runs` | `SensitivityRunResponse` | `200 OK`, `404 Not Found` |
| **Pillar 3: Sensitivity Lab (Custom Run)**| `POST`| `/api/v1/accounts/{account_id}/sensitivity-runs` | `SensitivityRunResponse` | `200 OK`, `404 Not Found`, `422 Unprocessable` |
| **Pillar 3: Sensitivity Lab (Cached Run)**| `GET` | `/api/v1/accounts/{account_id}/sensitivity-runs/{run_id}` | `SensitivityRunResponse` | `200 OK`, `404 Not Found` |
| **Pillar 4: Next Verification Engine** | `GET` | `/api/v1/accounts/{account_id}/verification-actions` | `VerificationRecommendationResponse` | `200 OK`, `404 Not Found` |
| **Pillar 5: Decision Replay** | `GET` | `/api/v1/accounts/{account_id}/replay-manifest` | `ReplayManifestResponse` | `200 OK`, `404 Not Found` |

---

## 3. Verification & Compliance Matrix

### 3.1 Pillar 1 — Evidence Ledger Contract
- **Endpoint:** `GET /api/v1/accounts/{account_id}/evidence-manifest`
- **Audit Findings:**
  - `total_assertions` integer matches `len(assertions)`.
  - Every assertion contains `assertion_id`, `claim_code`, `assertion_type`, `observation_cutoff`, and valid `source_refs`.
  - Removed all fake pseudo-references (e.g., `TXN_REF_WINDOW_*`). All source refs now follow `table:key=value` semantics (`transactions:transaction_id=...`).
  - Added `quality_profile` containing `field_completeness_pct`, `temporal_coverage_pct`, `unresolved_entity_risk_pct`, and `lineage_reproducibility_pct`.
- **Contract Verification:** PASS.

### 3.2 Pillar 2 — Network Observability Contract
- **Endpoint:** `GET /api/v1/accounts/{account_id}/observability`
- **Audit Findings:**
  - `counterparty_resolution` provides explicit integer counts and floating-point percentages: `account_formatted_match_rate`, `unresolved_endpoint_rate`, `external_counterparty_rate`.
  - `transaction_weighted_mix` provides transaction counts and rupee volume mix.
  - `observability_caveat` prominently warns the investigator that data is constrained by single-institution boundaries.
- **Contract Verification:** PASS.

### 3.3 Pillar 3 — Visibility Sensitivity Lab Contract
- **Endpoints:**
  - `GET /api/v1/accounts/{account_id}/sensitivity-runs`
  - `POST /api/v1/accounts/{account_id}/sensitivity-runs`
  - `GET /api/v1/accounts/{account_id}/sensitivity-runs/{run_id}`
- **Audit Findings:**
  - Request schema `SensitivityRunRequest` accepts customizable `strategies`, `drop_rates`, and `seeds`.
  - Returns `statistical_summary` with mean, median, standard deviation, IQR, and 95% confidence intervals across multi-seed runs.
  - Model invariance explicitly documented: `model_score_invariant: true` and `simulated_missingness_caveat` clarify that graphs are synthetically stressed, not re-inferenced live.
  - Newly mounted `GET .../sensitivity-runs/{run_id}` correctly returns cached responses or returns 404 when `run_id` is unknown.
- **Contract Verification:** PASS.

### 3.4 Pillar 4 — Next Verification Engine Contract
- **Endpoint:** `GET /api/v1/accounts/{account_id}/verification-actions`
- **Audit Findings:**
  - Actions strictly sorted by priority (`HIGH` $\to$ `MEDIUM` $\to$ `LOW`).
  - Actions deduplicated by `action_id`.
  - Every action includes `missing_information`, `triggering_evidence_ids`, `required_permissions`, `expected_verification_outcome`, and `rule_version`.
  - 100% of actions contain negative boundary disclaimers in `limitations` stating explicitly that the suggested check does NOT prove criminal guilt.
- **Contract Verification:** PASS.

### 3.5 Pillar 5 — Decision Replay Contract
- **Endpoint:** `GET /api/v1/accounts/{account_id}/replay-manifest`
- **Audit Findings:**
  - Versioned as `replay_manifest_v2.0`.
  - Includes exact SHA-256 hashes (64-character hex strings) for datasets, model artifacts, and feature definitions.
  - Includes RFC-8785 canonical JSON hashes for input payload (`input_payload_canonical_sha256`) and assessment output (`output_assessment_canonical_sha256`).
  - Guarantees point-in-time assessment replayability (`is_reconstructible: true`).
- **Contract Verification:** PASS.

---

## 4. Test Suite Execution & Coverage

Integration test suite `tests/test_differentiator_api_contracts.py` was executed:
- `test_contract_observability`: PASSED
- `test_contract_evidence_manifest`: PASSED
- `test_contract_verification_actions`: PASSED
- `test_contract_sensitivity_runs`: PASSED (tested GET, cached GET, 404 handling, and custom POST)
- `test_contract_replay_manifest`: PASSED
- `test_differentiator_endpoints_404_handling`: PASSED (tested all 5 endpoints on non-existent accounts)

**Total Result:** 6 / 6 tests passing (100% compliance).
