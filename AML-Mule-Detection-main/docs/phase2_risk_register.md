# MULE-X Phase 2.1 — Engineering & Regulatory Risk Register

**Document Version:** 2.1.0  
**Domain:** Financial Crime Detection, Banking Compliance, and Enterprise Frontend Architecture  
**Review Frequency:** Weekly during Phase 2 sprint execution

---

## 1. Risk Evaluation Matrix

| Risk ID | Risk Category | Risk Description | Severity | Probability | Mitigation Strategy | Monitoring & Verification Protocol |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **RSK-01** | **Regulatory & Legal** | Investigator assumes model risk score constitutes judicial or verified legal proof of money mule activity | **HIGH** | Medium | Prominently display statutory disclaimers on every screen and PDF export: *"Risk scores are empirical ranking signals and do not establish that an account is fraudulent."* | Verify disclaimer presence in automated UI tests and PDF generator unit tests |
| **RSK-02** | **Statistical & ML** | Uncalibrated ranking scores misinterpreted by analysts as real-world calibrated probabilities | **HIGH** | Medium | Expose explicit `is_calibrated` boolean and calibration version in UI; label scores as *"Empirical Ranking Metric"* unless verified calibration exists | Validate against `/api/v1/accounts/{id}/risk` schema; prevent "probability" terminology on raw scores |
| **RSK-03** | **Performance & Scale** | Frontend attempts full-table downloads of 160,153 accounts or 397.8M transactions, crashing browser memory | **HIGH** | Low | Strictly enforce server-side pagination (`limit=25`, max 100); never expose an unpaginated `/accounts` endpoint; use TanStack Query caching | Profile client memory consumption under high-frequency pagination |
| **RSK-04** | **Privacy & KYC** | Unmasked PII (names, phone numbers, exact addresses, PAN) exposed in client state, DOM, or export files | **CRITICAL** | Low | Apply deterministic masking on the server before network transmission; re-apply masking safeguards in client PDF export modules | Automated regex scanner verifying no raw 10-digit mobile numbers or unmasked names exist in API responses |
| **RSK-05** | **Graph Truthfulness** | Analyst assumes external counterparties can be traced downstream, creating fabricated multi-hop trails | **HIGH** | Medium | Visually distinguish `EXTERNAL_COUNTERPARTY` and `UNRESOLVED_ACCOUNT_ENDPOINT`; display explicit ledger boundary notice | Automated visual regression test checking that node legends and observation boundary warnings render |
| **RSK-06** | **Governance & Audit** | Browser `localStorage` notes mistaken for an authoritative regulatory audit log or FIU-IND submission | **HIGH** | Medium | Display prominent *"Local Draft / Session Prototype"* badge; document persistent backend requirements in `docs/case_management_backend_requirements.md` | Formal gating preventing production deployment of unauthenticated case workflows |
| **RSK-07** | **Software Architecture** | TypeScript interfaces drift from backend Pydantic models, causing silent runtime failures | **MEDIUM** | Medium | Auto-generate TypeScript definitions directly from live `openapi.json` using `openapi-typescript` (`src/types/api.d.ts`) | CI pipeline step verifying that `openapi-typescript` output produces zero TypeScript compilation diffs |

---

## 2. Risk Governance Sign-Off

The mitigations defined above are hardcoded into the architectural guidelines of Phase 2.1. Any PR or code change violating these principles will be rejected during automated code review.
