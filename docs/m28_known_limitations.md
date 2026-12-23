# MULE-X Milestone M2.8 — Known Limitations & Governance Boundaries

**Document Version:** 1.0.0  
**Effective Date:** 2026-11-24  
**Author:** Principal ML Systems Architect & Model Governance Lead  
**Scope:** Formal Inventory of Scientific, Operational, and Architectural Boundaries for Milestone M2.8  

---

## 1. Executive Summary

In accordance with rigorous model risk governance principles (US OCC Bulletin 2011-12, UK PRA SS1/23, and RBI Model Governance Guidelines), this document formalizes all known limitations, assumptions, and governance boundaries governing the MULE-X system as of Milestone M2.8.

These limitations are permanently frozen in `models/model_registry.json` and must accompany all pilot deployments, regulatory disclosures, and technical evaluations.

---

## 2. G0 Scientific Audit Closeout Limitations (PARTIAL Status)

The G0 Scientific Audit Closeout established two explicit, non-negotiable **PARTIAL** governance limitations:

### 2.1 Limitation 1: No Genuinely Untouched Labeled Holdout
- **Nature of Boundary:** All reported discrimination and calibration metrics (ROC-AUC: 0.95078, Average Precision: 0.74630, F1: 0.79628, ECE: 0.05309) are calculated using a **customer-grouped 5-fold cross-validation scheme** across 96,091 training accounts (`customer_id` groups held strictly disjoint between folds).
- **Governance Constraint:** While customer-grouped cross-validation completely prevents identity leakage across folds, it represents an **internal validation protocol**, NOT an independent, genuinely untouched final holdout.
- **Forbidden Claims:** MULE-X documentation and marketing must never claim that performance has been evaluated on an untouched temporal or out-of-domain holdout. True prospective generalization requires forward-looking data from post-July 2025 transactions.

### 2.2 Limitation 2: No Independent External AML Practitioner Double-Blind Assessment
- **Nature of Boundary:** The Deterministic Next Verification Engine evaluates 7 rule predicates and prioritizes investigation steps according to statutory Indian banking typologies (PMLA / RBI / FIU-IND). Software execution, edge-case coverage, and synthetic review scores have been validated in code.
- **Governance Constraint:** Formal double-blind user evaluation with independent external AML officers, bank compliance investigators, and supervisory regulators remains **PENDING**.
- **Forbidden Claims:** Internal engineering audits and automated scenario evaluations must never be described as "external AML expert validation" or "independent regulatory certification."

---

## 3. Case Management Persistence Gating

### 3.1 Architectural Boundary
- The current pilot workbench includes a client-side working draft facility (`CaseNotesView.tsx`) backed by browser `localStorage` under `mulex_casenote_{id}`.
- **There is no persistent backend database table or REST API for case management (`/api/v1/cases`) in the current release.**

### 3.2 Statutory Compliance Constraint
- Under Section 12 of the Prevention of Money Laundering Act (PMLA) and FIU-IND master directions, official suspicious transaction reports (STRs) and investigation rationales must be preserved in immutable, tamper-evident audit logs with cryptographic attribution and multi-analyst concurrency for a minimum of 5 years.
- **Client-side storage cannot satisfy statutory record-keeping mandates.**
- The full enterprise specification for persistent case management is documented in:
  `docs/case_management_backend_requirements.md`.
- In the UI, case notes are prominently labeled: `[Client Draft Only — Local Storage]`.

---

## 4. Single-Institution Observation Boundary

### 4.1 Data Horizon Constraint
- MULE-X operates on transaction data provided by a single reporting bank (`accounts.parquet`, `transactions.parquet`).
- Immediate counterparties receiving or sending funds are categorized as:
  1. `INTERNAL_VERIFIED`: Accounts that exist within the reporting institution's serving dimension table.
  2. `UNRESOLVED_INTERNAL`: Counterparties formatted as `ACCT_*` that are absent from the active serving account table.
  3. `EXTERNAL_COUNTERPARTY`: Counterparties hosted at other banks, payment service providers (PSPs), or digital wallet operators.

### 4.2 Downstream Fund Tracing Boundary
- Once funds transfer from an internal account to an external counterparty (`EXTERNAL_COUNTERPARTY`), **the reporting bank has zero visibility into subsequent hops, cash-out points, mule ring pass-throughs, or crypto off-ramps**.
- Bipartite graph representations in `NetworkView.tsx` are strictly bounded at depth 1. Graph connections must be interpreted as *direct transfer relationships*, not as complete end-to-end money laundering ring structures.

---

## 5. Visibility Sensitivity Lab Boundaries

### 5.1 Analytical Projection vs. Census Truth
- In the multi-account sensitivity experiments, the reported volume retention figure of **94.43%** is an analytical model-based projection derived from stratified cluster sampling across 100 accounts, **NOT an exact census measurement of all transaction volume**.

### 5.2 The 20% Rank-Stability Boundary Effect
- In `src/services/sensitivity.py`, the drop in rank stability observed under 20% random edge masking is driven by the deterministic rule threshold `abs(degree_delta) <= 15.0%`.
- This is a boundary effect of the strict binary rule definition; it does **not** signify a collapse in continuous model scoring or GBDT alert ranking.

---

## 6. Separation of Ranking Discrimination vs. Probability Calibration

### 6.1 Epistemic Separation
- **Ranking Discrimination (ROC-AUC: 0.95078, AP: 0.74630):** Evaluates the model's ability to order accounts so that genuine mules appear near the top of the triage queue.
- **Probabilistic Calibration (ECE: 0.05309, Brier Score: 0.00394):** Evaluates whether a score of 0.85 corresponds to an actual 85% empirical probability of money mule activity.

### 6.2 Serving Policy Decision
- The production serving pipeline applies a monotonic `power(0.85)` transform designed to optimize the alert F1 threshold (0.46) on the imbalanced class distribution (2.79% prevalence).
- All API risk responses explicitly return `is_calibrated: false`.
- **Investigators must interpret risk scores as relative priority rankings for triage sequencing, NOT as definitive empirical probabilities of guilt.**

---

## 7. Model Version & Artifact Freezing

To prevent accidental drift or silent contamination:
- Model artifacts (`models/*.pkl`) are cryptographically frozen with SHA-256 checksums registered in `models/model_registry.json`.
- The 4 post-flag temporal freeze features (`f_account_frozen`, `f_ever_frozen`, `f_freeze_unfreeze`, `f_days_frozen`) remain permanently excluded from the 128-feature inference pipeline.
- Retraining models or altering weights without formal governance review is strictly prohibited.
