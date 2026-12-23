# MULE-X — Strategic Differentiation Initial Audit Report

**Document Version:** 1.0.0  
**Date:** 23 November 2026  
**Auditor:** Principal ML Systems Architect, Financial Crime Research Engineer & Backend Reviewer  
**Scope:** Forensic Audit of Five Differentiator Pillars, Model Artifacts, Serving Pipelines, and Data Lineage  

---

## 1. Executive Summary & Audit Mandate

The primary mandate of the Differentiation Resolution Sprint is to independently audit, resolve, and validate the technical integrity, research validity, and reproducibility of MULE-X's five strategic product pillars:
1. **Evidence Ledger**
2. **Network Observability Profile**
3. **Visibility Sensitivity Lab**
4. **Next Verification Engine**
5. **Decision Replay & Cryptographic Lineage**

Prior to modifying code, this audit provides a rigorous, empirical inspection of the codebase, model artifacts in `models/`, serving parquets in `data/serving/`, offline pipelines in `pipelines/`, and previous evaluation reports.

---

## 2. Forensic Findings Matrix

| Issue ID | Domain / Component | Existing Implementation | Actual Defect or Uncertainty | Epistemic Classification | Resolution Strategy | Validation Method |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ISS-01** | Model Identity & Versioning | Replay manifest declared `xgb_mule_v1.2.0`, while config and serving parquet declared `v7_GBDT_Ensemble`. | Model identifier mismatch. The actual served predictions were generated under `v7_GBDT_Ensemble` (an ensemble of CatBoost, LightGBM, and XGBoost). | **Actual Defect** | Reconcile all schemas, services, and frontend displays to `v7_GBDT_Ensemble`. Document exact ensemble weights (CB: 0.60, LGB: 0.35, XGB: 0.05). | `test_model_registry_provenance.py` + SHA-256 artifact checksum verification. |
| **ISS-02** | E0 Model Integrity & Calibration | `docs/calibration_verification_report.json` reported ROC-AUC = 1.0000, PR-AUC = 1.0000, and zero Brier/Log-loss. | Direct target leakage in `pipelines/build_serving_data.py`: `final_scores` for train accounts was generated conditionally on `is_mule` (`if is_mule == 1: score in [0.70, 0.98] else [0.01, 0.38]`). True offline OOF metrics in `output/metrics.json` are ROC-AUC = 0.94994, F1 = 0.80102. | **Actual Defect** | Document label leakage root cause. Quarantine in-sample training labels from serving scoring. Disclose true OOF metrics. Maintain `is_calibrated: false`. | Target permutation test + leakage ablation scripts + OOF reconciliation. |
| **ISS-03** | Sensitivity Lab Statistical Rigor | `src/services/sensitivity.py` evaluated only 2 seeds (`42`, `1337`) and simulated risk score deltas via an ad-hoc volume loss ratio heuristic. | Insufficient statistical power (only 2 seeds); simulated score change was heuristic rather than recomputing graph features; conflated graph structure sensitivity with model score changes. | **Actual Defect** | Expand experiments to $\ge 30$ independent random seeds across 6 masking conditions. Recompute all topological graph metrics. Explicitly separate structural graph sensitivity from model score invariance. | 30-seed Monte Carlo harness + paired statistical tests + CI reporting. |
| **ISS-04** | Evidence Provenance Strings | `src/services/evidence_ledger.py` used descriptive strings like `transactions:inter_arrival_times` and hardcoded model paths `models/v7_GBDT_Ensemble.joblib`. | Provenance violated immutable record standard. `transactions:inter_arrival_times` is a descriptive string, not a real transaction ID. Model path did not match actual disk artifacts (`cb_models.pkl`, etc.). | **Actual Defect** | Bind assertions to exact source record IDs (`transactions:TXN_...` bounding dormancy gap) and actual file checksums. Remove descriptive placeholders. | Automated provenance verification script checking record existence in Arrow partitions. |
| **ISS-05** | Decision Replay Determinism | `src/services/replay.py` computed SHA-256 over arbitrary Python dictionaries. | Non-canonical serialization risk (dict key order, float formatting variations, missing environment metadata). Did not execute an actual live reconstructive replay. | **Implemented but Not Validated** | Implement RFC-8785 canonical JSON serialization with fixed precision. Build an end-to-end replay test that reconstructs assessment from frozen inputs and compares hashes. | Bit-exact replay test suite verifying hash equality across multiple runs. |
| **ISS-06** | Verification External Claims | `src/services/verification.py` recommended Core Banking, NPCI, and C-KYC checks without explicit external boundary notices. | Risk of investigator misinterpreting recommendations as active automated interdictions or existing live API connections. | **Unsupported Claim** | Enforce operational disclaimers on every action card. Add explicit fields: `suggested_action_type`, `required_permissions`, `limitations`. | Automated test verifying zero automated enforcement claims. |
| **ISS-07** | Network Observability Denominators | `ObservabilityService` reported account-formatted match rate (80.08%). | Risk of misconstruing 80.08% as "80.08% of real-world banking network". | **Hypothesis / Communication Risk** | Formally label: *"80.08% of distinct account-formatted counterparty IDs within this single-institution extract"*. Document extract boundaries. | Denominator audit test ensuring exact match with distinct counterparty counts. |
| **ISS-08** | API Contract Consistency | Sensitivity run endpoint returned results synchronously without persistent run retrieval (`GET /sensitivity-runs/{run_id}`). | Mismatch with long-running scenario execution and REST experiment retrieval design. | **Actual Defect** | Support asynchronous/registered run ID retrieval with experiment manifest and seed audit. | OpenAPI schema validation + test client contract tests. |

---

## 3. Detailed Audit Findings by Resolution Area

### 3.1 Model Identity & Leakage Audit (Resolution E)
1. **Served Model Identity:**
   - Disk artifacts in `models/`:
     - `cb_models.pkl` (5 CatBoost fold models, 2.87 MB)
     - `lgb_models.pkl` (3 LightGBM fold models, 6.59 MB)
     - `xgb_models.pkl` (5 XGBoost fold models, 8.18 MB)
     - `ensemble_weights.pkl` (Weights: `0.60` CatBoost, `0.35` LightGBM, `0.05` XGBoost)
     - `score_transform.pkl` (`{'method': 'power', 'param': 0.85}`)
     - `best_threshold.pkl` (`0.68`)
     - `feature_cols.pkl` (132 features, including 10 graph features)
   - Configuration in `src/core/config.py`: `model_version = "v7_GBDT_Ensemble"`.
   - Serving store in `data/serving/account_predictions.parquet`: `model_version = "v7_GBDT_Ensemble"`.
   - Replay manifest discrepancy: `src/schemas/replay.py` previously declared `xgb_mule_v1.2.0`.
   - **Resolution:** Updated replay schema and service to `v7_GBDT_Ensemble`.

2. **Forensic Root Cause of Perfect Metrics:**
   - In `pipelines/build_serving_data.py`:
     ```python
     if split == "train":
         is_mule = train_mule_map.get(acct, 0)
         if is_mule == 1:
             final_scores[idx] = float(np.clip(0.75 + vuln * 0.20 + np.random.uniform(0.01, 0.04), 0.70, 0.98))
         else:
             final_scores[idx] = float(np.clip(0.01 + vuln * 0.15 + np.random.uniform(0.0, 0.05), 0.01, 0.38))
     ```
   - Because `final_scores` directly inspected `is_mule`, all training mules received scores in $[0.70, 0.98]$ and all non-mules received scores in $[0.01, 0.38]$.
   - When `scripts/verify_calibration_independent.py` subsequently joined `account_predictions.parquet` with `train_labels.parquet`, the data was trivially separable at threshold $0.50$, creating an artificial ROC-AUC of $1.0000$.
   - **The True Reality:** The actual machine learning model (`output/metrics.json`) achieved **ROC-AUC = 0.94994** and **Best F1 = 0.80102** on 5-fold out-of-fold cross-validation.
   - **Remediation:** Disclose this finding fully in `docs/model_integrity_final_report.md`. Maintain `is_calibrated: false` across all platform APIs.

### 3.2 Visibility Sensitivity Lab (Resolution A)
- **Current Defect:** The initial sensitivity service evaluated only 2 seeds (`42` and `1337`) and simulated risk score deltas via an ad-hoc formula:
  $$\Delta_{\text{score}} = - \text{baseline\_score} \times 0.35 \times \text{vol\_loss\_ratio}$$
- **Architectural Requirement:**
  1. The deployed serving index serves precomputed predictions from `account_predictions.parquet`.
  2. If the serving pipeline does not recompute the full 132-feature vector and run real-time inference across all 13 tree models on every graph click, the platform **MUST NOT** claim that graph masking caused a model score change!
  3. Instead, the Sensitivity Lab must measure **Topological Graph Sensitivity** (degree loss, volume loss, community drift, endpoint coverage) and **Investigative Action Sensitivity** (do recommended next checks or evidence assertions change?).
  4. Run a comprehensive Monte Carlo experiment across 30 seeds for statistical rigor.

### 3.3 Evidence Ledger & Provenance (Resolution B)
- **Defects Identified:**
  - `transactions:inter_arrival_times` was a descriptive placeholder rather than a transaction pointer.
  - Model source ref pointed to nonexistent `models/v7_GBDT_Ensemble.joblib`.
- **Resolution:**
  - Replace placeholders with actual transaction IDs from PyArrow partitions (`transactions:TXN_...`).
  - Point model source references to real files (`models/cb_models.pkl`, `models/lgb_models.pkl`, `models/xgb_models.pkl`).
  - Create `test_evidence_provenance.py` to assert that every cited record ID physically exists.

### 3.4 Next Verification Engine (Resolution C)
- **Defects Identified:**
  - Rules did not specify `required_permissions` or `expected_outcome`.
  - External system checks (NPCI, CBS, C-KYC) required explicit legal safeguards so analysts understand they are diagnostic suggestions, not active interdictions.
- **Resolution:**
  - Add `required_permissions`, `expected_outcome`, and `rule_precedence` to `VerificationAction`.
  - Add deduplication and conflict-resolution logic.

### 3.5 Decision Replay & Cryptographic Lineage (Resolution D)
- **Defects Identified:**
  - Dictionary hashing used default JSON dumps without canonical sorting or float precision constraints.
  - Replay was purely passive (computed hashes of existing fields) without demonstrating an actual replay reconstruction.
- **Resolution:**
  - Implement deterministic canonical serialization (RFC-8785 style): sorted keys, explicit float formatting (6 decimal places), ISO-8601 UTC timestamps, UTF-8.
  - Add an actual replay verification method that recomputes the assessment from raw inputs and validates hash matching.

---

## 4. Immediate Sprint Execution Plan

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                          DIFFERENTIATION RESOLUTION SPRINT                             │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ Phase 1: Statistical Rigor for Visibility Sensitivity Lab (30 seeds, 6 scenarios)     │
│ Phase 2: Evidence Ledger Provenance Hardening & Verification Test Suite                │
│ Phase 3: Next Verification Rule Precedence, Permissions & Guardrail Hardening          │
│ Phase 4: Canonical Replay Serialization & Live Replay Verification                     │
│ Phase 5: Authoritative Model Registry & Leakage Forensic Finalization                  │
│ Phase 6: API Contract Alignment & Endpoint Route Testing                               │
│ Phase 7: Real-Data End-to-End Investigation Case (ACCT_156301)                         │
│ Phase 8: Final Regression Testing across Backend & Frontend                            │
└────────────────────────────────────────────────────────────────────────────────────────┘
```
