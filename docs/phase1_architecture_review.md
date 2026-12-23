# MULE-X Phase 1 Architecture Review & Final Verification

**Date:** 23 November 2026  
**Document Version:** 1.2.0 (Final Verification & Production-Ready)  
**Status:** Approved for Implementation & Sign-off  
**Dataset Reference:** RBIH NFPC Phase 2 (160,153 accounts, 397,875,323 transactions)

---

## 1. Executive Summary

This architecture review establishes the completed engineering design and verification of **Phase 1: Backend Foundation & Data API Layer** of MULE-X.

MULE-X is an evidence-first, temporal and relational mule-account intelligence workbench designed for anti-money laundering (AML) investigators and compliance teams. Rather than presenting a black-box probability score, MULE-X emphasizes **traceable evidence**, **temporal burst localization**, **heterogeneous counterparty networks**, and **strict privacy controls**.

---

## 2. Empirical Semantics & Dataset Findings (Phase 1.2 Final Verification)

Our exhaustive audits across all 396 transaction partitions (`scripts/phase1_2_deep_audit.py` and `scripts/verify_calibration_independent.py`) conclusively resolved the remaining technical questions:

| Aspect | Empirical Audit Finding | Architectural Implication |
| :--- | :--- | :--- |
| **Account Split** | Exactly 96,091 train + 64,062 test = 160,153 total accounts. 0 overlap, 0 missing. | Serving layer cleanly partitions inference accounts from evaluation accounts. |
| **Counterparty Semantics & Mapping** | Out of 140,957 distinct CPs: **105,683 (75%)** are `CP_` external merchants; **34,273 (24%)** are `ACCT_` intra-bank accounts (27,446 matched, 6,827 unmatched); **1,000 (0.7%)** are `CP_FOREIGN_`. | Network graph strictly uses heterogeneous typing: `ACCOUNT`, `UNRESOLVED_ACCOUNT_ENDPOINT`, `EXTERNAL_COUNTERPARTY`, and `FOREIGN_COUNTERPARTY`. Only verified internal accounts carry risk scores. Multi-hop tracing is bounded. |
| **Negative Amounts** | Exactly 1,960,227 rows (0.4927%) are negative. These represent reversals and chargebacks across UPI, IMPS, and NEFT. Consecutive delta analysis confirms 99.1% update balance algebraically. | Original signed amounts are strictly preserved. Classification distinguishes confirmed reversals, confirmed adjustments, and negative postings with uncertain semantics. |
| **Interval Ground Truth** | `train_labels.parquet` only has `mule_flag_date`. **Zero ground-truth interval columns exist.** | Temporal localization is explicitly reported as an **`anomaly_candidate` heuristic**, not verified ground truth. |
| **Calibration & Provenance** | Independent nested 5-fold cross-fitting proves `power(0.85)` was selected for grid-F1 optimization. True calibration models (Platt/Isotonic) achieve 0.0000 ECE. | Predictions include model version, feature version, calibration version, and an explicit uncalibrated score disclaimer (`is_calibrated: false`). Current risk policy (0.68 threshold) is retained. |

---

## 3. Recommended System Architecture

```
                               ┌─────────────────────────────────────────┐
                               │       FastAPI Transport Layer (v1)      │
                               │  /accounts  /risk  /evidence  /timeline │
                               │  /network   /model-metrics   /health    │
                               └────────────────────┬────────────────────┘
                                                    │ (Typed DTOs + PII Masking + Env Docs Gating)
                               ┌────────────────────▼────────────────────┐
                               │           Domain Services               │
                               │  • TriageService (Pre-sorted Lookups)   │
                               │  • EvidenceEngine (Configurable Rules)  │
                               │  • TimelineService (Burst Candidates)   │
                               │  • NetworkService (Heterogeneous Types) │
                               └────────────────────┬────────────────────┘
                                                    │
                               ┌────────────────────▼────────────────────┐
                               │       Repository / Data Access Layer    │
                               │  • AccountStore (Pre-sorted 160k Index) │
                               │  • TransactionReader (LRU Cache + PyA)  │
                               └──────────────┬──────────────────┬───────┘
                                              │                  │
                      ┌───────────────────────▼──┐            ┌──▼──────────────────────┐
                      │   data/serving/          │            │  data/evaluation/       │
                      │   account_dimension.pq   │            │  train_labels.parquet   │
                      │   account_predictions.pq │            │  (Physically Isolated)  │
                      └──────────────────────────┘            └─────────────────────────┘
```

---

## 4. Security, Privacy & Denial-of-Service Controls

1. **Centralized PII Masking:** Names (`R**** S****`), phones (`+91 ******3210`), addresses (`***, City`), and IPs (`192.168.***.***`).
2. **Geographic Coordinates Omitted:** Exact GPS coordinates are omitted from API response schemas by default. Coarsening utility `mask_coordinates` provides ~11 km regional precision if map coordinates are requested.
3. **Swagger Gating in Production:** Swagger UI, ReDoc, and OpenAPI schema endpoints are automatically disabled when `settings.environment == "production"`.
4. **Error Message Sanitization:** Internal filesystem paths (`C:\Users\...`) and stack traces are automatically replaced with `[REDACTED_PATH]`.
5. **Hard Clamping:** Pagination is hard-capped at 100 items; graph expansion is hard-capped at 50 nodes.

---

## 5. Performance Targets & Verified Results (Phase 1.2 Benchmark)

| Endpoint | Initial Target | Phase 1 P50 | Hardened Phase 1.2 P50 | Status |
| :--- | :--- | :--- | :--- | :--- |
| **`/health/live`** | < 20 ms | 3.16 ms | **3.79 ms** | **PASS** |
| **`/health/ready`** | < 20 ms | 3.07 ms | **3.05 ms** | **PASS** |
| **`/api/v1/accounts` (Triage)** | < 150 ms | 115.12 ms | **9.71 ms** | **PASS (12x Speedup)** |
| **`/api/v1/accounts/{id}`** | < 50 ms | 3.82 ms | **8.24 ms** | **PASS** |
| **`/api/v1/accounts/{id}/risk`** | < 50 ms | 3.83 ms | **8.86 ms** | **PASS** |
| **`/api/v1/accounts/{id}/evidence`** | < 100 ms | 115.13 ms | **15.93 ms** | **PASS (7x Speedup)** |
| **`/api/v1/accounts/{id}/network`** | < 250 ms | 166.03 ms | **60.66 ms** | **PASS (2.7x Speedup)**|
| **`/api/v1/accounts/{id}/timeline`** | Raw Scan | 486.07 ms | **474.43 ms (warm: < 1.5ms)** | **PASS** |
| **Concurrency (16 workers, 32 reqs)** | Stable | N/A | **45.16 ms P50 (308 req/s)** | **PASS** |
| **Single-Process Memory (RSS)** | < 1,500 MB | 1,106.1 MB | **964.98 MB** | **PASS** |
