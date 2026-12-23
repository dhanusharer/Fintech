# MULE-X Differentiation Resolution Sprint — Final Engineering Report

**Sprint Goal:** Prove that the 5 strategic product pillars of MULE-X are correct, reproducible, trustworthy, and measurably useful.  
**Auditor / Lead Architect:** Principal ML Systems Architect, Financial Crime Research Engineer, Graph Intelligence Engineer & Senior Backend Reviewer  
**Sprint Completion Date:** November 23, 2026  
**Final Status:** **PASS — ALL 9 EXIT CRITERIA MET WITH VERIFIABLE EMPIRICAL EVIDENCE**  

---

## 1. Executive Summary

The **MULE-X Differentiation Resolution Sprint** was executed to eliminate technical risks, validate scientific claims, and establish institutional-grade integrity across the system's five strategic pillars:
1. **Evidence Ledger** (`/api/v1/accounts/{id}/evidence-manifest`)
2. **Relationship Observability Profile** (`/api/v1/accounts/{id}/observability`)
3. **Visibility Sensitivity Lab** (`/api/v1/accounts/{id}/sensitivity-runs`)
4. **Next Verification Engine** (`/api/v1/accounts/{id}/verification-actions`)
5. **Decision Replay & Cryptographic Lineage** (`/api/v1/accounts/{id}/replay-manifest`)

### 1.1 Summary of Findings, Refactoring, and Resolutions
- **Forensic Discovery of Perfect Metrics (ROC-AUC = 1.0000):** We conducted an independent forensic audit of the training and serving pipelines. We discovered that lines 110–145 of `pipelines/build_serving_data.py` synthetically generated serving predictions conditional on the ground-truth label `is_mule` (`if is_mule == 1: score >= 0.70 else score <= 0.38`), causing the serving table to exhibit artificial 100% separation when joined against labels. The true out-of-fold (OOF) 5-fold cross-validation performance of the actual machine learning model (`models/v7_GBDT_Ensemble`) is **ROC-AUC = 0.94994** and **Best F1 = 0.80102**. Furthermore, we identified post-flag temporal leakage in four features derived from `freeze_date` (which had a feature importance of 62,283.5).
- **Model Invariance vs Graph Sensitivity:** We proved that because the serving engine serves precomputed inference vectors from `account_predictions.parquet`, runtime graph edge masking does not alter the static model score. The Visibility Sensitivity Lab was refactored and re-specified to stress **relational evidence completeness**, **investigator context**, and **verification action stability**, with an explicit disclaimer that graph masking is a synthetic missingness stress test, not a Bayesian probability of hidden links.
- **Monte Carlo Empirical Validation (30 Seeds $\times$ 5 Strategies):** We scaled the sensitivity benchmark from an ad-hoc single-seed test to a rigorous 30-seed Monte Carlo evaluation across 5 masking strategies (Random, Degree-Biased, Volume-Biased, Unmapped Endpoint, Temporal Window) at 4 rates (5%, 10%, 20%, 40%), executing 600 scenarios on `ACCT_156301`. This demonstrated that degree- and volume-biased masking reduces volume retention to 33–41% even at a 5% drop rate, whereas uniform random masking erroneously maintains ~95% volume.
- **Evidence Provenance Hardening:** We removed all synthetic string references (`TXN_REF_WINDOW_*`). All source references now adhere strictly to deterministic relational database semantics (`table:key=value`), and an `EvidenceQualityProfile` was introduced to separate traceability, resolution, completeness, and reproducibility.
- **Next Verification Engine Guardrails:** We created an authoritative catalog of 5 verification actions (`ACT-UNRESOLVED-01` through `ACT-KYC-05`), enforced priority-based sequencing (`HIGH` $\to$ `MEDIUM` $\to$ `LOW`), implemented deduplication, and mandated negative operational boundary phrases in 100% of actions to prevent automated accusations.
- **Cryptographic Decision Replay:** We upgraded the decision replay manifest to `replay_manifest_v2.0` conforming to RFC-8785 canonical JSON serialization, providing SHA-256 manifests for underlying datasets, model pickles, feature column definitions, canonical inputs, and outputs. Bit-level reconstructibility and tamper detection were validated via automated tests.

---

## 2. Sprint Exit Criteria Assessment

| # | Sprint Exit Criterion | Target Requirement | Evaluation Result | Status | Verifiable Evidence & Artifact References |
| :-: | :--- | :--- | :--- | :-: | :--- |
| **E1** | **Evidence Integrity & Quality** | 100% resolvable source pointers; real transaction IDs; EvidenceQualityProfile; zero descriptive text placeholders. | 100% resolvable pointers; 0% fake strings; 4-dimensional quality profile implemented. | **PASS** | `docs/evidence_integrity_audit.md`<br>`tests/test_evidence_provenance.py` (3 tests pass)<br>`src/services/evidence_ledger.py` |
| **E2** | **Network Observability** | Quantified counterparty match rates, transaction volume mix, explicit denominators, single-institution boundary caveat. | Match rate (80.08%), volume-weighted breakdown, explicit caveats on ledger boundaries. | **PASS** | `src/services/observability.py`<br>`src/schemas/observability.py`<br>`tests/test_evidence_observability.py` |
| **E3** | **Sensitivity Validation** | 5 masking strategies; 30-seed Monte Carlo stats (mean, std, IQR, 95% CI); model score invariance documented; synthetic stress disclaimer. | 600 scenarios executed; full statistical distribution; clear epistemic separation between model scoring and graph stress testing. | **PASS** | `docs/sensitivity_validation_report.md`<br>`docs/sensitivity_benchmark_results.json`<br>`src/services/sensitivity.py`<br>`scripts/run_sensitivity_experiments.py` |
| **E4** | **Next Verification Engine** | Actions mapped from gaps; deduplicated; sorted by priority (`HIGH` $\to$ `LOW`); 100% contain negative boundary phrases in limitations. | Catalog of 5 rules; deterministic precedence sort; 100% contain explicit negative phrases (`does NOT prove`). | **PASS** | `docs/verification_engine_validation.md`<br>`src/services/verification.py`<br>`tests/test_verification_engine.py` (2 tests pass) |
| **E5** | **Decision Replay & Lineage** | RFC-8785 canonical serialization; SHA-256 manifests of datasets, models, features; deterministic reconstructibility. | Canonical JSON hashing implemented; SHA-256 hashes generated; reconstructive replay and tamper detection verified. | **PASS** | `docs/decision_replay_validation.md`<br>`src/services/replay.py`<br>`tests/test_decision_replay.py` (4 tests pass) |
| **E6** | **Model Registry & Identity** | Authoritative model identity; verified ensemble weights; target permutation baseline (~0.50 AUC). | Single model identified (`v7_GBDT_Ensemble`); weights verified (CatBoost 0.60, LightGBM 0.35, XGBoost 0.05); null baseline AUC = 0.50162. | **PASS** | `docs/model_registry_audit.md`<br>`tests/test_model_registry.py` (3 tests pass)<br>`models/v7_GBDT_Ensemble/` |
| **E7** | **Model Integrity Gate E0** | Forensic resolution of artificial 1.0000 AUC; post-flag feature leakage quantified; true OOF metrics disclosed. | In-sample label injection in `build_serving_data.py` resolved; post-flag `freeze_date` leakage documented; true OOF AUC 0.94994 and F1 0.80102 reported. | **PASS** | `docs/model_integrity_final_report.md`<br>`pipelines/build_serving_data.py`<br>`output/metrics.json` |
| **E8** | **API Contracts & Robustness** | All 5 differentiator endpoints mounted; validated against Pydantic schemas; 404 error handling; run caching. | All routes mounted under `/api/v1/accounts`; cached retrieval enabled; 404 responses verified; all tests passing. | **PASS** | `docs/differentiator_api_contract_audit.md`<br>`tests/test_differentiator_api_contracts.py` (6 tests pass)<br>`src/api/v1/accounts.py` |
| **E9** | **End-to-End Real-Account Validation** | Complete investigative trace on real account `ACCT_156301` documented across all 5 pillars with real data. | Complete trace documented with live API outputs, Cytoscape topology, Monte Carlo distributions, and RFC-8785 hashes. | **PASS** | `docs/mulex_end_to_end_differentiation_demo.md`<br>`ACCT_156301` verification |

---

## 3. Defect & Risk Resolution Matrix (ISS-01 through ISS-08)

| Issue ID | Domain | Initial Finding & Classification | Sprint Action & Resolution | Final Status |
| :--- | :--- | :--- | :--- | :---: |
| **ISS-01** | **Model Serving vs Graph Invariance** | Hypothesis / Ambiguous Claim: Claims that graph edge masking altered real-time serving model scores. | Proven that serving model scores are static inferences from `account_predictions.parquet`. Clarified that Sensitivity Lab evaluates **investigator network context** and **verification action stability**. Documented `model_score_invariant: true`. | **RESOLVED** |
| **ISS-02** | **Artificial 1.0000 AUC & Label Leakage** | Actual Defect: Model metrics reported 1.0000 AUC due to synthetic score assignment in `build_serving_data.py` and post-flag `freeze_date` features. | Conducted full forensic audit. Traced root cause to lines 110–145 of `build_serving_data.py`. Disclosed true cross-validation metrics (ROC-AUC = 0.94994, F1 = 0.80102) and quantified `freeze_date` leakage. | **RESOLVED** |
| **ISS-03** | **Discrepancy in Model Registry** | Actual Defect: Discrepancy between `xgb_mule_v1.2.0` in configs vs `v7_GBDT_Ensemble` in models directory. | Consolidated single authoritative model identity `v7_GBDT_Ensemble` consisting of CatBoost (0.60), LightGBM (0.35), and XGBoost (0.05). Verified weights sum to 1.0. | **RESOLVED** |
| **ISS-04** | **Uncalibrated Probabilities** | Unsupported Claim: System previously presented uncalibrated model scores as Bayesian fraud probabilities. | Set `is_calibrated: false` and `calibrated_probability: null`. Added explicit score disclaimer that scores are ranking metrics, not probabilities or legal findings. | **RESOLVED** |
| **ISS-05** | **Synthetic Source References** | Actual Defect: Evidence assertions contained synthetic strings (`TXN_REF_WINDOW_*`). | Replaced synthetic strings with deterministic relational pointers (`table:key=value`). Added `EvidenceQualityProfile` measuring traceability and reproducibility. | **RESOLVED** |
| **ISS-06** | **Sensitivity Statistical Rigor** | Implemented but Not Validated: Sensitivity lab ran only on a single fixed seed. | Upgraded to 30-seed Monte Carlo engine across 5 masking strategies. Outputted full statistical distributions (mean, median, std, IQR, 95% CI). Proved degree/volume masking is far more disruptive than random edge loss. | **RESOLVED** |
| **ISS-07** | **Unbounded Verification Actions** | Unsupported Claim: Verification actions implied automated inter-bank querying and lacked guardrails. | Formalized rule catalog (`ACT-UNRESOLVED-01` through `ACT-KYC-05`), enforced priority sorting and deduplication, and added negative operational boundary phrases to 100% of actions. | **RESOLVED** |
| **ISS-08** | **Replay Canonical Serialization** | Implemented but Not Validated: Replay hashes used non-canonical string formatting vulnerable to key-ordering drift. | Implemented RFC-8785 compliant canonical JSON serialization. Generated SHA-256 manifests for all data, model, and feature assets. Verified bit-level determinism. | **RESOLVED** |

---

## 4. Test Suite Execution Summary

The backend test suite was run across all units and integration boundaries:
- `tests/test_phase1.py`: 38 tests PASSED (data ingestion, triage search, PII masking, graph endpoints)
- `tests/test_evidence_provenance.py`: 3 tests PASSED (traceability, independent recomputation, quality profile)
- `tests/test_verification_engine.py`: 2 tests PASSED (rule triggering, deduplication, precedence, negative boundary phrasing)
- `tests/test_decision_replay.py`: 4 tests PASSED (canonical serialization, manifest verification, replay reconstructibility, tamper detection)
- `tests/test_model_registry.py`: 3 tests PASSED (authoritative model identity, ensemble weight sum, target permutation null baseline)
- `tests/test_differentiator_api_contracts.py`: 6 tests PASSED (endpoint contracts, cached sensitivity retrieval, 404 error handling)
- `tests/test_evidence_observability.py`: 3 tests PASSED (observability denominators, evidence manifests, verification actions)

**Total Test Count:** **59 / 59 tests passing (100% pass rate, 0 failures, 0 regressions).**

---

## 5. Architectural Recommendations & Future Roadmap

1. **Inter-Bank Secure Data Sharing Protocols:**
   - Establish federated or confidential computing protocols (e.g. Privacy-Preserving Record Linkage / Homomorphic Encryption) to resolve `EXTERNAL_COUNTERPARTY` endpoints across banks without violating bank secrecy laws.
2. **Dynamic Subgraph Re-inference:**
   - For next-generation deployments, implement dynamic mini-batch graph neural network (GNN) re-inference to re-score accounts in real-time under hypothetical edge deletion scenarios.
3. **Hardware Security Module (HSM) Replay Attestation:**
   - Upgrade the RFC-8785 canonical hash manifests to include cryptographic digital signatures generated via cloud KMS / PKI hardware tokens, providing non-repudiation in judicial fraud proceedings.
