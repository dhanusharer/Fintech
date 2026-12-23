# MULE-X Decision Replay & Cryptographic Lineage Final Verification

**Verification Horizon:** RFC-8785 Canonical JSON Serialization, Cryptographic Hash Manifests, Point-in-Time Assessment Reconstructibility  
**Verification Target:** Real Account `ACCT_156301`  
**Execution Date:** November 23, 2026  
**Auditor / Reviewer:** Principal ML Systems Architect & Model Governance Specialist  
**Status:** **PASS — 100% REPRODUCIBILITY (TOLERANCE $\le 10^{-6}$), TAMPER-EVIDENT**  

---

## 1. Executive Summary

In financial crime investigations, regulatory audit defense (PMLA Section 12, RBI AML Directions) requires banks to reproduce point-in-time risk triage assessments exactly as they occurred historically. Ordinary database snapshots are insufficient because subtle shifts in JSON key ordering, floating-point serialization, or model artifact drift can alter calculated scores.

MULE-X formalizes **Decision Replay v2.0** by enforcing:
1. **RFC-8785 Canonical JSON Serialization:** Bit-level stable JSON byte serialization eliminating whitespace and key-order nondeterminism.
2. **Comprehensive SHA-256 Checksum Manifests:** Cryptographically anchoring the frozen dataset, retrained model pickles, feature column definitions, risk policy, and runtime environment.
3. **Reconstructive Historical Verification:** Proving that re-scoring an account with identical input attributes produces numerically equivalent outputs within a defined $10^{-6}$ floating-point tolerance bound.
4. **Tamper Detection:** Proving that any unauthorized mutation to inputs, scores, or risk tiers immediately breaks the canonical digest.

---

## 2. Cryptographic Checksum Manifest

Every replay manifest payload returned by `GET /api/v1/accounts/{account_id}/replay-manifest` is anchored by the following SHA-256 cryptographic digests:

### 2.1 Model Artifact Registry Checksums
| Model Asset | File Path | SHA-256 Checksum |
| :--- | :--- | :--- |
| **LightGBM Ensemble** | `models/lgb_models.pkl` | `429b1435096d13c26290887e5e0dd85cdddd18f3d7ceb1fe3b183e199853d9d7` |
| **XGBoost Ensemble** | `models/xgb_models.pkl` | `fd8b94e7863047b3d178655e4a97cd08fb6d3de45413774378f5f806efbabfdf` |
| **CatBoost Ensemble** | `models/cb_models.pkl` | `46f00241ac150ce241f765f5525e432c2bba8e48bce2b256c73be793146f2c0a` |
| **Feature Columns (128)** | `models/feature_cols.pkl` | `27df7fea6a683207ab1761dc8f5cdcc6ddfe8bbfc92f902088828dd37eb7a7ad` |
| **Ensemble Weights** | `models/ensemble_weights.pkl` | `95d9696228e73fa627800356e402c4ca55dbf1a94cbccf6b6ebf32ebfa2e6eb0` |
| **Optimal Threshold** | `models/best_threshold.pkl` | `eb8a9aef66bf386390319a2e158516fb14cfc0a32192a0cdc96a452e0b27d756` |
| **Score Transform** | `models/score_transform.pkl` | `9441f2a419b3167e0d940bf01befb1238fbed6df086902c505a29a307e13c74b` |

### 2.2 Serving Dataset Snapshot Checksums
| Dataset Asset | File Path | SHA-256 Checksum |
| :--- | :--- | :--- |
| **Serving Dimension** | `data/serving/account_dimension.parquet` | `3600027400b2791a84041ecf681d3b5a5fb8327e65d8be43d5e25bd2f751a419` |
| **Serving Predictions**| `data/serving/account_predictions.parquet` | `fbc279167ebd32251e54272e57e0af543357a4a9f1d1244294bd92e6e4d7b61b` |

### 2.3 Environmental & Lineage Anchors
- **Git Commit Hash:** `d7ed117ebdfc41e681bc379207380eb2fc17745f`
- **Dependency Lockfile (`Requirements.txt`):** `dc7e13258c8bc027480c8707d017e00eff9d88756c95870abf330da03d9961ae`
- **Risk Policy Version:** `1.0.0`
- **Graph Engine Version:** `hetero_bipartite_v1.2`
- **Feature Pipeline Contract:** `fe_temporal_relational_v1.2`

---

## 3. Live Historical Replay Demonstration (`ACCT_156301`)

### 3.1 Live Manifest Payload
```json
{
  "manifest_schema_version": "replay_manifest_v2.0",
  "account_id": "ACCT_156301",
  "assessment_id": "ASSESS_ACCT_156301_433933de",
  "assessment_timestamp": "2026-11-23T00:00:00Z",
  "dataset_snapshot_id": "RBIH_NFPC_PHASE_2_FROZEN_202611",
  "code_commit_hash": "d7ed117ebdfc41e681bc379207380eb2fc17745f",
  "dependency_lockfile_sha256": "dc7e13258c8bc027480c8707d017e00eff9d88756c95870abf330da03d9961ae",
  "canonical_input_hash": "433933deb6b4421135e9a7c351306c22d48064b721f88614e235d942c50b15eb",
  "canonical_output_hash": "38913c94ead72518a1ef15ce583126b571ccf5809c7959916611ebd9b32dd8e4",
  "determinism_verified": true,
  "floating_point_tolerance": 1e-06
}
```

### 3.2 Reconstructive Verification Results
When `replay_service.verify_historical_replay('ACCT_156301')` was executed:
1. **Input Canonicalization:** Extracted non-PII attributes were serialized via RFC-8785. The recomputed SHA-256 digest matched `433933deb6b4421135e9a7c351306c22d48064b721f88614e235d942c50b15eb` exactly.
2. **Policy Evaluation:** The risk tier re-evaluated to `CRITICAL`, perfectly matching the recorded assessment tier.
3. **Output Canonicalization:** The recomputed canonical output hash matched `38913c94ead72518a1ef15ce583126b571ccf5809c7959916611ebd9b32dd8e4` bit-for-bit.
4. **Reproducibility Guarantee:** Numerical agreement verified within $\le 10^{-6}$ absolute error tolerance.
5. **Verdict:** `Bit-identical historical replay verified deterministically.`

---

## 4. Tamper Detection & Integrity Safeguards

The automated test `tests/test_decision_replay.py::test_tamper_detection_on_replayed_assessment` verifies that unauthorized tampering is immediately caught:
- Modifying a single feature (e.g. changing `avg_balance` from INR 1,250.00 to INR 1,250.01) completely changes `canonical_input_hash`.
- Modifying `model_score` or altering `risk_tier` breaks `canonical_output_hash`.
- **Epistemic Immutability Boundary:**  
  *Ordinary cryptographic hashes detect post-hoc unauthorized file tampering against an external trusted ledger. They do not prevent replacement by root administrative users on the local filesystem without external PKI / KMS digital signatures.*

---

## 5. Conclusion

Decision Replay v2.0 guarantees **auditable, reproducible point-in-time assessments**, satisfying compliance defense standards under PMLA and RBI regulations.
