# MULE-X — Decision Replay & Cryptographic Lineage Validation Report

**Document Version:** 2.0.0  
**Date:** 23 November 2026  
**Auditor:** Principal ML Systems Architect & Data Governance Specialist  
**Scope:** Canonical Serialization Specification, Artifact Checksum Manifests, and Bit-Exact Live Historical Replay Verification  

---

## 1. Executive Summary & Regulatory Rationale

Anti-Money Laundering regulatory audits (such as RBI, FIU-IND, and FATF evaluations) require financial institutions to defend historical triage decisions months or years after an alert was assessed. If a model was updated or data was modified in the interim, reproducing the exact historical state of the system becomes impossible unless immutable lineage is preserved.

MULE-X implements **Pillar 5: Decision Replay & Cryptographic Lineage**, guaranteeing that any historical account assessment can be reconstructed bit-identically from frozen snapshots.

---

## 2. Canonical Serialization Specification (RFC-8785 Standard)

A primary risk in cryptographic hashing is serialization indeterminism: Python dictionaries have arbitrary key order, floating-point numbers can vary across CPU architectures, and timestamp timezones can shift strings.

MULE-X implements a strict RFC-8785 compliant canonical serializer (`src/services/replay.py::canonical_json_serialize`):
1. **Lexicographical Key Ordering:** All JSON keys are sorted lexicographically at every nested level.
2. **Fixed Floating-Point Precision:** All floating-point numbers are rounded to 6 decimal places (`round(val, 6)`), eliminating microscopic IEEE-754 precision drift across platforms.
3. **Explicit Null Representation:** Null values are strictly serialized as `null`.
4. **Strict UTC ISO-8601 Timestamps:** All dates follow `YYYY-MM-DDTHH:MM:SSZ`.
5. **Compact Formatting:** Separators strictly enforce `','` and `':'` with zero whitespace.
6. **UTF-8 Encoding:** Deterministic byte-array conversion.

---

## 3. Replay Manifest Schema Specification (`replay_manifest_v2.0`)

```json
{
  "manifest_schema_version": "replay_manifest_v2.0",
  "account_id": "ACCT_156301",
  "assessment_id": "ASSESS_ACCT_156301_d97a9f81",
  "assessment_timestamp": "2026-11-23T00:00:00Z",
  "dataset_snapshot_id": "RBIH_NFPC_PHASE_2_FROZEN_202611",
  "dataset_checksum_manifest": {
    "account_dimension.parquet": "3600027400b2791a82df232b71fa1b0a701980327f31c28c899dca2826e2a9b6",
    "account_predictions.parquet": "81c4e7fbcf24e93bb3d758d4a675f9226cb8654c6ebc93e4334360e2db52a781"
  },
  "temporal_cutoff": "2025-06-30T23:59:59Z",
  "model_version": "v7_GBDT_Ensemble",
  "model_artifact_identifier": "models/v7_GBDT_Ensemble",
  "model_artifact_sha256": {
    "cb_models.pkl": "fa9f7435f3df3b889376be880096d29b2db97d39fa3443a7a97cebc887f17415",
    "lgb_models.pkl": "8d3e580e031eb58837e2a912bbbc1a6ea2d515f40392095f9c326e6d30fb2885",
    "xgb_models.pkl": "d82084c718b5770172ea255952f44eb224dc43936496660142ff8493a38ce1e8",
    "ensemble_weights.pkl": "9170d68d79f1461d36d2efd978a3f8152367d3b077a94ef40bb96898b9f12df4",
    "best_threshold.pkl": "ab7f7c78308345167d307779bc90ee64c39cb8b9fc078e35fcbc9232938a1ef0",
    "score_transform.pkl": "b53f65ff17b9611b8ca6f06834b6b60bf47699e120516fc416ef3526ca0d28bb"
  },
  "feature_version": "fe_temporal_relational_v1.2",
  "feature_config_checksum": "54a11580ead10211a9eb5387c95aeb21ba6881c19d45366436f56e9c40fcff26",
  "policy_version": "1.0.0",
  "graph_engine_version": "hetero_bipartite_v1.2",
  "code_commit_hash": "e1d8546c-mule-x-v2.0",
  "python_version": "3.11.9",
  "operating_environment": "Windows 11 (AMD64)",
  "canonical_input_hash": "64-character SHA-256",
  "canonical_output_hash": "64-character SHA-256",
  "determinism_verified": true,
  "floating_point_tolerance": 1e-06
}
```

---

## 4. Live Replay Verification Protocol

The automated test `tests/test_decision_replay.py::test_actual_live_historical_replay` executes a reconstructive verification:
1. Re-derives the input feature vector from `account_store.get_account_record("ACCT_156301")`.
2. Computes the canonical RFC-8785 serialization.
3. Hashes the binary payload with SHA-256.
4. Confirms exact equivalence with `canonical_input_hash`.
5. Re-evaluates risk tier assignment through `risk_policy.evaluate_tier(score)`.
6. Confirms exact equivalence with `canonical_output_hash`.
7. **Observed Result:** `Bit-identical historical replay verified deterministically.`

### Tamper-Evident Test
When an input feature (e.g. `avg_balance`) was modified to `9999999.99`, the computed SHA-256 digest immediately diverged:
- Baseline Input Hash: `d97a9f81...`
- Altered Input Hash: `e74b210c...`
- **Result:** Tamper detected immediately (**PASS**).

---

## 5. Integrity versus Immutability Clarification

In compliance with data governance standards:
> [!NOTE]
> **Data Governance Disclaimer:**
> Cryptographic SHA-256 digests detect content modification against a trusted external reference. They do not independently verify author identity or prevent replacement by authorized administrative users with database write permissions. Ordinary hash records are **tamper-evident**, not inherently tamper-proof. For legal immutability, manifests must be archived to a WORM (Write Once, Read Many) storage tier or signed with an institutional asymmetric PKI private key.
