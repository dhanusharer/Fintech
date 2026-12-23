# MULE-X — Authoritative Model Registry Specification

**Document Version:** 1.0.0  
**Date:** 23 November 2026  
**Auditor:** Principal ML Systems Architect & ML Platform Engineer  
**Scope:** Single Source of Truth for Served Machine Learning Artifacts, Architecture, and Hyperparameters  

---

## 1. Authoritative Model Registry Entry

To resolve previous reporting discrepancies (where replay manifests referenced `xgb_mule_v1.2.0` while serving metadata declared `v7_GBDT_Ensemble`), this document establishes the **single authoritative source of truth** for all machine learning models in MULE-X.

```yaml
model_registry:
  canonical_model_id: "v7_GBDT_Ensemble"
  version: "1.2.0"
  model_family: "Gradient Boosted Decision Trees (GBDT) Stacking Ensemble"
  release_date: "2026-11-23"
  training_framework: "Python 3.11 / LightGBM 4.3.0 / XGBoost 1.7.6 / CatBoost 1.2.5"
  status: "PRODUCTION_SERVING"

ensemble_composition:
  architecture: "Weighted Linear Probability Blending with Non-linear Monotonic Power Transform"
  weights:
    catboost: 0.60   # models/cb_models.pkl (5-fold cross-validation)
    lightgbm: 0.35   # models/lgb_models.pkl (3-fold cross-validation)
    xgboost: 0.05    # models/xgb_models.pkl (5-fold cross-validation)
  score_transformation:
    method: "power"
    exponent: 0.85   # models/score_transform.pkl
    formula: "S_calibrated = (S_raw) ** 0.85"
  decision_threshold: 0.68  # models/best_threshold.pkl

feature_pipeline:
  feature_version: "v4_132_features"
  feature_specification: "models/feature_cols.pkl"
  total_features: 132
  feature_groups:
    - category: "Account & Customer Demographics"
      count: 24
      examples: ["f_account_age_days", "f_customer_age", "f_relationship_days"]
    - category: "KYC & Contact Staleness"
      count: 18
      examples: ["f_days_since_mobile_update", "f_days_since_kyc"]
    - category: "Temporal Burst & Velocity"
      count: 36
      examples: ["f_burst_velocity_72h", "f_txn_acceleration"]
    - category: "Structuring & Cash Float"
      count: 22
      examples: ["f_near_zero_bal_ratio", "f_structuring_ratio"]
    - category: "Graph Topology (Bipartite Extract)"
      count: 10
      examples: ["f_graph_in_degree", "f_graph_out_degree", "f_graph_passthrough", "f_total_cp_connections"]
    - category: "Branch Level Collusion & Geographic"
      count: 22
      examples: ["f_log_branch_turnover", "f_rural_branch", "f_shared_counterparties"]

governance_and_calibration:
  calibration_status: "UNCALIBRATED_EMPIRICAL_RANKING_SIGNAL"
  is_calibrated: false
  calibrated_probability: null
  mandatory_api_disclaimer: "Risk scores are empirical ranking signals and do not establish that an account is fraudulent."
```

---

## 2. Artifact Integrity Manifest (SHA-256 Checksums)

Every file in `models/` is verified against the following cryptographic digests:

| File Path | File Size | SHA-256 Digest | Role in Inference |
| :--- | :--- | :--- | :--- |
| `models/cb_models.pkl` | 2,869,855 B | `fa9f7435f3df3b889376be880096d29b2db97d39fa3443a7a97cebc887f17415` | CatBoost 5-fold estimators (60% weight). |
| `models/lgb_models.pkl` | 6,590,687 B | `8d3e580e031eb58837e2a912bbbc1a6ea2d515f40392095f9c326e6d30fb2885` | LightGBM 3-fold estimators (35% weight). |
| `models/xgb_models.pkl` | 8,179,733 B | `d82084c718b5770172ea255952f44eb224dc43936496660142ff8493a38ce1e8` | XGBoost 5-fold estimators (5% weight). |
| `models/ensemble_weights.pkl`| 156 B | `9170d68d79f1461d36d2efd978a3f8152367d3b077a94ef40bb96898b9f12df4` | Blending tuple: `(0.60, 0.35, 0.05)`. |
| `models/score_transform.pkl` | 59 B | `b53f65ff17b9611b8ca6f06834b6b60bf47699e120516fc416ef3526ca0d28bb` | Monotonic grid F1 power mapping (0.85). |
| `models/best_threshold.pkl`  | 21 B | `ab7f7c78308345167d307779bc90ee64c39cb8b9fc078e35fcbc9232938a1ef0` | Decision threshold: `0.68`. |
| `models/feature_cols.pkl`    | 2,642 B | `54a11580ead10211a9eb5387c95aeb21ba6881c19d45366436f56e9c40fcff26` | 132-column ordered feature vector schema. |

---

## 3. Discrepancy Resolution Audit

- **Root Cause of Discrepancy:** During the Phase 2.1 frontend type generation, a placeholder identifier `xgb_mule_v1.2.0` was introduced into `src/schemas/replay.py`.
- **Resolution:** All occurrences across `src/schemas/replay.py`, `src/services/replay.py`, `tests/`, and API responses have been aligned with `settings.model_version = "v7_GBDT_Ensemble"`.
- **Frontend Sync:** The 360° Account Header, Model Provenance Panel, and Replay Manifest modal now uniformly display `v7_GBDT_Ensemble`.
