# MULE-X — R1: Protected Artifact Integrity & Isolation Report

**Preflight Check:** [`preflight_r1.json`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/full_protocol_a/preflight_r1.json)  
**Post-Run Diagnostic Gate:** `scripts/phase1c_eval_diagnostics.py --skip-data` -> `status: PASS`, `verified_count: 11`, `mismatches: []`

---

## 1. Protected Artifact SHA-256 Registry (`11/11` Verified Unchanged)

| # | Protected Artifact Path | Exists | Verified SHA-256 | Matches Gate 0 Baseline |
|---:|---|---:|---|---:|
| 1 | `models/lgb_models.pkl` | `true` | `429b1435096d13c26290887e5e0dd85cdddd18f3d7ceb1fe3b183e199853d9d7` | `true` |
| 2 | `models/xgb_models.pkl` | `true` | `fd8b94e7863047b3d178655e4a97cd08fb6d3de45413774378f5f806efbabfdf` | `true` |
| 3 | `models/cb_models.pkl` | `true` | `46f00241ac150ce241f765f5525e432c2bba8e48bce2b256c73be793146f2c0a` | `true` |
| 4 | `models/feature_cols.pkl` | `true` | `27df7fea6a683207ab1761dc8f5cdcc6ddfe8bbfc92f902088828dd37eb7a7ad` | `true` |
| 5 | `models/ensemble_weights.pkl` | `true` | `95d9696228e73fa627800356e402c4ca55dbf1a94cbccf6b6ebf32ebfa2e6eb0` | `true` |
| 6 | `models/best_threshold.pkl` | `true` | `eb8a9aef66bf386390319a2e158516fb14cfc0a32192a0cdc96a452e0b27d756` | `true` |
| 7 | `models/score_transform.pkl` | `true` | `9441f2a419b3167e0d940bf01befb1238fbed6df086902c505a29a307e13c74b` | `true` |
| 8 | `models/model_registry.json` | `true` | `27d48fcccb5ce49f9b64f1474605fae3d8092a3605b7fa88a0240346163972c0` | `true` |
| 9 | `data/serving/account_dimension.parquet` | `true` | `3600027400b2791a84041ecf681d3b5a5fb8327e65d8be43d5e25bd2f751a419` | `true` |
| 10 | `data/serving/account_predictions.parquet` | `true` | `fbc279167ebd32251e54272e57e0af543357a4a9f1d1244294bd92e6e4d7b61b` | `true` |
| 11 | `features/all_features_v4.parquet` | `true` | `4a4e9c9239cb64cd2c4505c6db375928a60c4b716b181a2762e91fe7734a0149` | `true` |

---

## 2. Boundary & Non-Modification Checklist

| Constraint | Status | Verification Evidence |
|---|---|---|
| Protocol B & Optuna disabled | **Enforced** | `experiment_manifest.json`: `"optuna_enabled": false`, `"protocol_b_enabled": false` |
| Test predictions (`64,062` accounts) NOT generated | **Enforced** | `experiment_manifest.json`: `"test_predictions_generated": false`; `outer_oof_predictions.parquet` rows = `96,091`, `test_overlap = 0` |
| Conserved Phase 2D2 Transformer untouched | **Verified** | Referenced read-only from `EVAL_V2_OOF_PATH` (`conserved_transformer_oof_fold_provenance_exact = true`) |
| Production FastAPI / React frontend untouched | **Verified** | Zero edits outside `src/research_engine/`, `output/research_v3_nested/full_protocol_a/`, `models/research_v3_nested/full_protocol_a/`, `reports/remediation_r1/` |
| Prior Protocol A v2 & R0 Pilot outputs preserved | **Verified** | All R1 outputs written strictly to versioned `full_protocol_a/` and `reports/remediation_r1/` paths |
| Automated regression & leakage tests | **PASS** | `tests/research_engine`: `12 passed`; `.venv-phase3` offline suites: `50 passed`; `.venv-phase2b`: `2 passed` |
