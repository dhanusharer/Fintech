# MULE-X — Remediation R0 Protected Artifact Integrity & Repository Guard

## 1. Protected Artifact SHA-256 Verification (`11/11` Matched Post-R0)

Verified directly after completion of the R0 nested pilot via `.\.venv-phase3\Scripts\python.exe scripts/phase1c_eval_diagnostics.py --skip-data` (`"status": "PASS"`, `"verified_count": 11`, `"mismatches": []`):

| Artifact | Size (bytes) | SHA-256 Verified | Untouched |
|---|---:|---|---|
| `models/lgb_models.pkl` | 14,255,927 | `429b1435096d13c26290887e5e0dd85cdddd18f3d7ceb1fe3b183e199853d9d7` | `PASS` |
| `models/xgb_models.pkl` | 3,383,153 | `fd8b94e7863047b3d178655e4a97cd08fb6d3de45413774378f5f806efbabfdf` | `PASS` |
| `models/cb_models.pkl` | 1,980,852 | `46f00241ac150ce241f765f5525e432c2bba8e48bce2b256c73be793146f2c0a` | `PASS` |
| `models/feature_cols.pkl` | 2,571 | `27df7fea6a683207ab1761dc8f5cdcc6ddfe8bbfc92f902088828dd37eb7a7ad` | `PASS` |
| `models/ensemble_weights.pkl` | 41 | `95d9696228e73fa627800356e402c4ca55dbf1a94cbccf6b6ebf32ebfa2e6eb0` | `PASS` |
| `models/best_threshold.pkl` | 21 | `eb8a9aef66bf386390319a2e158516fb14cfc0a32192a0cdc96a452e0b27d756` | `PASS` |
| `models/score_transform.pkl` | 59 | `9441f2a419b3167e0d940bf01befb1238fbed6df086902c505a29a307e13c74b` | `PASS` |
| `models/model_registry.json` | 5,962 | `27d48fcccb5ce49f9b64f1474605fae3d8092a3605b7fa88a0240346163972c0` | `PASS` |
| `data/serving/account_dimension.parquet` | 11,396,480 | `3600027400b2791a84041ecf681d3b5a5fb8327e65d8be43d5e25bd2f751a419` | `PASS` |
| `data/serving/account_predictions.parquet` | 1,967,043 | `fbc279167ebd32251e54272e57e0af543357a4a9f1d1244294bd92e6e4d7b61b` | `PASS` |
| `features/all_features_v4.parquet` | 54,213,935 | `4a4e9c9239cb64cd2c4505c6db375928a60c4b716b181a2762e91fe7734a0149` | `PASS` |

---

## 2. Isolation & Scope Guardrails Verification
- **Zero Git Mutability:** Tracked git status unchanged (`M README.md`, `M output/metrics.json`, `M pipeline.py`, `M train_model.py` pre-existing dirty files preserved; zero commits, pushes, PRs, resets, or deletions).
- **Zero Historical Result Overwrites:** `output/research_v2/`, `models/research_v2/`, `features/v5_research/`, `output/temporal_transformer_oof_v1/`, and `reports/FULL_PROTOCOL_A_REPORT.md` + `reports/*_AUDIT.md` remain untouched.
- **Zero Scope Violations:** Optuna disabled (`NOT run`), Protocol B disabled (`NOT started`), test-account predictions (`0` generated), frontend (`0` files touched).
- **New Versioned R0 Output Paths:**
  - `src/research_engine/nested_v3/`
  - `tests/research_engine/test_r0_nested_leakage.py`
  - `output/research_v3_nested/` (`metrics_v3_pilot.json`, `oof_v3_pilot.parquet`, `bootstrap_v3_pilot.json`, `fold_n_o/`, `manifests/`)
  - `models/research_v3_nested/` (`nested_v3_pilot_bundle.joblib`)
  - `reports/remediation_r0/` (7 reports)
