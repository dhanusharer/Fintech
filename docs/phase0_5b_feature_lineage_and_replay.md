# MULE-X — Phase 0.5B Feature Lineage, Provenance & Verifiable Decision Replay

**Phase:** 0.5B | **Manifest Version:** `feature_lineage_v1.0` | **Feature Version:** `v4_128_leakage_free`

---

## 1. Frozen Model-Input Contract

- **Feature Specification (`models/feature_cols.pkl`):** `128` ordered columns (`sha256: 27df7fea6a683207ab1761dc8f5cdcc6ddfe8bbfc92f902088828dd37eb7a7ad`)
- **Frozen Feature Matrix (`features/all_features_v4.parquet`):** `160,153` rows, `160,153` unique `account_id`s, `0` duplicates (`sha256: 4a4e9c9239cb64cd2c4505c6db375928a60c4b716b181a2762e91fe7734a0149`)
- **Cross-Artifact Alignment:** `aligned_with_account_dimension=True`, `aligned_with_account_predictions=True`, `all_128_ordered_columns_present=True`
- **Raw Null Inventory (among 128 active columns):** `f_dormant_months`: `3,350` nulls; `f_bal_near_zero_v2`: `159,415` nulls (`99.54%` null).
- **Inference Missing-Value Representation:** Raw `NaN`/`None` values are preserved explicitly as JSON `null` in canonical input fingerprinting and coerced deterministically via `.fillna(0).values.astype(np.float32)` during GBDT scoring.
- **Excluded Non-Active Parquet Columns (`19`):** `f_account_frozen`, `f_ever_frozen`, `f_freeze_unfreeze`, `f_days_frozen`, `f_branch_is_hotspot`, `f_account_at_flagged_branch`, `f_account_at_top5_hotspot`, `f_cp2_n_hot_cps`, `f_cp2_hot_cp_ratio`, `f_cp2_max_mule_score`, `f_cp2_mean_mule_score`, `f_cp2_top3_mule_score`, `f_cp2_mule_vol`, `f_cp2_mule_vol_ratio`, `f_cp2_log_mule_vol`, `f_cp2_weighted_mule_score`, `f_cp2_has_hot_cp`, `f_cp2_n_cps`, `f_cp2_avg_cp_mule_score`

## 2. Provenance Status Summary

| Provenance Status | Count | Definition |
| :--- | :---: | :--- |
| `SOURCE_REPRODUCIBLE` | **103** | Exact generating script, function, source tables, source columns, and formula verified in `feature_builders/build_features.py` (90) or `feature_builders/add_geo_features.py` (13). |
| `SOURCE_PARTIALLY_IDENTIFIED` | **0** | Partial source code without complete formula (none observed; all missing-builder features lacked source formulas). |
| `ARTIFACT_ONLY` | **21** | Materialized in frozen `feature_cols.pkl` / `all_features_v4.parquet` and named in downstream audit/ablation/XAI/submission scripts, but zero generating formula exists in the repository. |
| `UNKNOWN_PROVENANCE` | **4** | Materialized only in frozen binary/parquet artifacts with zero generating code and zero repository/documentation references (`f_bal_volatility`, `f_bal_near_zero_v2`, `f_amount_cv`, `f_passthrough_index`). |

## 3. Investigation of the 25 Features Absent from Builders & 4 Unresolved Cases

- **Downstream-Only (`ARTIFACT_ONLY`, 21 features):** `f_graph_in_degree`, `f_graph_out_degree`, `f_graph_in_vol`, `f_graph_out_vol`, `f_graph_passthrough`, `f_graph_fan_in`, `f_graph_fan_out`, `f_graph_vol_asym`, `f_graph_in_count`, `f_graph_out_count`, `f_burst_ratio`, `f_dormant_months`, `f_sudden_activation`, `f_avg_drain_days`, `f_fast_drain_ratio`, `f_smurf_ratio`, `f_weekday_only`, `f_morning_ratio`, `f_slow_burn`, `f_cp_novelty`, `f_txn_acceleration`. Downstream scripts (`scripts/run_scientific_validation_and_ablation.py`, `audit/run_independent_audit_verification.py`, `experiments/meta_model_experiment.py`, `explain_xai.py`, `make_submission.py`, `docs/model_registry_audit.md`) only group or filter these names without source formulas.
- **Unresolved (`UNKNOWN_PROVENANCE`, 4 features):**
  1. `f_bal_volatility` (index 102, `float64`, 0 nulls, range `0.0..2.2345`) — zero source/doc references; distinct from builder-generated `f_balance_volatility` (index 70).
  2. `f_bal_near_zero_v2` (index 103, `float64`, **159,415 nulls / 99.54%**, range `0.0..0.2827`) — zero source/doc references; distinct from `f_bal_near_zero_v3` (index 115) and `f_near_zero_bal_ratio` (index 79).
  3. `f_amount_cv` (index 122, `float64`, 0 nulls, range `0.0..71.2029`) — zero source/doc references.
  4. `f_passthrough_index` (index 125, `float64`, 0 nulls, range `0.0..0.5000`) — zero source/doc references; distinct from `f_passthrough_ratio` (index 46).
- **Governance Constraint:** No formulas were guessed or reverse-engineered; all 25 remain frozen in `all_features_v4.parquet` / `feature_cols.pkl` until a governed v5 feature rebuild milestone.

## 4. Account-Level 128-Feature Input Fingerprint Specification

- Implemented in `src/services/feature_lineage.py` (`compute_model_input_fingerprint`) and exposed via `src/services/replay.py` (`ReplayManifestResponse.canonical_input_hash` / `input_features_hash`).
- Serializes `{account_id, feature_version, feature_snapshot_version, observation_cutoff, ordered_feature_names, ordered_feature_values}` with RFC-8785 key sorting, ordered arrays (detecting column reordering), `-0.0 -> 0.0` canonicalization, explicit `NaN`/`None` -> JSON `null`, and `round(float, 10)`. Raw 128-feature values are redacted from public API responses (`raw_feature_values_redacted: true`).

## 5. Decision Replay Methodology & Dynamic Execution Provenance

- Replaced static hardcoded metadata in `src/services/replay.py` with runtime derivation: Git HEAD commit hash (`git rev-parse HEAD`), working-tree dirty status & count (`git status --porcelain`), active `source_code_fingerprint` across `src/`, `configs/`, `risk_policy.yaml`, `scripts/retrain_leakage_free_ensemble.py`, and `run_server.py`, live SHA-256 digests of `models/*.pkl`, `models/model_registry.json`, `Requirements.txt`, `account_dimension.parquet`, `account_predictions.parquet`, `all_features_v4.parquet`, runtime Python & ML package versions, and stored `scored_at` assessment timestamp.

## 6. Historical Inference Replay Comparison Results

- Original serving procedure verified in `scripts/retrain_leakage_free_ensemble.py`: `feats[feature_cols].fillna(0).values.astype(np.float32)` -> mean across 5 LightGBM (`0.60`), 5 XGBoost (`0.35`), and 5 CatBoost (`0.05`) fold classifiers -> `np.clip(np.power(np.float32(raw), 0.85), 0.001, 0.999)`.
- **18-Account Stratified Verification Sample** (`train` and `test` splits, including accounts with missing `f_dormant_months` and missing/non-missing `f_bal_near_zero_v2`, plus pilot accounts `ACCT_097111`, `ACCT_156301`, `ACCT_006862`, `ACCT_073424`, `ACCT_000002`): **Max absolute error = `0.00e+00`**, **Max relative error = `0.00e+00`**, `18/18` within `1e-6` (`VERIFIED_MATCH`).

## 7. Sensitivity Lab Limitations & Claim Semantics

- The runtime Sensitivity Lab simulates edge/window masking on transaction counterparty graphs and checks structural degree, turnover retention, and heuristic verification action rules **without re-scoring the GBDT ensemble** (`ml_model_rescored: false`, `risk_score_delta: 0.0` by construction).
- Aggregate verdicts were corrected from `HIGHLY_ROBUST` / `MODERATELY_SENSITIVE` / `HIGHLY_FRAGILE` to `STRUCTURAL_STABILITY_ONLY` / `MODERATE_STRUCTURAL_SENSITIVITY` / `HIGH_STRUCTURAL_FRAGILITY` with `evaluation_scope: "STRUCTURAL_NETWORK_ONLY"` and explicit UI/API disclosures.

## 8. Complete 128-Feature Lineage Table

| Pos | Feature Name | Dtype | Nulls | Provenance Status | Generator / Evidence |
| :---: | :--- | :--- | ---: | :--- | :--- |
| 0 | `f_account_age_days` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:57 (build_static_features) |
| 1 | `f_customer_age` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:58 (build_static_features) |
| 2 | `f_relationship_days` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:59 (build_static_features) |
| 3 | `f_is_new_account` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:60 (build_static_features) |
| 4 | `f_days_since_mobile_update` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:61 (build_static_features) |
| 5 | `f_recent_mobile_change` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:62 (build_static_features) |
| 6 | `f_days_since_kyc` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:63 (build_static_features) |
| 7 | `f_kyc_non_compliant` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:65 (build_static_features) |
| 8 | `f_log_avg_balance` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:66 (build_static_features) |
| 9 | `f_log_monthly_avg_balance` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:67 (build_static_features) |
| 10 | `f_avg_balance_raw` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:68 (build_static_features) |
| 11 | `f_near_zero_balance` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:69 (build_static_features) |
| 12 | `f_product_family_enc` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:70 (build_static_features) |
| 13 | `f_rural_branch` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:71 (build_static_features) |
| 14 | `f_no_nomination` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:72 (build_static_features) |
| 15 | `f_num_chequebooks` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:73 (build_static_features) |
| 16 | `f_mobile_banking` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:74 (build_static_features) |
| 17 | `f_internet_banking` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:75 (build_static_features) |
| 18 | `f_has_atm_card` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:76 (build_static_features) |
| 19 | `f_digital_footprint` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:77 (build_static_features) |
| 20 | `f_kyc_doc_count` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:80 (build_static_features) |
| 21 | `f_nri` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:81 (build_static_features) |
| 22 | `f_joint_account` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:82 (build_static_features) |
| 23 | `f_days_since_address_update` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:83 (build_static_features) |
| 24 | `f_days_since_passbook_update` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:84 (build_static_features) |
| 25 | `f_pin_mismatch` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:85 (build_static_features) |
| 26 | `f_high_risk_scheme` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:87 (build_static_features) |
| 27 | `f_product_count` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:91 (build_static_features) |
| 28 | `f_loan_to_savings` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:92 (build_static_features) |
| 29 | `f_log_branch_turnover` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:93 (build_static_features) |
| 30 | `f_branch_type_enc` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:94 (build_static_features) |
| 31 | `f_acct_near_rel_start` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:96 (build_static_features) |
| 32 | `f_very_new_account` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:104 (build_static_features) |
| 33 | `f_no_cheque_digital` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:106 (build_static_features) |
| 34 | `f_is_overdraft` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:108 (build_static_features) |
| 35 | `f_multi_account_customer` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:111 (build_static_features) |
| 36 | `f_num_accounts_customer` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:112 (build_static_features) |
| 37 | `f_bal_quarterly_monthly_ratio` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:114 (build_static_features) |
| 38 | `f_low_branch_employees` | `int64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:117 (build_static_features) |
| 39 | `f_branch_employee_count` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:118 (build_static_features) |
| 40 | `f_txn_count` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:440 (build_transaction_features) |
| 41 | `f_total_credit` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:441 (build_transaction_features) |
| 42 | `f_total_debit` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:442 (build_transaction_features) |
| 43 | `f_avg_txn_amount` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:443 (build_transaction_features) |
| 44 | `f_std_txn_amount` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:444 (build_transaction_features) |
| 45 | `f_max_txn_amount` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:445 (build_transaction_features) |
| 46 | `f_passthrough_ratio` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:448 (build_transaction_features) |
| 47 | `f_structuring_count` | `int16` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:450 (build_transaction_features) |
| 48 | `f_structuring_ratio` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:451 (build_transaction_features) |
| 49 | `f_round_amount_ratio` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:452 (build_transaction_features) |
| 50 | `f_unique_counterparties` | `int16` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:453 (build_transaction_features) |
| 51 | `f_fan_in_ratio` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:454 (build_transaction_features) |
| 52 | `f_fan_out_ratio` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:455 (build_transaction_features) |
| 53 | `f_upi_fraction` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:456 (build_transaction_features) |
| 54 | `f_atm_fraction` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:457 (build_transaction_features) |
| 55 | `f_cash_deposit_fraction` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:458 (build_transaction_features) |
| 56 | `f_interaccount_fraction` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:459 (build_transaction_features) |
| 57 | `f_night_txn_ratio` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:460 (build_transaction_features) |
| 58 | `f_weekend_txn_ratio` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:461 (build_transaction_features) |
| 59 | `f_month_end_txn_ratio` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:462 (build_transaction_features) |
| 60 | `f_active_span_days` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:463 (build_transaction_features) |
| 61 | `f_unique_active_days` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:464 (build_transaction_features) |
| 62 | `f_txn_density` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:465 (build_transaction_features) |
| 63 | `f_recent_30d_count` | `int16` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:466 (build_transaction_features) |
| 64 | `f_burst_index` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:467 (build_transaction_features) |
| 65 | `f_salary_cycle_credits` | `int16` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:468 (build_transaction_features) |
| 66 | `f_reversal_count` | `int8` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:469 (build_transaction_features) |
| 67 | `f_reversal_ratio` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:470 (build_transaction_features) |
| 68 | `f_avg_mcc_anomaly` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:471 (build_transaction_features) |
| 69 | `f_max_mcc_anomaly` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:472 (build_transaction_features) |
| 70 | `f_balance_volatility` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:480 (build_transaction_features) |
| 71 | `f_min_balance` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:481 (build_transaction_features) |
| 72 | `f_geo_spread` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:487 (build_transaction_features) |
| 73 | `f_unique_ips` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:490 (build_transaction_features) |
| 74 | `f_ip_per_txn` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:491 (build_transaction_features) |
| 75 | `f_ip_prefix_nuniq` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:493 (build_transaction_features) |
| 76 | `f_ip_prefix_ratio` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:494 (build_transaction_features) |
| 77 | `f_clt_cash_fraction` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:497 (build_transaction_features) |
| 78 | `f_loan_txn_fraction` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:499 (build_transaction_features) |
| 79 | `f_near_zero_bal_ratio` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:503 (build_transaction_features) |
| 80 | `f_negative_bal_ratio` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:504 (build_transaction_features) |
| 81 | `f_balance_range` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:506 (build_transaction_features) |
| 82 | `f_min_balance_raw` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:507 (build_transaction_features) |
| 83 | `f_geo_range` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:511 (build_transaction_features) |
| 84 | `f_geo_spread_lat` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:512 (build_transaction_features) |
| 85 | `f_lat_range` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:516 (build_transaction_features) |
| 86 | `f_lon_range` | `float32` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:517 (build_transaction_features) |
| 87 | `f_shared_counterparties` | `int16` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:557 (build_graph_features) |
| 88 | `f_total_cp_connections` | `int16` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:558 (build_graph_features) |
| 89 | `f_graph_in_degree` | `int64` | 0 | `ARTIFACT_ONLY` | *(Absent from builders)* |
| 90 | `f_graph_out_degree` | `int64` | 0 | `ARTIFACT_ONLY` | *(Absent from builders)* |
| 91 | `f_graph_in_vol` | `float64` | 0 | `ARTIFACT_ONLY` | *(Absent from builders)* |
| 92 | `f_graph_out_vol` | `float64` | 0 | `ARTIFACT_ONLY` | *(Absent from builders)* |
| 93 | `f_graph_passthrough` | `float64` | 0 | `ARTIFACT_ONLY` | *(Absent from builders)* |
| 94 | `f_graph_fan_in` | `float64` | 0 | `ARTIFACT_ONLY` | *(Absent from builders)* |
| 95 | `f_graph_fan_out` | `float64` | 0 | `ARTIFACT_ONLY` | *(Absent from builders)* |
| 96 | `f_graph_vol_asym` | `float64` | 0 | `ARTIFACT_ONLY` | *(Absent from builders)* |
| 97 | `f_graph_in_count` | `int64` | 0 | `ARTIFACT_ONLY` | *(Absent from builders)* |
| 98 | `f_graph_out_count` | `int64` | 0 | `ARTIFACT_ONLY` | *(Absent from builders)* |
| 99 | `f_burst_ratio` | `float64` | 0 | `ARTIFACT_ONLY` | *(Absent from builders)* |
| 100 | `f_dormant_months` | `float64` | 3,350 | `ARTIFACT_ONLY` | *(Absent from builders)* |
| 101 | `f_sudden_activation` | `float64` | 0 | `ARTIFACT_ONLY` | *(Absent from builders)* |
| 102 | `f_bal_volatility` | `float64` | 0 | `UNKNOWN_PROVENANCE` | *(Absent from builders)* |
| 103 | `f_bal_near_zero_v2` | `float64` | 159,415 | `UNKNOWN_PROVENANCE` | *(Absent from builders)* |
| 104 | `f_avg_drain_days` | `float64` | 0 | `ARTIFACT_ONLY` | *(Absent from builders)* |
| 105 | `f_fast_drain_ratio` | `float64` | 0 | `ARTIFACT_ONLY` | *(Absent from builders)* |
| 106 | `f_geo_spread_km` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/add_geo_features.py:168 (add_geo_features.main) |
| 107 | `f_geo_lat_std` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/add_geo_features.py:169 (add_geo_features.main) |
| 108 | `f_geo_lon_std` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/add_geo_features.py:170 (add_geo_features.main) |
| 109 | `f_geo_unique_locs` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/add_geo_features.py:171 (add_geo_features.main) |
| 110 | `f_ip_nuniq_v2` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/add_geo_features.py:172 (add_geo_features.main) |
| 111 | `f_ip_prefix_nuniq_v2` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/add_geo_features.py:173 (add_geo_features.main) |
| 112 | `f_bal_range` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/add_geo_features.py:174 (add_geo_features.main) |
| 113 | `f_bal_std` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/add_geo_features.py:175 (add_geo_features.main) |
| 114 | `f_bal_cv_v2` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/add_geo_features.py:176 (add_geo_features.main) |
| 115 | `f_bal_near_zero_v3` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/add_geo_features.py:177 (add_geo_features.main) |
| 116 | `f_bal_negative_ratio` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/add_geo_features.py:178 (add_geo_features.main) |
| 117 | `f_txn_bal_ratio` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/add_geo_features.py:179 (add_geo_features.main) |
| 118 | `f_high_bal_ratio` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/add_geo_features.py:180 (add_geo_features.main) |
| 119 | `f_smurf_ratio` | `float64` | 0 | `ARTIFACT_ONLY` | *(Absent from builders)* |
| 120 | `f_weekday_only` | `float64` | 0 | `ARTIFACT_ONLY` | *(Absent from builders)* |
| 121 | `f_morning_ratio` | `float64` | 0 | `ARTIFACT_ONLY` | *(Absent from builders)* |
| 122 | `f_amount_cv` | `float64` | 0 | `UNKNOWN_PROVENANCE` | *(Absent from builders)* |
| 123 | `f_slow_burn` | `float64` | 0 | `ARTIFACT_ONLY` | *(Absent from builders)* |
| 124 | `f_credit_debit_ratio` | `float64` | 0 | `SOURCE_REPRODUCIBLE` | feature_builders/build_features.py:446 (build_transaction_features) |
| 125 | `f_passthrough_index` | `float64` | 0 | `UNKNOWN_PROVENANCE` | *(Absent from builders)* |
| 126 | `f_cp_novelty` | `float64` | 0 | `ARTIFACT_ONLY` | *(Absent from builders)* |
| 127 | `f_txn_acceleration` | `float64` | 0 | `ARTIFACT_ONLY` | *(Absent from builders)* |
