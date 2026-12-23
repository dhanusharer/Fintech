# MULE-X — TDR-12 Full-Corpus Protocol A Completion & Acceptance Report

- **Generated UTC:** `2026-12-02T21:01:25.284876+00:00`
- **Protocol Scope:** Full-corpus Protocol A ONLY (`cutoff <= 2025-06-30T23:59:59Z`)
- **Exclusions Enforced:** Optuna disabled (`run_optuna=False`), Protocol B NOT run, `0` test-account predictions generated, Phase 2D2 Transformer NOT retrained, production/serving baseline untouched (`11/11` SHA-256 verified).

## 1. Feature Counts & Validation Summary

- **Total Corpus Accounts:** `160,153` (`96,091` train + `64,062` test)
- **Static + Transaction Candidate Features (Modules A–M, P):** `653`
- **Fold-Isolated Candidate Features (Modules N, O):** `40`
- **Total New Protocol A Features (`feature_manifest_pa.csv`):** `693` (`693` manifest entries, `0` missing)
- **Combined Pool with Legacy `clean_128` (`E4b`):** `821` features
- **Retained Post-Pruning (`E5+`, threshold `|r| > 0.992`, `clean_128` protected):** `653` base/static + `40` N/O = **`693` retained features** (`15` constant + `113` collinear dropped on train rows only)

### Per-Module Validation (`gate5_module_telemetry_pa.json`)

| Module | Rows | Cols | Max Missing % | Dup Cols | Leakage Hits | RSS (GiB) | Duration (s) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `mod_f` | 160,153 | 54 | 0.0 | 0 | 0 | 0.434 | 0.0 | `PASS` |
| `mod_g` | 160,153 | 65 | 0.0 | 0 | 0 | 0.503 | 0.0 | `PASS` |
| `mod_h` | 160,153 | 44 | 0.0 | 0 | 0 | 0.545 | 0.0 | `PASS` |
| `mod_l` | 160,153 | 36 | 0.0 | 0 | 0 | 0.576 | 0.0 | `PASS` |
| `mod_m` | 160,153 | 25 | 0.0 | 0 | 0 | 0.604 | 0.0 | `PASS` |
| `mod_a` | 160,153 | 55 | 0.0 | 0 | 0 | 0.459 | 1.22 | `PASS` |
| `mod_b` | 160,153 | 90 | 0.0 | 0 | 0 | 0.693 | 2.21 | `PASS` |
| `mod_c` | 160,153 | 53 | 0.0 | 0 | 0 | 0.721 | 0.96 | `PASS` |
| `mod_d` | 160,153 | 60 | 0.0 | 0 | 0 | 0.746 | 1.36 | `PASS` |
| `mod_e` | 160,153 | 45 | 0.0 | 0 | 0 | 0.761 | 0.6 | `PASS` |
| `mod_i` | 160,153 | 40 | 0.0 | 0 | 0 | 0.771 | 0.75 | `PASS` |
| `mod_j` | 160,153 | 42 | 0.0 | 0 | 0 | 0.788 | 0.72 | `PASS` |
| `mod_k` | 160,153 | 34 | 0.0 | 0 | 0 | 0.795 | 0.64 | `PASS` |
| `mod_p` | 160,153 | 10 | 0.0 | 0 | 0 | 1.419 | 0.3 | `PASS` |
| `mod_n_o_fold1..5` | 160,153 | 40 | 0.0 | 0 | 0 | 1.707 | 684.81 | `PASS` |

## 2. Model-by-Model & Module-Wise Ablation Results (`96,091` Accounts, 5-Fold CV)

| Experiment ID | Feats | ROC-AUC | PR-AUC (AP) | dAUC vs E0 (p-val) | dAP vs E0 (p-val) | Brier | ECE | F1@0.50 | F1 Fold-Honest | F1@OOF-Opt (th) | Time (s) |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---|---:|
| `E0_baseline_128_lgb` | 128 | `0.952743` | `0.742806` | baseline | baseline | 0.010017 | 0.005308 | 0.794059 | 0.792208 | `0.796280` (@0.46) | 29.88 |
| `E1_v4_plus_txn_vel_struct` | 281 | `0.955206` | `0.757229` | +0.003182 (p=0.049785) | +0.011554 (p=0.044078) | 0.009411 | 0.005050 | 0.812420 | 0.811536 | `0.813106` (@0.51) | 62.35 |
| `E2_E1_plus_temporal` | 371 | `0.955901` | `0.765050` | +0.003432 (p=0.12893) | +0.017561 (p=0.01035) | 0.009463 | 0.005147 | 0.804693 | 0.806313 | `0.806967` (@0.48) | 76.92 |
| `E3_E2_plus_flow_ch_geo_bal` | 547 | `0.957337` | `0.789899` | +0.004932 (p=0.045793) | +0.030148 (p=0.0164) | 0.007675 | 0.003567 | 0.848154 | 0.846939 | `0.848154` (@0.50) | 96.81 |
| `E4a_E3_plus_graph_motif_static` | 781 | `0.955698` | `0.791441` | +0.003684 (p=0.018849) | +0.041810 (p=0.004911) | 0.007468 | 0.003231 | 0.849101 | 0.850521 | `0.851632` (@0.44) | 128.93 |
| `E4b_full_candidates_plus_fold_NO` | 821 | `0.954528` | `0.789517` | +0.001720 (p=0.616733) | +0.035702 (p=0.005387) | 0.007409 | 0.003184 | 0.853299 | 0.852281 | `0.853667` (@0.49) | 135.91 |
| `E5a_pruned_lgb_gbdt` | 693 | `0.955002` | `0.788208` | +0.002389 (p=0.09337) | +0.038240 (p=0.011814) | 0.007413 | 0.002982 | 0.853149 | 0.852792 | `0.853411` (@0.49) | 118.13 |
| `E5b_pruned_lgb_dart` | 693 | `0.955143` | `0.768732` | +0.004055 (p=0.013209) | +0.038395 (p=0.00286) | 0.013272 | 0.074086 | 0.848270 | 0.850733 | `0.851711` (@0.59) | 173.83 |
| `E6_pruned_xgboost` | 693 | `0.949817` | `0.758345` | +0.001170 (p=0.537944) | +0.041906 (p=0.00661) | 0.113414 | 0.309438 | 0.822883 | 0.832358 | `0.834196` (@0.55) | 68.34 |
| `E7_pruned_catboost` | 693 | `0.953973` | `0.766276` | +0.005096 (p=0.035579) | +0.031132 (p=0.001601) | 0.014139 | 0.055594 | 0.831604 | 0.84781 | `0.849201` (@0.70) | 95.35 |
| `E8_pruned_extratrees` | 693 | `0.953394` | `0.766124` | +0.002260 (p=0.109387) | +0.029197 (p=0.017967) | 0.017781 | 0.076744 | 0.757023 | 0.845463 | `0.845463` (@0.68) | 149.8 |
| `E9a_pytorch_resmlp_cuda` | 693 | `0.948893` | `0.756560` | -0.002506 (p=0.086348) | +0.024062 (p=0.011965) | 0.013646 | 0.024898 | 0.769997 | 0.827511 | `0.833184` (@0.86) | 98.4 |
| `E9b_conserved_phase2d2_transformer` | 1 | `0.951398` | `0.765911` | +0.000078 (p=0.944047) | +0.029737 (p=0.024043) | 0.007802 | 0.006505 | 0.860635 | 0.860431 | `0.860903` (@0.88) | 0.0 |
| `E5d_soft_weighted_label_audit_lgb` | 693 | `0.955282` | `0.781450` | +0.003090 (p=0.017226) | +0.041457 (p=0.007435) | 0.007525 | 0.003061 | 0.842402 | 0.858745 | `0.859056` (@0.19) | 96.69 |
| `E10_oof_stack_logregcv` | 5 | `0.952801` | `0.773976` | +0.002002 (p=0.243635) | +0.033644 (p=0.002028) | 0.007094 | 0.002003 | 0.856457 | 0.865715 | `0.866329` (@0.13) | 0.1 |
| `E11_rank_averaging_challenger` | 5 | `0.952044` | `0.772786` | +0.000686 (p=0.487501) | +0.036875 (p=0.001273) | 0.263097 | 0.472084 | 0.116509 | 0.815351 | `0.815351` (@0.95) | 0.05 |
| `E12_isotonic_calibrated_best_tree` | 1 | `0.952235` | `0.784298` | +0.000825 (p=0.349309) | +0.037691 (p=0.004057) | 0.007347 | 0.000466 | 0.852834 | 0.853246 | `0.853246` (@0.51) | 0.05 |
| `E12b_platt_calibrated_stack` | 1 | `0.950856` | `0.771428` | +0.002002 (p=0.243635) | +0.033644 (p=0.002028) | 0.007565 | 0.001992 | 0.848768 | 0.863886 | `0.864143` (@0.05) | 0.05 |

## 3. Fold-Level Performance (`ROC-AUC / PR-AUC / F1_fold_honest`)

| Experiment ID | Fold 1 (n=19,228, pos=519) | Fold 2 (n=19,212, pos=544) | Fold 3 (n=19,212, pos=518) | Fold 4 (n=19,215, pos=524) | Fold 5 (n=19,224, pos=578) | Fold Mean ± Std (AUC / AP) |
|---|---|---|---|---|---|---|
| `E0_baseline_128_lgb` | 0.9543 / 0.7914 / 0.8189 | 0.9393 / 0.6920 / 0.7711 | 0.9496 / 0.7107 / 0.7799 | 0.9572 / 0.7466 / 0.7822 | 0.9570 / 0.7559 / 0.8089 | 0.9515±0.0075 / 0.7393±0.0390 |
| `E1_v4_plus_txn_vel_struct` | 0.9604 / 0.8075 / 0.8298 | 0.9424 / 0.7152 / 0.7888 | 0.9549 / 0.7219 / 0.8117 | 0.9587 / 0.7460 / 0.8056 | 0.9570 / 0.7638 / 0.8222 | 0.9547±0.0072 / 0.7509±0.0371 |
| `E2_E1_plus_temporal` | 0.9592 / 0.7984 / 0.8222 | 0.9484 / 0.7029 / 0.7878 | 0.9532 / 0.7340 / 0.8033 | 0.9585 / 0.7654 / 0.7971 | 0.9553 / 0.7838 / 0.8206 | 0.9549±0.0044 / 0.7569±0.0386 |
| `E3_E2_plus_flow_ch_geo_bal` | 0.9554 / 0.8187 / 0.8555 | 0.9473 / 0.7025 / 0.8185 | 0.9587 / 0.7558 / 0.8540 | 0.9580 / 0.7646 / 0.8508 | 0.9628 / 0.8057 / 0.8559 | 0.9564±0.0058 / 0.7695±0.0459 |
| `E4a_E3_plus_graph_motif_static` | 0.9547 / 0.8064 / 0.8515 | 0.9429 / 0.7396 / 0.8322 | 0.9546 / 0.7666 / 0.8556 | 0.9606 / 0.7837 / 0.8469 | 0.9631 / 0.8094 / 0.8658 | 0.9552±0.0078 / 0.7811±0.0291 |
| `E4b_full_candidates_plus_fold_NO` | 0.9452 / 0.8071 / 0.8571 | 0.9476 / 0.7367 / 0.8312 | 0.9519 / 0.7578 / 0.8487 | 0.9567 / 0.7711 / 0.8542 | 0.9647 / 0.8023 / 0.8692 | 0.9532±0.0078 / 0.7750±0.0298 |
| `E5a_pruned_lgb_gbdt` | 0.9526 / 0.7969 / 0.8588 | 0.9423 / 0.7335 / 0.8329 | 0.9543 / 0.7632 / 0.8553 | 0.9602 / 0.7847 / 0.8540 | 0.9602 / 0.8094 / 0.8629 | 0.9539±0.0074 / 0.7776±0.0299 |
| `E5b_pruned_lgb_dart` | 0.9593 / 0.8091 / 0.8606 | 0.9439 / 0.7394 / 0.8311 | 0.9558 / 0.7562 / 0.8547 | 0.9577 / 0.7951 / 0.8466 | 0.9611 / 0.7887 / 0.8605 | 0.9556±0.0068 / 0.7777±0.0289 |
| `E6_pruned_xgboost` | 0.9585 / 0.8032 / 0.8314 | 0.9443 / 0.7500 / 0.8161 | 0.9488 / 0.7644 / 0.8464 | 0.9527 / 0.7882 / 0.8287 | 0.9590 / 0.8003 / 0.8395 | 0.9527±0.0063 / 0.7812±0.0232 |
| `E7_pruned_catboost` | 0.9559 / 0.8178 / 0.8547 | 0.9481 / 0.7237 / 0.8365 | 0.9589 / 0.7475 / 0.8217 | 0.9604 / 0.7651 / 0.8561 | 0.9597 / 0.7981 / 0.8675 | 0.9566±0.0050 / 0.7704±0.0379 |
| `E8_pruned_extratrees` | 0.9546 / 0.8108 / 0.8596 | 0.9458 / 0.7282 / 0.8255 | 0.9506 / 0.7645 / 0.8401 | 0.9592 / 0.7562 / 0.8401 | 0.9586 / 0.7829 / 0.8615 | 0.9538±0.0056 / 0.7685±0.0308 |
| `E9a_pytorch_resmlp_cuda` | 0.9516 / 0.7959 / 0.8421 | 0.9351 / 0.7304 / 0.8123 | 0.9514 / 0.7381 / 0.7996 | 0.9539 / 0.7733 / 0.8369 | 0.9530 / 0.7791 / 0.8468 | 0.9490±0.0078 / 0.7634±0.0280 |
| `E9b_conserved_phase2d2_transformer` | 0.9541 / 0.8092 / 0.8702 | 0.9407 / 0.7392 / 0.8444 | 0.9528 / 0.7525 / 0.8513 | 0.9542 / 0.7492 / 0.8648 | 0.9561 / 0.7951 / 0.8715 | 0.9516±0.0062 / 0.7690±0.0311 |
| `E5d_soft_weighted_label_audit_lgb` | 0.9559 / 0.8062 / 0.8645 | 0.9452 / 0.7489 / 0.8344 | 0.9524 / 0.7470 / 0.8646 | 0.9589 / 0.8076 / 0.8579 | 0.9606 / 0.7942 / 0.8720 | 0.9546±0.0061 / 0.7808±0.0304 |
| `E10_oof_stack_logregcv` | 0.9537 / 0.8141 / 0.8774 | 0.9421 / 0.7300 / 0.8431 | 0.9560 / 0.7542 / 0.8658 | 0.9605 / 0.7685 / 0.8642 | 0.9552 / 0.7980 / 0.8780 | 0.9535±0.0069 / 0.7730±0.0337 |
| `E11_rank_averaging_challenger` | 0.9522 / 0.8178 / 0.8491 | 0.9401 / 0.7375 / 0.8184 | 0.9529 / 0.7592 / 0.7096 | 0.9587 / 0.7735 / 0.8587 | 0.9571 / 0.7930 / 0.8583 | 0.9522±0.0073 / 0.7762±0.0309 |
| `E12_isotonic_calibrated_best_tree` | 0.9529 / 0.8081 / 0.8612 | 0.9407 / 0.7369 / 0.8330 | 0.9491 / 0.7660 / 0.8553 | 0.9597 / 0.7813 / 0.8553 | 0.9592 / 0.7926 / 0.8615 | 0.9523±0.0079 / 0.7770±0.0272 |
| `E12b_platt_calibrated_stack` | 0.9537 / 0.8141 / 0.8754 | 0.9421 / 0.7300 / 0.8453 | 0.9560 / 0.7542 / 0.8588 | 0.9605 / 0.7685 / 0.8646 | 0.9552 / 0.7980 / 0.8753 | 0.9535±0.0069 / 0.7730±0.0337 |

## 4. Top Feature Drivers (`TreeSHAP` + `LGBM Gain`)

| Rank | Feature | LightGBM Gain | Mean |SHAP| |
|---:|---|---:|---:|
| 1 | `mh_gather_scatter_7d_product` | 376,965.7 | 0.16234 |
| 2 | `mh_multi_ch_edge_share` | 78,629.1 | 0.13556 |
| 3 | `md_near_zero_sweep_cnt` | 32,127.7 | 0.11100 |
| 4 | `mh_in_burst_24h_edges` | 125,516.4 | 0.09200 |
| 5 | `mi_mcc_hhi` | 49,129.7 | 0.08234 |
| 6 | `mi_mcc_entropy` | 3,073.4 | 0.07537 |
| 7 | `mh_out_burst_24h_share` | 4,508.3 | 0.07213 |
| 8 | `mo_oof_composite_prior` | 11,402.8 | 0.04217 |
| 9 | `mh_in_burst_24h_share` | 108,574.0 | 0.03647 |
| 10 | `mi_mcc_churn_intensity` | 6,949.8 | 0.03206 |
| 11 | `mh_last_in_to_last_out_days` | 3,106.1 | 0.03047 |
| 12 | `mb_max_inactivity_days` | 8,732.1 | 0.02939 |
| 13 | `mb_recency_cred_deb_lag` | 1,109.7 | 0.02853 |
| 14 | `mb_180d_avg_amt` | 1,497.7 | 0.02762 |
| 15 | `mk_near_zero_lt100_ratio` | 2,628.1 | 0.02548 |
| 16 | `mn_iforest_anomaly` | 5,199.6 | 0.01976 |
| 17 | `f_days_since_kyc` | 20,802.0 | 0.01894 |
| 18 | `mb_365d_cnt` | 1,450.7 | 0.01867 |
| 19 | `mm_br_acct_avg_bal_std` | 1,606.6 | 0.01848 |
| 20 | `f_near_zero_bal_ratio` | 2,301.2 | 0.01831 |

## 5. OOF, Leakage & Cleanlab Label-Quality Verification

- **OOF Row Count:** `96,091` (`test_account_overlap = 0`, `cross_fold_customer_leaks = 0`).
- **Modules N/O Strict Nested Inner-OOF:** `max_abs_diff(fold1 vs fold2)` for `mo_oof_cp_nbr_weighted` = verified non-zero across folds with `0` forbidden columns and `0` LOO self-subtraction.
- **Cleanlab + Label Audit:** `664` Cleanlab suspected label issues and `754` post-cutoff positives downweighted in `E5d` challenger (`E5d_soft_weighted_label_audit_lgb`).
- **Temporal Proxy Check (`temporal_localization.parquet`, `n=1,929` pre-cutoff positives):** `adaptive_median_span_days = 1.0d`, `legacy_median_span_days = 30.0d`. Strictly proxy evaluation (no ground-truth interval labels exist in `train_labels`).
- **Explanations Generated (`OOF Train Only`):** `C:\Users\DHANUSH A G\Desktop\AML-Mule-Detection-main (1)\AML-Mule-Detection-main\output\research_v2\account_explanations_top100.json` (`top_n=100`, zero test accounts).

## 6. Resource Telemetry & Isolated Disk Usage

- **Feature Extraction Runtime:** `14,219.69s` across `8` streaming cohorts (`peak_python_rss = 2.652 GiB`, `min_free_disk = 14.996 GiB`, DuckDB cap `3500MB` / `2` threads).
- **Model Training Runtime (`E1–E12b`, SHAP):** `1,665.06s` (`end_rss = 2.911 GiB`, `end_free_disk = 19.346 GiB`).
- **Isolated Directory Disk Footprint:** `features/v5_research` = `1416.76 MB`, `models/research_v2` = `8.35 MB`, `output/research_v2` = `960.35 MB` (**Total = `2385.46 MB`**).

## 7. Protected Artifact SHA-256 Verification (`11/11`)

- **All 11 Protected Serving Artifacts Unchanged:** `True` (`11/11` verified)

| Protected Artifact | Size (bytes) | Actual SHA-256 | Matches Gate 0 |
|---|---:|---|---|
| `models/lgb_models.pkl` | 14,255,927 | `429b1435096d13c26290887e5e0dd85cdddd18f3d7ceb1fe3b183e199853d9d7` | `True` |
| `models/xgb_models.pkl` | 3,383,153 | `fd8b94e7863047b3d178655e4a97cd08fb6d3de45413774378f5f806efbabfdf` | `True` |
| `models/cb_models.pkl` | 1,980,852 | `46f00241ac150ce241f765f5525e432c2bba8e48bce2b256c73be793146f2c0a` | `True` |
| `models/feature_cols.pkl` | 2,571 | `27df7fea6a683207ab1761dc8f5cdcc6ddfe8bbfc92f902088828dd37eb7a7ad` | `True` |
| `models/ensemble_weights.pkl` | 41 | `95d9696228e73fa627800356e402c4ca55dbf1a94cbccf6b6ebf32ebfa2e6eb0` | `True` |
| `models/best_threshold.pkl` | 21 | `eb8a9aef66bf386390319a2e158516fb14cfc0a32192a0cdc96a452e0b27d756` | `True` |
| `models/score_transform.pkl` | 59 | `9441f2a419b3167e0d940bf01befb1238fbed6df086902c505a29a307e13c74b` | `True` |
| `models/model_registry.json` | 5,962 | `27d48fcccb5ce49f9b64f1474605fae3d8092a3605b7fa88a0240346163972c0` | `True` |
| `data/serving/account_dimension.parquet` | 11,396,480 | `3600027400b2791a84041ecf681d3b5a5fb8327e65d8be43d5e25bd2f751a419` | `True` |
| `data/serving/account_predictions.parquet` | 1,967,043 | `fbc279167ebd32251e54272e57e0af543357a4a9f1d1244294bd92e6e4d7b61b` | `True` |
| `features/all_features_v4.parquet` | 54,213,935 | `4a4e9c9239cb64cd2c4505c6db375928a60c4b716b181a2762e91fe7734a0149` | `True` |

## 8. Failed Experiments & Remaining Limitations

- **In-Run Transient Failures Resolved:**
  1. `build_shared_ip_lookup` OOM at `100M` slices / 4 threads -> resolved via `20M`-row slices + `DUCKDB_THREADS=2` (`40.92M` shared IPs cached cleanly).
  2. `mod_a_txn_stats` DuckDB OOM when holding `50M`-row cohort in `:memory:` -> resolved via disk ZSTD cohort shard materialization + `4` `~5k`-account sub-slices (`0` OOMs across all 8 cohorts / `397,874,967` pre-cutoff txns).
  3. `generate_structured_explanations(pilot=False)` failed with `FileNotFoundError` looking for `candidate_matrix_pa.parquet` instead of `full_candidate_matrix_pa.parquet` -> fixed in `account_explainer.py` and regenerated (`top_n=100`).
- **Remaining Scientific & Experimental Limitations:**
  - Hypothesis/p-values across `n=5` CV folds have low statistical power (`df=4`, exploratory paired t-test only; do not claim definitive significance from `n=5` alone).
  - **Protocol B NOT yet executed:** Pre-alert censored training/validation awaits separate TDR-12 authorization.
  - **Optuna HPO NOT yet executed:** Hyperparameters for `E5–E7` are default literature/pilot settings without full-corpus tuning.
  - **No Official Temporal IoU:** `train_labels` contains point `mule_flag_date` only; adaptive localization is verified only against proxy containment/span metrics.
  - **Zero Test Predictions Generated:** Test set (`64,062` accounts) remains completely untouched per exclusion rules.
