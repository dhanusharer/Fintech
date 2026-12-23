# MULE-X — R3 Full-Corpus Protocol B (Pre-Alert Detection) Report

> [!NOTE]
> **Research Checkpoint Status:** Isolated R3 Full-Corpus Protocol B evaluation complete across **95,876 eligible pre-alert accounts** (`2,484` positives, `93,392` negative controls; `95,607` distinct customers). Zero modifications were made to R1 Protocol A (`output/research_v3_nested/full_protocol_a/`), R2 Threshold Remediation (`output/research_v3_nested/threshold_remediation_v1/`), the frozen Phase 2D2 Transformer, FastAPI/React production files, or any of the **11 protected serving artifacts**. Optuna tuning (`optuna_enabled: false`) and final test-account scoring (`test_predictions_generated: false`) remain disabled pending user review.

---

## 1. Executive Summary

Protocol B establishes a realistic **pre-alert detection benchmark** for MULE-X by censoring every account's observable history strictly before its alert cutoff (`transaction_timestamp < mule_flag_date` for positive accounts; vintage-stratified, customer-grouped, horizon-matched pseudo-index cutoffs for negative controls) and removing all post-outcome/end-of-extract snapshot fields.

Across **13 strictly 2-level nested models** evaluated under 5-fold outer x 4-fold inner `StratifiedGroupKFold(customer_id)` with R2 strictly inner-OOF `F1_FH` thresholds:

| Rank Metric | Best Protocol B Model | Score (95,876 Eligible) | Gain over `E0_pb_baseline` (95% Cluster Bootstrap CI) |
| :--- | :--- | :---: | :--- |
| **F1 (Fold-Honest `F1_FH`)** | **`E10_pb_nested_tabular_stack`** | **`0.792344`** (P `0.810526` / R `0.774960`) | **`+0.033158`** [`+0.025093`, `+0.041312`] (`1000/1000` boots) |
| **ROC-AUC** | **`E7_pb_pruned_cb`** | **`0.946255`** | **`+0.010017`** (CatBoost leads single learners; `E10` achieves `0.945242`, CI `[+0.004964, +0.013177]`) |
| **PR-AUC (Average Precision)** | **`E4a_pb_static_graph`** / **`E10_pb_nested_tabular_stack`** | **`0.708580`** / **`0.707974`** | **`+0.025010`** [`+0.011381`, `+0.039516`] for `E10` (`1000/1000` boots) |
| **Brier Score** | **`E12b_pb_platt_stack`** | **`0.009308`** | Improves calibration over raw uncalibrated GBDTs (`E6` `0.018057`, `E7` `0.013974`) |
| **ECE (10-bin)** | **`E12_pb_isotonic_lgb`** | **`0.002111`** | Reduces `E5a_pb_pruned_lgb` ECE (`0.004273`) by `50.6%` (`E12b` achieves `0.002335`) |

---

## 2. Temporal Cutoff Construction & Eligible Cohort Accounting

All labelled accounts (`96,091` across canonical 5-fold customer-grouped splits) were audited using `src/research_engine/protocol_b/cutoff_and_audit.py` with zero test-account access (`0` overlap with `data/test_accounts.parquet`):

- **Positive cutoff (`is_mule == 1`):** `eff_txn_cutoff = mule_flag_date` (strict `<` inequality enforced on `transaction_timestamp`) and `obs_ref_cutoff = min(mule_flag_date, 2025-06-30 23:59:59)` so positives flagged after transaction extract end (`2025-06-30 23:59:59`) do not acquire artificial dormancy tail gaps.
- **Negative pseudo-index cutoff (`is_mule == 0`):** Empirical `(obs_ref_cutoff, horizon_days)` pools stratified across **10 opening-date deciles** of eligible positives, assigned **per `customer_id`** (`RANDOM_SEED = 42`) to prevent same-customer horizon divergence.

### Cohort Eligibility & Symmetrical Exclusions

| Cohort Subset | Accounts | Positives | Negatives | Share of 96,091 | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Canonical Labelled Corpus** | `96,091` | `2,683` | `93,408` | `100.00%` | Canonical 5-fold customer-grouped corpus |
| **Protocol B Eligible Cohort** | **`95,876`** | **`2,484`** (`2.5908%`) | **`93,392`** | **`99.78%`** | `open_dt <= obs_ref_cutoff` & `pre_cutoff_txn_count >= 1` (`95,607` customers) |
| Excluded: `POS_OPEN_AFTER_FLAG_DATE` | `154` | `154` | `0` | `0.16%` | Account opening recorded after `mule_flag_date` (no pre-alert existence) |
| Excluded: `POS_ZERO_PRE_FLAG_TXNS` | `45` | `45` | `0` | `0.05%` | Zero transactions strictly before `mule_flag_date` |
| Excluded: `NEG_ZERO_PRE_CUTOFF_TXNS` | `16` | `0` | `16` | `0.02%` | Zero transactions strictly before matched `eff_txn_cutoff` |

### Horizon & Calendar Alignment (`pb_preflight.json`)

| Distribution Metric | Positives (`n = 2,484`) | Negative Controls (`n = 93,392`) |
| :--- | :--- | :--- |
| **Account Horizon Days `[p05, p25, p50, p75, p95]`** | `[33.0, 283.0, 657.5, 930.2, 2836.7]` | `[48.0, 478.0, 708.0, 1102.0, 2929.0]` |
| **Calendar Cutoff UTC `[p05, p25, p50, p75, p95]`** | `['2023-03-17 10:48:00', '2025-04-12 00:00:00', '2025-06-11 00:00:00', '2025-06-30 23:59:59', '2025-06-30 23:59:59']` | `['2023-03-12 00:00:00', '2025-03-23 00:00:00', '2025-06-07 00:00:00', '2025-06-30 23:59:59', '2025-06-30 23:59:59']` |

### Per-Fold Class Balance (`pb_fold_metrics.csv`)

| Outer Fold | `va_n` | `va_pos` | Prevalence | Customer Overlap with Other Folds |
| :---: | :---: | :---: | :---: | :---: |
| Fold 1 | `19,185` | `481` | `2.5072%` | `0` |
| Fold 2 | `19,170` | `507` | `2.6448%` | `0` |
| Fold 3 | `19,169` | `477` | `2.4884%` | `0` |
| Fold 4 | `19,170` | `482` | `2.5143%` | `0` |
| Fold 5 | `19,182` | `537` | `2.7995%` | `0` |

---

## 3. Pre-Alert Feature Matrix & Bipartite Graph Construction

All features were recomputed from scratch via DuckDB streaming (`src/research_engine/protocol_b/pb_features.py`) using ONLY `CAST(transaction_timestamp AS TIMESTAMP) < eff_txn_cutoff` and excluding every post-cutoff/snapshot/PII column:

- **Feature matrix (`features/v5_research/protocol_b/full_candidate_matrix_pb.parquet`):** `95,876` rows x `636` static/pre-cutoff candidate columns (`0` forbidden columns; `84` pure txn+age `E0_pb_baseline` columns; `447` columns in `E3`; `636` in `E4a`; `676` after adding fold-nested `Module N` (`25` unsupervised anomaly/PCA/k-means cols) + `Module O` (`15` nested OOF target/neighbor priors) inside `E4b`).
- **Pre-cutoff Bipartite Graph (`features/v5_research/protocol_b/graph/edges_pb.parquet`):** `3,245,437` directed edges across `95,876` accounts and `125,116` counterparties (`92.31 MB`; strict temporal check `max(txn_timestamp - eff_txn_cutoff) = -1.0` seconds, `strict_lt_enforced = true`).
- **Entity Resolution Taxonomy (zero fabricated merges):** `DOMESTIC_EXTERNAL_COUNTERPARTY = 3,219,270`, `VERIFIED_INTERNAL_ACCOUNT = 10,607`, `UNRESOLVED_INTERNAL_LOOKING = 11,387`, `FOREIGN_COUNTERPARTY = 4,173`.
- **Shared IP Graph (`shared_ip_pb.parquet`):** `96.03 MB`, computed strictly on `ts < eff_txn_cutoff` pings (`Module J`).

---

## 4. Full 13-Model Nested Protocol B Results

All 13 experiments used **strict R2 inner-OOF threshold optimization** inside outer `tr_m` (`p[tr_m]` never used; `E10` meta-CV used `StratifiedGroupKFold(3)` inside `tr_m`).

| Model ID | Features (`p`) | ROC-AUC | PR-AUC (AP) | `F1_FH` (P / R) | Fold Thresholds (`1..5`) | `F1_050` | Brier | ECE (10-bin) | Confusion Matrix (`tn / fp / fn / tp`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `E0_pb_baseline` | `84` | `0.936238` | `0.683328` | `0.759248` (`0.780042` / `0.739533`) | `[0.52, 0.48, 0.52, 0.48, 0.39]` | `0.760100` | `0.010779` | `0.004529` | `92874 / 518 / 647 / 1837` |
| `E3_pb_flow_ch_geo_bal` | `447` | `0.944850` | `0.707059` | `0.777936` (`0.783817` / `0.772142`) | `[0.48, 0.47, 0.43, 0.46, 0.48]` | `0.778844` | `0.009898` | `0.004875` | `92863 / 529 / 566 / 1918` |
| `E4a_pb_static_graph` | `636` | `0.944725` | **`0.708580`** | `0.785323` (`0.790935` / `0.779791`) | `[0.45, 0.40, 0.41, 0.44, 0.40]` | `0.782412` | `0.009659` | `0.004487` | `92880 / 512 / 547 / 1937` |
| `E4b_pb_full_plus_NO` | `676` | `0.943177` | `0.701751` | `0.779421` (`0.784346` / `0.774557`) | `[0.38, 0.40, 0.44, 0.40, 0.45]` | `0.783934` | `0.009711` | `0.004291` | `92863 / 529 / 560 / 1924` |
| `E5a_pb_pruned_lgb` | `595..600` | `0.942348` | `0.704704` | `0.783800` (`0.796674` / `0.771337`) | `[0.54, 0.55, 0.43, 0.40, 0.39]` | `0.785523` | `0.009686` | `0.004273` | `92903 / 489 / 568 / 1916` |
| `E5d_pb_cleanlab_lgb` | `595..600` | `0.935985` | `0.707873` | `0.790679` (`0.803156` / `0.778583`) | `[0.19, 0.19, 0.21, 0.27, 0.23]` | `0.777158` | `0.009498` | `0.003682` | `92918 / 474 / 550 / 1934` |
| `E6_pb_pruned_xgb` | `595..600` | `0.936493` | `0.701007` | `0.773274` (`0.782680` / `0.764090`) | `[0.69, 0.60, 0.65, 0.64, 0.57]` | `0.770437` | `0.018057` | `0.076272` | `92865 / 527 / 586 / 1898` |
| `E7_pb_pruned_cb` | `595..600` | **`0.946255`** | `0.701596` | `0.773546` (`0.787083` / `0.760467`) | `[0.68, 0.71, 0.69, 0.74, 0.69]` | `0.753409` | `0.013974` | `0.044568` | `92881 / 511 / 595 / 1889` |
| `E8_pb_pruned_et` | `595..600` | `0.942091` | `0.686117` | `0.760874` (`0.787592` / `0.735910`) | `[0.66, 0.66, 0.68, 0.68, 0.66]` | `0.664159` | `0.025675` | `0.103631` | `92899 / 493 / 656 / 1828` |
| `E9a_pb_pruned_mlp` | `595..600` | `0.934615` | `0.696727` | `0.766694` (`0.775535` / `0.758052`) | `[0.91, 0.86, 0.82, 0.87, 0.85]` | `0.635938` | `0.021046` | `0.041530` | `92847 / 545 / 601 / 1883` |
| **`E10_pb_nested_tabular_stack`** | `5` logits | `0.945242` | `0.707974` | **`0.792344`** (`0.810526` / `0.774960`) | `[0.34, 0.35, 0.25, 0.28, 0.36]` | `0.784472` | `0.009312` | `0.002456` | `92942 / 450 / 559 / 1925` |
| `E12_pb_isotonic_lgb` | `1` prob | `0.942022` | `0.703494` | `0.783872` (`0.797252` / `0.770934`) | `[0.40, 0.44, 0.44, 0.43, 0.33]` | `0.782663` | `0.009607` | **`0.002111`** | `92905 / 487 / 569 / 1915` |
| `E12b_pb_platt_stack` | `1` logit | `0.945257` | `0.707920` | `0.792173` (`0.811050` / `0.774155`) | `[0.34, 0.36, 0.26, 0.28, 0.35]` | **`0.785502`** | **`0.009308`** | `0.002335` | `92944 / 448 / 561 / 1923` |

### Key Analytical Takeaways
1. **Engineered Pre-Alert Features Provide Unambiguous Lift over `E0_pb_baseline`:** Adding pre-cutoff flow, channel, geo/IP, dynamic `Module K` balance trajectories, and strict pre-alert graph topology lifts `F1_FH` from `0.759248` (`E0`) to `0.785323` (`E4a`, `+0.026075`) and `0.792344` (`E10`, `+0.033096`), while reducing false positives by `68` (`518 -> 450`) and recovering `+88` true positives (`1,837 -> 1,925`).
2. **Cleanlab Weighting (`E5d_pb_cleanlab_lgb`):** Downweighting suspected noisy training rows (`588..637` flagged per outer fold strictly within `tr_m`, `weight=0.35`) lifts LightGBM `F1_FH` from `0.783800` (`E5a`) to `0.790679` (`+0.006879`) and PR-AUC to `0.707873`, even though global ROC-AUC shifts slightly downward (`0.935985`) due to sharper probability separation near the decision boundary.
3. **5-Family Diversity Stack (`E10_pb_nested_tabular_stack` & `E12b_pb_platt_stack`):** Meta-coefficients across folds show balanced reliance on all five learners (`LGBM 0.346..0.420`, `XGBoost 0.171..0.273`, `CatBoost 0.180..0.241`, `MLP 0.138..0.184`, `ExtraTrees 0.088..0.142`). `E10` achieves both the highest `F1_FH` (`0.792344`) and highest Fold-Mean F1 consistency while maintaining near-ideal reliability (`ECE = 0.002456`; mean predicted probability `0.026791` vs. empirical prevalence `0.025908`). `E12b` lowers Brier to `0.009308` and ECE to `0.002335`.

---

## 5. Within-Protocol B Customer-Cluster Bootstrap Confidence Intervals (`B = 1,000`)

All bootstrap resamples drew `95,607` customer clusters with replacement (`pb_bootstrap_results.json`):

| Comparison vs. `E0_pb_baseline` | `ΔROC-AUC` Mean [95% CI] | `ΔPR-AUC` Mean [95% CI] | `ΔF1_FH` Mean [95% CI] | `P(ΔF1_FH > 0)` |
| :--- | :--- | :--- | :--- | :---: |
| `E3_pb_flow_ch_geo_bal` | `+0.008568` [`+0.004413`, `+0.012649`] | `+0.023997` [`+0.011056`, `+0.037282`] | `+0.018723` [`+0.011131`, `+0.026587`] | `100.0%` |
| `E4a_pb_static_graph` | `+0.008456` [`+0.004191`, `+0.012872`] | `+0.025560` [`+0.012474`, `+0.039784`] | `+0.026128` [`+0.018090`, `+0.034181`] | `100.0%` |
| `E4b_pb_full_plus_NO` | `+0.006891` [`+0.002654`, `+0.011430`] | `+0.018721` [`+0.004569`, `+0.033262`] | `+0.020160` [`+0.011898`, `+0.028547`] | `100.0%` |
| `E5a_pb_pruned_lgb` | `+0.006072` [`+0.001744`, `+0.010256`] | `+0.021658` [`+0.007339`, `+0.036301`] | `+0.024584` [`+0.016552`, `+0.032993`] | `100.0%` |
| `E5d_pb_cleanlab_lgb` | `-0.000275` [`-0.005804`, `+0.004968`] | `+0.024874` [`+0.009127`, `+0.040262`] | `+0.031490` [`+0.022949`, `+0.039813`] | `100.0%` |
| `E7_pb_pruned_cb` | **`+0.009996`** [`+0.005926`, `+0.014084`] | `+0.018432` [`+0.005606`, `+0.031257`] | `+0.014275` [`+0.005471`, `+0.023072`] | `99.9%` |
| **`E10_pb_nested_tabular_stack`** | `+0.008995` [`+0.004964`, `+0.013177`] | `+0.025010` [`+0.011381`, `+0.039516`] | **`+0.033158`** [`+0.025093`, `+0.041312`] | **`100.0%`** |
| `E12b_pb_platt_stack` | `+0.009009` [`+0.004970`, `+0.013222`] | `+0.024956` [`+0.011297`, `+0.039513`] | `+0.032989` [`+0.024926`, `+0.041145`] | `100.0%` |

---

## 6. Resource & Execution Telemetry (`pb_resource_telemetry.json`)

- **Total nested Stage 4 runtime:** `13,481.83 s` (~`3.745 h`; fold durations: `[2429.93, 2486.74, 2507.05, 2505.05, 2448.74]` s).
- **Peak Python RSS:** `2.237 GiB` (well within RAM ceilings).
- **Minimum Free Disk Observed:** `54.070 GiB`.
- **Checkpoints & Bundle Size:** `5` outer-fold `.npz` + `_meta.json` checkpoints totaling `47.61 MB`; `models/research_v3_nested/full_protocol_b/pb_nested_bundle.joblib` saved separately.

---

## 7. Honest Methodological Limitations

1. **No Genuine Temporal-Window IoU:** Raw labels contain account-level `is_mule` and `mule_flag_date` without verified suspicious-window start/end intervals (`suspicious_start_ts`, `suspicious_end_ts`); therefore no synthetic Temporal IoU metric is claimed.
2. **Quasi-Static Master Fields Without Change Logs:** Schema tables (`customers`, `accounts`, `product_details`, `demographics`) omit historical modification timestamps for static attributes (`mobile_banking_flag`, `internet_banking_flag`, `product_code`, `scheme_code`, `branch_pin`). Only explicitly time-stamped mutable fields (`last_kyc_date`, `last_mobile_update_date`, `freeze_date`, `unfreeze_date`, `address_last_update_date`, `passbook_last_update_date`), snapshot states (`account_status`, `kyc_compliant`), and snapshot average balances were excluded, while quasi-static flags are documented as a schema-level assumption.
3. **Excluded Models:** `E10b` remains excluded (`EXCLUDED_NON_NESTED_TRANSFORMER_META`) and frozen `E9b` Phase 2D2 Transformer predictions were not retrained under Protocol B cutoffs.
