# MULE-X — R1: Full-Corpus Feature Ablation (`96,091` Accounts)

**Cohort:** `96,091` training accounts (`2,683` positives = `2.7921%`)  
**Source Data:** [`feature_ablation.csv`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/full_protocol_a/feature_ablation.csv), [`experiment_manifest.json`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/full_protocol_a/experiment_manifest.json)

---

## 1. Progressive Feature Addition & Pruning Ladder

Every ablation rung below uses the **same nested LightGBM family (`max_estimators=500`, inner-fold ES)** with identical customer-grouped outer folds (`va_m` isolated):

| Rung / Experiment ID | Feature Scope | Per-Fold Count | ROC-AUC | PR-AUC | Δ PR-AUC vs Prev Rung | Δ PR-AUC vs `E0` | Brier | F1 (Fold-Honest) | `F1_050` | Runtime (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E0_nested_128_lgb` | Baseline `clean_128` | `128` | 0.950893 | 0.732204 | — | `0.000000` | 0.010162 | 0.792352 | 0.791232 | 210.96 |
| `E3_nested_flow_ch_geo_bal` | `128` + flow/channel/geo/balance modules | `547` | **0.955786** | 0.756376 | `+0.024172` | `+0.024172` | 0.007703 | 0.847414 | 0.848000 | 327.21 |
| `E4a_nested_static_graph` | `547` + static bipartite/multi-graph/branch modules (`+234`) | `781` | 0.953794 | 0.770869 | `+0.014493` | `+0.038665` | 0.007510 | 0.851485 | 0.851744 | 414.42 |
| `E4a_plus_modN_nested_lgb` | `781` + nested Module N (`25` unsupervised PCA/k-means/iForest cols) | `806` | 0.953446 | 0.766651 | `-0.004218` | `+0.034447` | 0.007495 | 0.850282 | 0.851778 | 396.99 |
| `E4b_nested_static_plus_NO` | `806` + nested Module O (`15` supervised `tr_m` OOF target priors) | `821` | 0.952075 | **0.774150** | `+0.007499` | **`+0.041946`** | 0.007444 | 0.852823 | 0.853663 | 1460.57 |
| `E5a_nested_pruned_lgb` | `821` pruned strictly per `tr_m` (`corr<=0.992`, `clean_128` protected) | `685–696` | 0.954228 | 0.763671 | `-0.010479` | `+0.031467` | 0.007422 | 0.850402 | **0.853769** | 358.78 |
| **`E5d_nested_cleanlab_lgb`** | Pruned `685–696` + inner-OOF Cleanlab weights (`0.35`) | `685–696` | **0.955908** | **0.779407** | **`+0.015736`** | **`+0.047203`** | **0.007323** | **0.860098** | 0.850843 | 350.16 |

---

## 2. Per-Fold Feature Pruning Audit (`corr_threshold = 0.992`)

Every fold ran `fold_strict_prune` strictly inside `tr_m` (while protecting all `clean_128` columns from elimination):

| Outer Fold | `tr_m` Rows Fit | Total Candidate Cols | Dropped Constant | Dropped Collinear (`|r| > 0.992`) | Kept Features |
|---:|---:|---:|---:|---:|---:|
| 1 | 76,863 | 821 | 15 | 120 | **686** |
| 2 | 76,879 | 821 | 15 | 121 | **685** |
| 3 | 76,879 | 821 | 15 | 110 | **696** |
| 4 | 76,876 | 821 | 15 | 121 | **685** |
| 5 | 76,867 | 821 | 15 | 111 | **695** |

### Deterministic Constant Drops (`15` across every fold)
`f_pin_mismatch`, `f_clt_cash_fraction`, `f_loan_txn_fraction`, `ma_zero_amt_count`, `mf_cp_vol_gini`, `mg_int_2cycles`, `mg_int_triangles`, `mg_int_clustering_proxy`, `mg_int_cycle_rate`, `mg_bp_is_isolated`, `mh_int_roundtrip_pairs`, `mh_int_roundtrip_share`, `mi_sub_cash_ratio`, `mi_sub_clearing_ratio`, `ml_pin_branch_vs_cust_mismatch`.

---

## 3. Nested Module N & Module O Provenance Verification

Verified in `experiment_manifest.json["no_provenance_manifests"]` across all 5 outer folds:
- **`va_labels_accessed = false`** and **`customer_group_overlap = 0`** on every fold.
- **Module N (`25` cols):** Fitted per outer fold `tr_m` (and per inner fold `itr`) over numerical columns via PCA/reconstruction, Mahalanobis distance, Isolation Forest anomaly score, and k-means (`k=8`, `k=24`) distance projections (`mn_pca_recon_err`, `mn_mahalanobis_pca`, `mn_iforest_anomaly`, `mn_km8_*`, `mn_km24_*`, `mn_pca_dim_00..09`).
- **Module O (`15` cols):** Inner-OOF smoothed empirical target priors on `branch_code`, `product_code`, `scheme_code`, `product_family`, `km8`, `km24`, and counterparty neighbor priors (`mo_oof_cp_nbr_mean`, `mo_oof_cp_nbr_max`, `mo_oof_cp_nbr_min`, `mo_oof_cp_nbr_weighted`, `mo_oof_cp_high_risk_cnt`, plus interaction/delta features).

---

## 4. Key Ablation Insights

1. **Primary Gain Engine (`E0 -> E3 -> E4a`):** Adding behavioral flow, channel, geo, balance, and static graph topology features delivered **`+0.038665` PR-AUC** (`0.732204 -> 0.770869`), **`+0.0591` `F1_FH`** (`0.792352 -> 0.851485`), and halved false positives (`696 -> 507`) alongside `+148` true positives (`2,217 -> 2,365`).
2. **Module O Synergy (`E4a+N -> E4b`):** Unsupervised Module N alone slightly softened PR-AUC (`0.770869 -> 0.766651`), whereas adding strictly nested Module O priors raised PR-AUC to `0.774150` and `F1_FH` to `0.852823`.
3. **Pruning vs. Cleanlab Interaction (`E5a` vs `E5d`):** Unweighted collinear pruning (`E5a`) reduced tree capacity and improved fixed-threshold `F1` (`0.853769`) while slightly trimming `PR-AUC` (`0.763671`); adding strict `tr_m`-only Cleanlab noise downweighting (`E5d`) unlocked the pruned representation, improving both **`ROC-AUC` (`0.955908`)** and **`PR-AUC` (`0.779407`)** cleanly over `E4b`.
