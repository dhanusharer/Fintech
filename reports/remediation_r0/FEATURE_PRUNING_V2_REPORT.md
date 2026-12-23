# MULE-X — Remediation R0 Feature Pruning V2 Report

## 1. Per-Fold Pruning Design ([fold_ops.py](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/fold_ops.py#L27-L53))
Historical Protocol A fitted variance (`std <= 1e-8`) and pairwise correlation (`|r| > 0.992`) once across a `25,000`-row sample of the 5 training folds combined. Remediation R0 eliminates this cross-fold dependence by running `fold_strict_prune` **independently inside each outer fold `f in 1..5`** (`tr_m` rows only), as well as inside every inner stack split `(itr)` (`20` inner fits), while protecting `clean_128` baseline columns from collinear removal (`protected_cols=clean_128`).

---

## 2. Outer-Fold Retained Feature Manifest Summary ([pruning_manifest_v3.json](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/manifests/pruning_manifest_v3.json))

Out of `821` combined candidate features per outer fold (`128` `clean_128` + `653` static/txn + `40` fold-specific `N/O`):

| Outer Fold | `tr_rows` Fit | Dropped Constant (`std <= 1e-8`) | Dropped Collinear (`|r| > 0.992`) | Retained Features (`E5a..E9a`) |
|---:|---:|---:|---:|---:|
| 1 | 4,018 | 17 | 123 | **`681`** |
| 2 | 3,933 | 16 | 122 | **`683`** |
| 3 | 4,050 | 16 | 124 | **`681`** |
| 4 | 4,020 | 17 | 120 | **`684`** |
| 5 | 3,979 | 22 | 120 | **`679`** |

- **Fold 1 Dropped Constant (`17`):** `f_pin_mismatch`, `f_clt_cash_fraction`, `f_loan_txn_fraction`, `ma_zero_amt_count`, `mb_1d_deb_sum`, `mb_1d_std_amt`, `mf_cp_vol_gini`, `mg_int_2cycles`, `mg_int_triangles`, `mg_int_clustering_proxy`, `mg_int_cycle_rate`, `mg_bp_is_isolated`, `mh_int_roundtrip_pairs`, `mh_int_roundtrip_share`, `mi_sub_cash_ratio`, `mi_sub_clearing_ratio`, `ml_pin_branch_vs_cust_mismatch`.
- **Adversarial Verification:** `test_fold_specific_pruning_va_isolation` and `test_forbidden_columns_blocked_by_nested_pruner` in [test_r0_nested_leakage.py](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/tests/research_engine/test_r0_nested_leakage.py) confirm zero `va` influence and zero leakage/demographic column inclusion.
- **Preservation Guarantee:** Original `features/all_features_v4.parquet`, `features/v5_research/`, and `output/research_v2/feature_manifest_pa.csv` remain completely untouched.
