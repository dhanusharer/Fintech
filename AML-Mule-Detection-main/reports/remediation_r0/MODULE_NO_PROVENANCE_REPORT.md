# MULE-X — Remediation R0 Module N/O Provenance Report

## 1. Architectural Separation ([fold_ops.py](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/fold_ops.py#L89-L260))

Remediation R0 enforces strict dual-level provenance for Modules N (25 unsupervised features) and O (15 supervised features), persisting independent outer-fold tables in `output/research_v3_nested/fold_n_o/fold_1..5.parquet` plus provenance metadata in [no_provenance_manifest.json](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/manifests/no_provenance_manifest.json):

1. **Module N (`25` features: `mn_pca_*`, `mn_mahalanobis_pca`, `mn_iforest_anomaly`, `mn_km8_*`, `mn_km24_*`):**
   - `SimpleImputer(median)`, `RobustScaler(5,95)`, `PCA(16)`, covariance matrix for Mahalanobis distance, `IsolationForest(100, max_samples=512)`, and `MiniBatchKMeans(8/24)` are fitted **exclusively on `tr_mask` feature values** (`X_tr_raw`).
   - `va_mask` features (`X_va_raw`) are strictly transformed using fixed `tr_mask` parameters (`transform` / `predict` only).
2. **Module O (`15` features: 6 Laplace categorical encodings + 5 bipartite 1-hop counterparty risk stats + 4 composite/difference terms):**
   - Within `tr_mask`, categoricals (`branch_code`, `product_code`, `scheme_code`, `product_family`, `km8_cluster`, `km24_cluster`, `smoothing=20.0`) and 1-hop counterparty neighbour rates (`smoothing=50.0`) are computed strictly via **inner 4-fold `StratifiedGroupKFold(customer_id)` OOF (`itr -> iva`)**. Zero LOO self-subtraction is present.
   - For `va_mask`, full `tr_mask` statistics are mapped onto `va_mask` with **zero access to `y_va`**.
3. **Inner Cross-Fitting Purity (`E10` / `E5d`):**
   - Historical Protocol A passed one outer `fold_f.parquet` directly into inner splits inside `tr_m`. In R0, `nested_runner.py` invokes `build_fold_no_split` afresh inside **every inner split `(itr -> iva)`** (`20` inner fits + `5` outer fits), preventing any inner validation label leakage.

---

## 2. Outer-Fold Provenance Audit Summary ([no_provenance_manifest.json](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/manifests/no_provenance_manifest.json))

| Outer Fold | `tr_rows` | `va_rows` | `tr_positives` | Empirical Prior | Inner Splits | Customer Overlap (`tr ∩ va`) | `va_labels_accessed` |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 4,018 | 982 | 518 | `0.128920` | 4 | `0` | `False` |
| 2 | 3,933 | 1,067 | 511 | `0.129926` | 4 | `0` | `False` |
| 3 | 4,050 | 950 | 532 | `0.131358` | 4 | `0` | `False` |
| 4 | 4,020 | 980 | 526 | `0.130846` | 4 | `0` | `False` |
| 5 | 3,979 | 1,021 | 513 | `0.128927` | 4 | `0` | `False` |

---

## 3. Isolated `Module N` vs `Module N+O` Incremental Value (5k Nested Pilot)
- `E4a_nested_static_graph` (`781` feats): `ROC-AUC = 0.959103`, `PR-AUC = 0.904874`, `Fold-Honest F1 = 0.897106`
- `E4a_plus_modN_nested_lgb` (`806` feats, **Module N only**): `ROC-AUC = 0.958889`, `PR-AUC = 0.906972`, `Fold-Honest F1 = 0.901046` (`+0.0021 AP`, `+0.0039 F1_FH`)
- `E4b_nested_static_plus_NO` (`821` feats, **Module N + Module O**): **`ROC-AUC = 0.960775`** (`B=500` bootstrap `CI [+0.0025, +0.0146]` vs `E0`), `PR-AUC = 0.905624`, **`Fold-Honest F1 = 0.902341`** (`Brier = 0.021438`).

**Adversarial Test Proof:** `test_module_n_and_o_va_label_and_feature_invariance` verified `max_abs_diff == 0.0` across all `40` `N/O` columns when flipping `y_va -> 1 - y_va` and mutating `X_va` by `500x`.
