# MULE-X — Remediation R0 Label-Quality V2 Report (`E5d`)

## 1. Root Defect Fixed
In historical Protocol A, `E5d` ran Cleanlab (`find_label_issues`) across the concatenated 5-fold `oof_e5` vector, allowing outer validation fold `va` labels (via models trained on folds containing `va`) to indirectly influence sample weights assigned to `tr`, and asymmetrically downweighted `754` post-cutoff (`> 2025-06-30`) positives using future alert dates.

---

## 2. Corrected R0 Implementation ([nested_runner.py](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/nested_runner.py#L315-L337))
For each outer fold `f in 1..5`:
1. Compute `in_oof_lgb` strictly from inner 4-fold `StratifiedGroupKFold(customer_id)` splits **entirely inside `tr_m`**.
2. Execute `find_label_issues(labels=y_tr, pred_probs=[1 - in_oof_lgb, in_oof_lgb])` **solely on `(y_tr, in_oof_lgb)`**.
3. Set `sw_tr = np.where(cl_tr_flags, 0.35, 1.0)` **only for `tr_m`** training accounts (`va_m` labels/weights untouched).
4. **Zero post-cutoff predictive weighting:** `post_cutoff_weighting_applied = False`. Future alert dates never adjust model training weights.

---

## 3. Cleanlab Audit Counts & Experimental Impact ([cleanlab_manifest_v3.json](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/manifests/cleanlab_manifest_v3.json))

| Outer Fold | `tr_rows` | Inner Cleanlab Flagged | Pos Flagged | Neg Flagged | Post-Cutoff Weights | `va_labels_touched` |
|---:|---:|---:|---:|---:|---|---|
| 1 | 4,018 | 64 | 45 | 19 | `False` | `False` |
| 2 | 3,933 | 52 | 40 | 12 | `False` | `False` |
| 3 | 4,050 | 66 | 50 | 16 | `False` | `False` |
| 4 | 4,020 | 69 | 52 | 17 | `False` | `False` |
| 5 | 3,979 | 75 | 53 | 22 | `False` | `False` |

- **`E5a_nested_pruned_lgb` (Unweighted):** `ROC-AUC = 0.955775`, `PR-AUC = 0.904205`, `Fold-Honest F1 = 0.901771`, `Brier = 0.021677`
- **`E5d_nested_cleanlab_lgb` (Corrected Inner Cleanlab):** **`ROC-AUC = 0.960283`** (`B=500` `dAUC = +0.007980, CI [+0.00086, +0.01490]` vs E0), **`PR-AUC = 0.909642`** (`dAP = +0.023641, CI [+0.01046, +0.03737]`), **`Fold-Honest F1 = 0.904724`**, `Brier = 0.020956`.
- **Governance Rule:** Flagged Cleanlab accounts (`664` on full Protocol A; `52–75` per pilot training fold) and `754` post-cutoff cases remain **un-relabeled investigation candidates only**.
- **Test Proof:** `test_cleanlab_and_nested_stack_calibration_threshold_isolation` passed (`np.array_equal(sw1, sw2)` and `max_abs_diff < 1e-12` under `y_va` inversion).
