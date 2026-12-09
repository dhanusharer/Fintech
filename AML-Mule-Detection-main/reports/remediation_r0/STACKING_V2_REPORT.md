# MULE-X — Remediation R0 Stacking V2 Report (`E10` Nested Cross-Fitting & `E11` Disposition)

## 1. Exact 2-Level Nested Cross-Fitting Architecture ([nested_runner.py](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/nested_runner.py#L280-L355))

For each canonical outer fold `f in 1..5` (`tr_m` vs `va_m`):
1. **Strict Outer Isolation:** `va_m` is withheld completely until Step 5.
2. **Inner 4-Fold Customer-Grouped Cross-Fitting inside `tr_m` (`_safe_inner_group_splits`, `StratifiedGroupKFold(4)`):**
   - On every inner split `(itr, iva)`:
     - Recompute `Module N/O` (`build_fold_no_split`) strictly on `itr -> iva`.
     - Recompute feature pruning (`fold_strict_prune`) strictly on `itr`.
     - Train all 5 diverse base learners (`LGB`, `XGB`, `CB`, `ET`, `MLP`) strictly on `itr` (selecting GBDT iteration counts from customer-grouped inner early-stopping splits inside `itr` and refitting `itr`).
     - Predict held-out inner fold `iva` (`in_oof_lgb`, `in_oof_xgb`, `in_oof_cb`, `in_oof_et`, `in_oof_mlp`).
3. **Logit Transformation & `GroupKFold(3)` Meta-Fit:**
   - Transform probabilities into `Z_tr = logit(clip(p, 1e-5, 1-1e-5))` (`len(tr_m) × 5`).
   - Fit `LogisticRegressionCV(Cs=10, cv=GroupKFold(3).split(Z_tr, y_tr, groups=g_tr))` strictly on `tr_m`.
4. **Honest Inner Meta-OOF Calibration/Thresholding:**
   - Generate `in_meta_oof` across `GroupKFold(3)` inside `Z_tr` so downstream Platt scaling (`E12b`) and fold-honest thresholding never overfit `Z_tr`.
5. **Outer `va_m` Evaluation:**
   - Form `Z_va` from the 5 base models refitted on full `tr_m` (with `tr_m` inner-ES iteration counts) and score `meta.predict_proba(Z_va)[:, 1]`.

---

## 2. Learned Meta-Coefficients & Stability (`metrics_v3_pilot.json`)

| Outer Fold | Chosen `C` | Intercept | `coef_LGB` | `coef_XGB` | `coef_CB` | `coef_ET` | `coef_MLP` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `0.000774` | `-0.39468` | `+0.17953` | `+0.09837` | `+0.11161` | `+0.08141` | `+0.21102` |
| 2 | `0.005995` | `-0.13822` | `+0.31244` | `+0.24326` | `+0.09018` | `-0.00048` | `+0.17270` |
| 3 | `0.046416` | `-0.10671` | `+0.55548` | `+0.07001` | `+0.19990` | `-0.03706` | `+0.11312` |
| 4 | `0.046416` | `-0.00871` | `+0.46094` | `+0.05244` | `+0.09192` | `-0.10041` | `+0.20587` |
| 5 | `0.005995` | `-0.29692` | `+0.27561` | `+0.14195` | `+0.19468` | `+0.08236` | `+0.16541` |

- **Observation:** Logit-space regularization prevented any single `scale_pos_weight=10` base learner from distorting calibration (`E10_nested_tabular_stack` achieved **`ECE = 0.006882`**, **`Brier = 0.021462`**, **`Fold-Honest F1 = 0.908360`** vs `E5a`'s `0.901771`).
- **`E10b_nested_plus_conserved_tx` Distinction:** Reported separately (`F1_FH = 0.922338`, `Brier = 0.018435`) because `E9b_TX` (`temporal_transformer_score`) uses conserved outer-level OOF without inner 4-fold Transformer retraining (prohibited by R0 scope).

---

## 3. Formal Disposition of `E11` Rank Averaging
- **`E11` Status:** **`EXCLUDED_FROM_STANDARD_DEPLOYMENT_COMPARISON_DUE_TO_TRANSDUCTIVE_COHORT_DEPENDENCE`**.
- **Rationale:** Computing `.rank(pct=True)` across the full evaluation matrix creates batch-dependent scores (`mean ≈ 0.50`, uncalibrated `Brier > 0.19`) that violate independent single-account deployment semantics.

---

## 4. Adversarial Invariance Verification
`test_cleanlab_and_nested_stack_calibration_threshold_isolation` in [test_r0_nested_leakage.py](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/tests/research_engine/test_r0_nested_leakage.py) deliberately inverted all outer validation labels `y_va -> 1 - y_va` and confirmed meta-learner weights (`max_abs_diff < 1e-12`) and outer validation predictions (`max_abs_diff < 1e-12`) remained invariant.
