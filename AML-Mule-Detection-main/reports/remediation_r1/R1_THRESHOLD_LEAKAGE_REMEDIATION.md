# MULE-X — R1 Threshold Leakage Remediation Report (R2)

**Remediation Stage:** R2 — Strictly Nested Inner-OOF Threshold Remediation  
**Execution Timestamp (UTC):** `2026-12-03T13:19:32.179433+00:00`  
**Total Wall-Clock Runtime:** `11,181.34 s` (~`3 h 06 m 21 s`; fold durations `[2164.76, 2105.76, 2158.62, 2061.28, 2481.84]` s) | **Peak RSS:** `2.788 GiB` | **Min Free Disk:** `16.707 GiB`  
**Implementation:** [`threshold_remediation_r2.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/threshold_remediation_r2.py)  
**Adversarial Tests:** [`test_r2_threshold_remediation.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/tests/research_engine/test_r2_threshold_remediation.py)  
**Isolated Outputs (`R1` untouched):** `output/research_v3_nested/threshold_remediation_v1/`

---

## 1. Root Cause

As documented in [`R1_FINAL_METHODOLOGY_AUDIT.md`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/reports/remediation_r1/R1_FINAL_METHODOLOGY_AUDIT.md), [`full_r1_runner.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/full_r1_runner.py#L643-L648) selected per-fold thresholds `th_tr` via:
```python
if k in tr_inner_oofs and f_id in tr_inner_oofs[k]:
    y_src, p_src = tr_inner_oofs[k][f_id]
else:
    y_src, p_src = y[tr_m], p[tr_m]
```
For the 6 models stored inside `tr_inner_oofs`, threshold tuning used strictly fold-internal predictions (`in_oof_*`). However, for the remaining 10 experiments falling into the `else` branch, `(y_src, p_src)` used `p[tr_m]` — slices of the **global outer OOF matrix**. Because each score `p[i]` for `i in fold j != m` was produced by outer fold model `M^(j)` trained on `tr_j` (which **included outer validation fold `va_m` and its labels `y[va_m]`**), selecting thresholds on `p[tr_m]` introduced indirect cross-fold outer-validation dependency into `F1_FH`. Notice, however, that model weights, predicted probabilities, `ROC-AUC`, `PR-AUC`, `Brier`, `ECE`, and `F1_050` were **unaffected**.

---

## 2. Classification of Experiments & Scope Boundaries

| Group | Models | Remediation Handling |
|---|---|---|
| **Remediated Tabular / Calibrated (`8`)** | `E0_nested_128_lgb`, `E3_nested_flow_ch_geo_bal`, `E4a_nested_static_graph`, `E4a_plus_modN_nested_lgb`, `E4b_nested_static_plus_NO`, `E5d_nested_cleanlab_lgb`, `E12_isotonic_nested_lgb`, `E12b_platt_nested_stack` | Strictly inner-OOF predictions computed purely inside `tr_m`; R2 inner thresholds applied to unchanged R1 outer `va_m` predictions. |
| **Preserved Strictly Nested (`6`)** | `E5a_nested_pruned_lgb`, `E6_nested_pruned_xgb`, `E7_nested_pruned_cb`, `E8_nested_pruned_et`, `E9a_nested_pruned_mlp`, `E10_nested_tabular_stack` | Verified valid R1 inner-OOF arrays loaded directly from `fold_{m}.npz` (`delta_corrected_vs_prev_f1_fh = 0.000000`). |
| **Standalone Frozen Reference (`1`)** | `E9b_conserved_transformer_ref` | Retained strictly for ranking (`ROC-AUC = 0.951398`, `PR-AUC = 0.765911`) & fixed threshold (`F1_050 = 0.860635`); `F1_FH` left `null` (`N/A`) since frozen Transformer retraining is disallowed. |
| **Excluded Non-Nested Meta (`1`)** | `E10b_nested_plus_conserved_tx` | Formally **EXCLUDED** (`EXCLUDED_NON_NESTED_TRANSFORMER_META`) from standard nested comparisons because `Z_tr_b` uses 1-level outer OOF `temporal_transformer_score`. |

---

## 3. Corrected Nested Threshold Architecture

Inside each outer fold `m in 1..5` (`tr_rows = 76,863–76,879`, `va_rows = 19,212–19,228`):
1. Partition `tr_m` into 4 stratified customer-grouped inner splits `_safe_inner_group_splits(y_tr, g_tr, 4, seed=42)` (`customer_group_overlap = 0`, `57,639–57,666` inner train -> `19,209–19,228` inner val).
2. Inside each `(itr -> iva)` split, compute strictly inner-OOF predictions where `iva` (and outer `va_m`) never enter model weights, scaling, pruning, Cleanlab weights, or early stopping:
   - `E0`, `E3`, `E4a`: `fit_predict_lgb_nested` inside `itr` predicting `iva`.
   - `E4a+N`, `E4b`: `build_fold_no_split` fitted purely on `itr -> iva`, scored by `fit_predict_lgb_nested`.
   - `E5d`: inside `itr`, runs `fold_strict_prune`, computes inner 3-fold unweighted LightGBM OOF predictions inside `itr`, flags training noise via `find_label_issues(y_tr[itr], ...)` (`355–417` flagged per split), fits weighted LightGBM (`0.35`/`1.0`) on `itr`, and scores `iva`.
3. Inside `tr_m` only:
   - `E12`: `compute_inner_oof_isotonic` fits `IsotonicRegression` on `in_oof_e5a[itr]` and scores `in_oof_e5a[iva]` across all 4 inner splits (out-of-sample within `tr_m`).
   - `E12b`: `compute_inner_oof_platt` fits `LogisticRegression` Platt scaling along `StratifiedGroupKFold(3, seed=42)` on `in_meta_oof` (out-of-sample within `tr_m`).
4. Select `th_tr = best_f1_over_grid(y_tr, in_oof_m)` purely inside `tr_m` and evaluate once on preserved R1 outer `va_m` probabilities.

---

## 4. Per-Fold Thresholds: Previously Reported R1 vs. Corrected R2

| Experiment | Status / Provenance | Previously Reported (`F1..F5`) | **Corrected Strictly Nested (`F1..F5`)** | Changed? |
|---|---|---|---|---|
| `E0_nested_128_lgb` | `REMEDIATED_R2_STRICT_INNER_OOF` | `[0.49, 0.46, 0.48, 0.48, 0.48]` | `[0.53, 0.53, 0.51, 0.42, 0.48]` | Yes |
| `E3_nested_flow_ch_geo_bal` | `REMEDIATED_R2_STRICT_INNER_OOF` | `[0.54, 0.54, 0.54, 0.42, 0.54]` | `[0.46, 0.30, 0.45, 0.46, 0.40]` | Yes |
| `E4a_nested_static_graph` | `REMEDIATED_R2_STRICT_INNER_OOF` | `[0.36, 0.45, 0.44, 0.44, 0.36]` | `[0.49, 0.45, 0.44, 0.36, 0.51]` | Yes |
| `E4a_plus_modN_nested_lgb` | `REMEDIATED_R2_STRICT_INNER_OOF` | `[0.51, 0.48, 0.51, 0.51, 0.42]` | `[0.39, 0.29, 0.39, 0.38, 0.38]` | Yes |
| `E4b_nested_static_plus_NO` | `REMEDIATED_R2_STRICT_INNER_OOF` | `[0.51, 0.51, 0.52, 0.54, 0.53]` | `[0.41, 0.44, 0.45, 0.46, 0.43]` | Yes |
| `E5a_nested_pruned_lgb` | `PRESERVED_R1_STRICT_INNER_OOF` | `[0.34, 0.29, 0.48, 0.42, 0.34]` | `[0.34, 0.29, 0.48, 0.42, 0.34]` | Preserved (`Δ=0`) |
| `E5d_nested_cleanlab_lgb` | `REMEDIATED_R2_STRICT_INNER_OOF` | `[0.25, 0.25, 0.25, 0.25, 0.25]` | `[0.18, 0.19, 0.30, 0.28, 0.20]` | Yes |
| `E6_nested_pruned_xgb` | `PRESERVED_R1_STRICT_INNER_OOF` | `[0.65, 0.64, 0.64, 0.59, 0.72]` | `[0.65, 0.64, 0.64, 0.59, 0.72]` | Preserved (`Δ=0`) |
| `E7_nested_pruned_cb` | `PRESERVED_R1_STRICT_INNER_OOF` | `[0.69, 0.65, 0.67, 0.75, 0.68]` | `[0.69, 0.65, 0.67, 0.75, 0.68]` | Preserved (`Δ=0`) |
| `E8_nested_pruned_et` | `PRESERVED_R1_STRICT_INNER_OOF` | `[0.68, 0.66, 0.67, 0.67, 0.66]` | `[0.68, 0.66, 0.67, 0.67, 0.66]` | Preserved (`Δ=0`) |
| `E9a_nested_pruned_mlp` | `PRESERVED_R1_STRICT_INNER_OOF` | `[0.90, 0.88, 0.88, 0.85, 0.86]` | `[0.90, 0.88, 0.88, 0.85, 0.86]` | Preserved (`Δ=0`) |
| `E10_nested_tabular_stack` | `PRESERVED_R1_STRICT_INNER_OOF` | `[0.23, 0.30, 0.29, 0.29, 0.23]` | `[0.23, 0.30, 0.29, 0.29, 0.23]` | Preserved (`Δ=0`) |
| `E12_isotonic_nested_lgb` | `REMEDIATED_R2_STRICT_INNER_OOF` | `[0.51, 0.51, 0.51, 0.51, 0.47]` | `[0.25, 0.38, 0.40, 0.34, 0.34]` | Yes |
| `E12b_platt_nested_stack` | `REMEDIATED_R2_STRICT_INNER_OOF` | `[0.28, 0.32, 0.28, 0.30, 0.28]` | `[0.22, 0.33, 0.32, 0.29, 0.21]` | Yes |

---

## 5. Corrected F1 Results & Unchanged Fixed `F1_050` Comparison

Source: [`corrected_aggregate_metrics.json`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/threshold_remediation_v1/corrected_aggregate_metrics.json) and [`corrected_fold_metrics.csv`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/threshold_remediation_v1/corrected_fold_metrics.csv). All `ROC-AUC`, `PR-AUC`, `Brier`, `ECE`, and `F1_050` figures remain **unchanged from R1**.

| Experiment | Provenance | Prev `F1_FH` | **Corrected `F1_FH`** | `Δ` (`Corr - Prev`) | Corr `P_FH` / `R_FH` | Corr `TP / FP / FN / TN` | **`F1_050` (Unchanged)** | `ROC-AUC` / `PR-AUC` *(Unchanged)* |
|---|---|---:|---:|---:|---:|---|---:|---|
| `E0_nested_128_lgb` | `REMEDIATED` | 0.792352 | **0.789379** | `-0.002973` | 0.760982 / 0.819978 | `2,200 / 691 / 483 / 92,717` | 0.791232 | `0.950893 / 0.732204` |
| `E3_nested_flow_ch_geo_bal` | `REMEDIATED` | 0.847414 | **0.846707** | `-0.000707` | 0.818435 / 0.877003 | `2,353 / 522 / 330 / 92,886` | 0.848000 | `0.955786 / 0.756376` |
| `E4a_nested_static_graph` | `REMEDIATED` | 0.851485 | **0.852133** | `+0.000648` | 0.827308 / 0.878494 | `2,357 / 492 / 326 / 92,916` | 0.851744 | `0.953794 / 0.770869` |
| `E4a_plus_modN_nested_lgb` | `REMEDIATED` | 0.850282 | **0.850009** | `-0.000273` | 0.820388 / 0.881849 | `2,366 / 518 / 317 / 92,890` | 0.851778 | `0.953446 / 0.766651` |
| `E4b_nested_static_plus_NO` | `REMEDIATED` | 0.852823 | **0.851992** | `-0.000831` | 0.825070 / 0.880731 | `2,363 / 501 / 320 / 92,907` | 0.853663 | `0.952075 / 0.774150` |
| `E5a_nested_pruned_lgb` | `PRESERVED` | 0.850402 | **0.850402** | `0.000000` | 0.816964 / 0.886694 | `2,379 / 533 / 304 / 92,875` | 0.853769 | `0.954228 / 0.763671` |
| `E5d_nested_cleanlab_lgb` | `REMEDIATED` | 0.860098 | **0.857194** | `-0.002904` | 0.831232 / 0.884830 | `2,374 / 482 / 309 / 92,926` | 0.850843 | `0.955908 / 0.779407` |
| `E6_nested_pruned_xgb` | `PRESERVED` | 0.848375 | **0.848375** | `0.000000` | 0.822541 / 0.875885 | `2,350 / 507 / 333 / 92,901` | 0.843816 | `0.955501 / 0.783941` |
| `E7_nested_pruned_cb` | `PRESERVED` | 0.847795 | **0.847795** | `0.000000` | 0.823096 / 0.874022 | `2,345 / 504 / 338 / 92,904` | 0.826589 | `0.953607 / 0.781099` |
| `E8_nested_pruned_et` | `PRESERVED` | 0.842412 | **0.842412** | `0.000000` | 0.823949 / 0.861722 | `2,312 / 494 / 371 / 92,914` | 0.759752 | `0.953213 / 0.764247` |
| `E9a_nested_pruned_mlp` | `PRESERVED` | 0.838391 | **0.838391** | `0.000000` | 0.822748 / 0.854640 | `2,293 / 494 / 390 / 92,914` | 0.793883 | `0.950102 / 0.765242` |
| **`E10_nested_tabular_stack`** | `PRESERVED` | 0.857917 | **0.857917** | `0.000000` | **0.831933 / 0.885576** | **`2,376 / 480 / 307 / 92,928`** | 0.851708 | `0.952081 / 0.769573` |
| `E12_isotonic_nested_lgb` | `REMEDIATED` | 0.853160 | **0.848787** | `-0.004373` | 0.813675 / 0.887067 | `2,380 / 545 / 303 / 92,863` | 0.853575 | `0.952643 / 0.769441` |
| **`E12b_platt_nested_stack`** | `REMEDIATED` | 0.858283 | **0.857195** | `-0.001088` | **0.832222 / 0.883712** | `2,371 / 478 / 312 / 92,930` | 0.851975 | `0.952218 / 0.770802` |
| `E9b_conserved_transformer_ref` | Standalone Ref | — | *N/A* | — | — | — | **0.860635** | `0.951398 / 0.765911` |
| `E10b_nested_plus_conserved_tx` | **EXCLUDED** | 0.866426 | *EXCLUDED* | — | — | — | — | *Non-nested TX meta* |

**Key Empirical Finding:** Once cross-fold threshold dependency is removed (`E5d` dropping `-0.002904` from `0.860098` to `0.857194`), **`E10_nested_tabular_stack` (`0.857917`) emerges as the #1 strictly nested tabular model on honest `F1_FH`**, virtually tied with **`E12b_platt_nested_stack` (`0.857195`)** and **`E5d_nested_cleanlab_lgb` (`0.857194`)**.

---

## 6. Adversarial Leakage Test Results

Implemented in [`test_r2_threshold_remediation.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/tests/research_engine/test_r2_threshold_remediation.py) and executed inside `pytest tests/research_engine`:
1. `test_inner_oof_threshold_invariant_to_outer_va_label_injection_and_feature_mutation`: Adversarially inverted all outer validation labels (`1 - y_va`) and perturbed `X_va` by `*250.0 - 75.0`; verified bit-identical (`max abs diff == 0.0`) inner-OOF arrays (`E0, E4b, E5d, E12, E12b`) and identical selected thresholds (`ths_1 == ths_2`).
2. `test_outer_va_labels_never_shift_selected_threshold`: Verified `select_inner_threshold_and_eval_fold` returns identical `th_tr` when outer `y_va` is inverted.
3. `test_cluster_bootstrap_binary_f1_matches_sklearn_weighted`: Verified exact algebraic equivalence (`|diff| <= 1e-6`) between pre-aggregated customer-cluster bootstrap `(tp_c, fp_c, fn_c)` and weighted `sklearn.metrics.f1_score(..., sample_weight=rw)`.

---

## 7. Statistical Uncertainty (`B = 1,000` Paired Customer-Cluster Bootstrap)

Source: [`f1_bootstrap_results.json`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/threshold_remediation_v1/f1_bootstrap_results.json) (`95,820` customer clusters, `seed = 42`, empirical exceedance proportion — not a parametric p-value):

| Candidate vs `E0_nested_128_lgb` | Corrected `ΔF1_FH` Mean | 95% CI `[Low, High]` | `Prop(>0)` | Fixed `ΔF1_050` Mean *(Unchanged)* | 95% CI `[Low, High]` | `Prop(>0)` |
|---|---:|:---:|---:|---:|:---:|---:|
| `E3_nested_flow_ch_geo_bal` | `+0.056974` | `[+0.048332, +0.065955]` | `1.000` | `+0.056444` | `[+0.048205, +0.065440]` | `1.000` |
| `E4a_nested_static_graph` | `+0.062509` | `[+0.054086, +0.071455]` | `1.000` | `+0.060270` | `[+0.051910, +0.069598]` | `1.000` |
| `E4a_plus_modN_nested_lgb` | `+0.060343` | `[+0.051956, +0.069228]` | `1.000` | `+0.060236` | `[+0.051566, +0.069105]` | `1.000` |
| `E4b_nested_static_plus_NO` | `+0.062407` | `[+0.053673, +0.071209]` | `1.000` | `+0.062227` | `[+0.053857, +0.071047]` | `1.000` |
| `E5a_nested_pruned_lgb` | `+0.060765` | `[+0.052091, +0.069502]` | `1.000` | `+0.062263` | `[+0.053821, +0.071549]` | `1.000` |
| `E5d_nested_cleanlab_lgb` | `+0.067503` | `[+0.059553, +0.076167]` | `1.000` | `+0.059266` | `[+0.049877, +0.068867]` | `1.000` |
| `E6_nested_pruned_xgb` | `+0.058833` | `[+0.050261, +0.067561]` | `1.000` | `+0.052316` | `[+0.043801, +0.061391]` | `1.000` |
| `E7_nested_pruned_cb` | `+0.058120` | `[+0.049227, +0.067014]` | `1.000` | `+0.035164` | `[+0.026585, +0.043881]` | `1.000` |
| `E8_nested_pruned_et` | `+0.052661` | `[+0.044653, +0.061566]` | `1.000` | `-0.031799` | `[-0.042278, -0.021890]` | `0.000` |
| `E9a_nested_pruned_mlp` | `+0.048613` | `[+0.040145, +0.058515]` | `1.000` | `+0.002445` | `[-0.008175, +0.012534]` | `0.705` |
| **`E10_nested_tabular_stack`** | **`+0.068241`** | **`[+0.060158, +0.076667]`** | **`1.000`** | `+0.060183` | `[+0.051550, +0.069458]` | `1.000` |
| `E12_isotonic_nested_lgb` | `+0.059120` | `[+0.050396, +0.067750]` | `1.000` | `+0.062084` | `[+0.053308, +0.071069]` | `1.000` |
| `E12b_platt_nested_stack` | `+0.067515` | `[+0.059895, +0.076006]` | `1.000` | `+0.060462` | `[+0.051823, +0.069857]` | `1.000` |

---

## 8. Verification, Protected Artifact Integrity & Test Results

- **Confusion Matrix & Schema Integrity:** `corrected_fold_metrics.csv` (`70` rows = `14 experiments x 5 folds`), `corrected_aggregate_metrics.json` (`14` experiments + `2` status records), `CM_FH_MISMATCHES = []`.
- **Protected Artifacts (`scripts/phase1c_eval_diagnostics.py --skip-data`):** **`status: PASS`**, **`11/11`** SHA-256 checksums matched (`0` missing, `0` mismatches).
- **Automated Test Suites (all executed after R2 code/outputs finalized):**
  - `.venv-research` (`tests/research_engine`): **`15 passed`** (`5` research + `7` R0 + `3` R2 adversarial tests).
  - `.venv-phase3` (7 offline phase suites): **`50 passed`**.
  - `.venv-phase2b` (`tests/test_phase2c_transformer_diagnostics.py`): **`2 passed`**.

---

## 9. Remaining Limitations

1. **Frozen Transformer 1-Level Constraint:** Without retraining the Phase 2D2 Transformer inside `5 x 4` inner folds, `E9b` cannot yield an inner-OOF `F1_FH` and `E10b` cannot enter standard strictly nested comparisons.
2. **Isotonic Step-Plateau Sensitivity (`E12`):** Inner 4-fold isotonic calibration produces coarser probability steps on smaller inner splits than full `tr_m`, shifting `E12` inner thresholds down (`[0.25–0.40]`) and trimming `F1_FH` (`0.853160 -> 0.848787`), whereas smooth parametric Platt (`E12b`, `0.857195`) remains much closer to its optimal boundary.
3. **`E12b` Inner `C` Coupling:** `in_meta_oof` reused `meta.C_[0]` tuned on `(Z_tr, y_tr)` purely within `tr_m`; while strictly isolated from `va_m`, nesting `LogisticRegressionCV` individually inside each `sgkf_meta` split would eliminate even that minor within-`tr_m` hyperparameter sharing in future runs.
