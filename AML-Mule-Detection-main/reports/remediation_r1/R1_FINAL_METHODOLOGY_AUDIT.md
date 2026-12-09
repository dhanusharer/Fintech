# MULE-X — R1 Final Methodology Audit (Read-Only Independent Verification)

**Audit Date:** `2026-12-03`  
**Audit Scope:** Read-only code-level and output-level verification of Remediation R1 Full-Corpus Strictly Nested Protocol A (`96,091` accounts, `2,683` positives = `2.7921%`, `95,820` customer clusters).  
**Primary Inspected Sources:**
- [`full_r1_runner.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/full_r1_runner.py)
- [`base_estimators.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/base_estimators.py)
- [`fold_ops.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/fold_ops.py)
- [`baseline_and_forensics.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/audit/baseline_and_forensics.py)
- [`run_phase2d2_oof.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/scripts/run_phase2d2_oof.py)
- [`benchmark_suite.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/ml/evaluation/benchmark_suite.py)
- [`test_r0_nested_leakage.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/tests/research_engine/test_r0_nested_leakage.py)

---

## Executive Audit Scorecard (`PASS` / `FAIL` / `UNRESOLVED`)

| Audit Area | Check Item | Verdict | Primary Technical Evidence |
|---|---|---|---|
| **1. Transformer Stacking (`E10b`)** | 1a. Standalone Phase 2D2 OOF provenance (`E9b_conserved_transformer_ref`) | **PASS** | `run_phase2d2_oof.py:112-466`: fixed 6-epoch schedule per outer fold `k`, zero `va_k` early stopping, exact `fold_id`/`label` alignment across `96,091` rows. |
| **1. Transformer Stacking (`E10b`)** | 1b. `E10b` outer-fold independence (`Z_tr_b` meta-feature provenance) | **FAIL** | `full_r1_runner.py:559-564`: 6th column in `Z_tr_b` pulls 1-level outer OOF `temporal_transformer_score` for `tr_m`; Transformer fold models `M_tx^(k!=m)` saw `va_m` labels during training. **`E10b` MUST remain EXCLUDED as exploratory.** |
| **2. Threshold Selection** | 2a. Exact `F1_050` definition & zero-leakage evaluation | **PASS** | `full_r1_runner.py:634,651,673,692`: fixed cutoff `0.50` evaluated per-fold and globally (`96,091` accounts); zero label access. |
| **2. Threshold Selection** | 2b. Direct `va_m` label exclusion during threshold search (all 16 models) | **PASS** | `full_r1_runner.py:640-649`: `best_f1_over_grid` runs only on `tr_m`-indexed vectors (`tr_inner_oofs[k][f_id]` or `y[tr_m], p[tr_m]`). |
| **2. Threshold Selection** | 2c. Strict 2-level outer-fold independence of `F1_FH` threshold search | **PARTIAL / FAIL** | **PASS** for 6 inner-OOF models (`E5a, E6, E7, E8, E9a, E10`). **FAIL** for 10 models hitting `else: y_src, p_src = y[tr_m], p[tr_m]` (`E0, E3, E4a, E4a+N, E4b, E5d, E9b, E10b, E12, E12b`), where `p[tr_m]` comes from outer models `M^(j!=m)` trained on `tr_j` containing `va_m`. |
| **2. Threshold Selection** | 2d. Per-fold confusion matrices & aggregate OOF `F1` calculation reconciliation | **PASS** | Micro-averaged global `f1_score(y, pred_fh)` verified exact; `0` summation mismatches across all 16 experiments in `fold_metrics.csv` vs `aggregate_metrics.json`. |
| **3. Cleanlab (`E5d`)** | 3a. Strict `tr_m`-only inner-OOF issue detection & weight assignment | **PASS** | `full_r1_runner.py:465-485,510-531`: `find_label_issues(labels=y_tr, ...)` uses only 4-fold inner `in_oof_lgb`; weights `0.35`/`1.0` applied solely on `tr_m`; zero post-cutoff weighting; `va_m` labels untouched. |
| **3. Cleanlab (`E5d`)** | 3b. Weighted tree inner early-stopping boundary | **PASS** | `base_estimators.py:64-83`: `_inner_es_split(y_tr, g_tr)` slices `sw_itr = sw_tr[itr]`; refits `X_tr_p` (`n_estimators=[108,100,105,107,100]`). Note: `scale_pos_weight` omitted when `sample_weight_tr` provided, naturally lowering `E5d` probabilities (`mean=0.026870`). |
| **4. Calibration (`E12`, `E12b`)** | 4a. Strictly nested `tr_m`-only Isotonic (`E12`) & Platt (`E12b`) fitting | **PASS** | `full_r1_runner.py:545-574`: `E12` fits `IsotonicRegression` solely on `(in_oof_lgb, y_tr)`; `E12b` fits `LogisticRegression` Platt scaler solely on `(_to_logit(in_meta_oof), y_tr)`. Zero `va_m` access. |
| **4. Calibration (`E12`, `E12b`)** | 4b. Brier score & 10-bin ECE calculations | **PASS** | Exact numerical match (`CAL_EXACT_MATCH: True`) between `outer_oof_predictions.parquet` and `aggregate_metrics.json`/`calibration_metrics.json` across all 16 models (`ECE_E12 = 0.000685`, `Brier_E12b = 0.007254`). |
| **5. Statistical Uncertainty** | 5a. Customer-cluster paired bootstrap (`B=1000`, seed `42`) | **PASS** | `full_r1_runner.py:182-223`: resamples `95,820` `customer_id` clusters (`rng = default_rng(42)`), preserves `271` multi-account customers via multiplicity weights, evaluates paired `ΔAUC`/`ΔAP` percentile CIs. Pooled across OOF (unstratified across folds); covers 10 selected candidates vs `E0`. |
| **6. Artifacts & Tests** | 6a. Protected 11-artifact SHA-256 parity & suite verification | **PASS** | `11/11` SHA-256 hashes matched; `12` research/leakage tests (`PASS`), `50` Phase 3 offline tests (`PASS`), `2` Phase 2B diagnostics (`PASS`). |

---

## 1. Transformer Stacking Audit (`E10b_nested_plus_conserved_tx`)

### 1.1 Code-Level Inspection
In [`full_r1_runner.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/full_r1_runner.py):
- Lines `251`, `261`, `311`: Loads `temporal_transformer_score` read-only from `EVAL_V2_OOF_PATH` ([`oof_comparison_96091.parquet`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/evaluation_v2/oof_comparison_96091.parquet)), verified aligned identically on `account_id`, `fold_id` (`1..5`), and `label == is_mule` (`96,091` rows).
- Upstream origin (`scripts/run_phase2d2_oof.py:112-466` & `src/ml/evaluation/benchmark_suite.py:276-286`): `run_phase2d2_oof.py` trained 5 outer fold Transformer models (`eval_fold = 1..5`) with fixed 6-epoch cosine schedule, outer-train-only `FoldLocalEventPreprocessor` and `pos_weight`, predicting `role="val"` strictly once at epoch 6 (**PASS** on 1-level outer OOF provenance for `E9b_conserved_transformer_ref`).
- However, in Stage G stacking (`full_r1_runner.py:559-563`):
  ```python
  Z_tr_b = np.column_stack([Z_tr, _to_logit(tr_base_sub["temporal_transformer_score"].fillna(0.0).to_numpy())])
  Z_va_b = np.column_stack([Z_va, _to_logit(oof_preds["E9b_conserved_transformer_ref"][va_m])])
  meta_b = LogisticRegressionCV(Cs=10, cv=sgkf_meta, max_iter=500, random_state=RANDOM_SEED).fit(Z_tr_b, y_tr)
  va_fold_preds["E10b_nested_plus_conserved_tx"] = meta_b.predict_proba(Z_va_b)[:, 1]
  ```

### 1.2 Proof of Outer-Fold Non-Independence in `E10b`
Consider outer fold `m` (e.g., `m = 1`). Let `va_1` denote accounts in fold `1`, and `tr_1` denote accounts in folds `{2, 3, 4, 5}`:
1. For the **5 tabular columns (`Z_tr`)**, every entry was produced by **inner 4-fold cross-fitting strictly inside `tr_1`** (`full_r1_runner.py:454-505`), so **zero accounts or labels from `va_1` (`y[va_1]`) ever influenced `Z_tr`**.
2. For the **6th column (`tr_base_sub["temporal_transformer_score"]`)**, an account `i in fold k` (`k in {2,3,4,5}`) receives a prediction produced by the Phase 2D2 fold model `M_tx^(k)`, which was trained on `folds != k` — **which INCLUDES outer validation accounts `va_1` and their ground-truth labels `y[va_1]`** (`run_phase2d2_oof.py:255`).
3. Consequently, **outer validation labels `y[va_m]` directly influenced the Transformer weights that generated the `E10b` meta-training feature column inside `Z_tr_b`**, violating strict 2-level outer-fold independence and creating a mismatch between `M_tx` trained on `4/5` of data (`~76,870` rows) vs. tabular inner models trained on `3/5` (`~57,650` rows) during `meta_b` weight/regularization fitting.
4. Additionally, `E10b` also falls back to outer `p[tr_m]` during threshold selection (`full_r1_runner.py:646`).

**Area 1 Verdict:** **FAIL** on strict 2-level outer-fold independence for `E10b_nested_plus_conserved_tx` (while `E9b_conserved_transformer_ref` standalone OOF provenance = **PASS**).  
**Mandate:** **`E10b_nested_plus_conserved_tx` MUST remain EXCLUDED from standard strictly nested comparisons and classified solely as exploratory**, unless replaced in a future authorized phase by a 2-level nested Transformer whose inner OOF scores on `tr_m` never see `va_m`.

---

## 2. Threshold Selection Audit (`F1_FH` & `F1_050`)

### 2.1 Exact Definitions
- **Threshold optimizer (`best_f1_over_grid`, `baseline_and_forensics.py:81-97`):** Evaluates the 91-point threshold grid `{0.05, 0.06, ..., 0.95}` (`np.round(np.arange(0.05, 0.96, 0.01), 2)`) and picks the lowest threshold achieving strict maximum `f1_score(y_true, (y_prob >= th).astype(np.int32), zero_division=0)`.
- **`F1_050` (`f1_fixed_050`, `full_r1_runner.py:634,651,673,692`):** Binary predictions `p50 = (p >= 0.50).astype(np.int32)` at fixed threshold `0.50` (per-fold in `fold_metrics.csv`; concatenated globally across all `96,091` accounts in `aggregate_metrics.json`). **PASS** (zero threshold optimization leakage).
- **`F1_FH` (`f1_fold_honest`, `full_r1_runner.py:636-682,697-701`):** For each outer fold `f_id in 1..5`:
  1. Tunes `th_tr` via `best_f1_over_grid(y_src, p_src)` where `(y_src, p_src)` has length `len(tr_m)` (`76,863–76,879`), never containing `y[va_m]`.
  2. Applies `th_tr` to `p[va_m]` (`va_p_fh = (p[va_m] >= th_tr).astype(np.int32)`), logs per-fold `f1_fold_honest`, `prec_fh`, `rec_fh`, `tr_tuned_threshold`, and confusion counts (`tp_fh, fp_fh, fn_fh, tn_fh`), and writes `pred_fh[va_m] = va_p_fh`.
  3. **Aggregate `f1_fold_honest`:** Micro-averaged global `f1_score(y, pred_fh, zero_division=0)` across the concatenated `96,091`-row binary decision vector `pred_fh` (NOT the unweighted mean of per-fold F1 scores).

### 2.2 Per-Fold Confusion Matrix & Aggregate Reconciliation (`PASS`)
Verified programmatically against `fold_metrics.csv` and `aggregate_metrics.json`:
- Across all **16 experiments**, the sum of per-fold (`tp_fh`, `fp_fh`, `fn_fh`, `tn_fh`) in `fold_metrics.csv` matches `confusion_matrix_fold_honest` in `aggregate_metrics.json` with **`0` mismatches (`CM_FH_SUM_MISMATCHES: []`)**.
- Identical exact match for fixed `0.50` (`CM_050_SUM_MISMATCHES: []`).

### 2.3 Critical Inner-vs-Outer Source Finding on Threshold Optimization (`full_r1_runner.py:643-648`)
Code inspection reveals two distinct paths at lines `313-315` and `643-648`:
```python
if k in tr_inner_oofs and f_id in tr_inner_oofs[k]:
    y_src, p_src = tr_inner_oofs[k][f_id]
else:
    y_src, p_src = y[tr_m], p[tr_m]
```
1. **Six (6) Strictly Inner-OOF Thresholded Models (`PASS`):**
   - `E5a_nested_pruned_lgb`, `E6_nested_pruned_xgb`, `E7_nested_pruned_cb`, `E8_nested_pruned_et`, `E9a_nested_pruned_mlp`, `E10_nested_tabular_stack`
   - Verified in `checkpoints/fold_1.npz` (`F1_NPZ_IN_KEYS`) and `full_r1_runner.py:581-586`: `(y_src, p_src)` equals `(y_tr, in_oof_*)` generated **strictly inside `tr_m`** via inner 4-fold CV (or inner 3-fold `StratifiedGroupKFold` meta-OOF for `E10`). Zero `(X[va_m], y[va_m])` records ever touched these predictions or thresholds.
2. **Ten (10) Models Falling Into `else: y_src, p_src = y[tr_m], p[tr_m]` (`FAIL` for strict 2-level threshold independence):**
   - `E0_nested_128_lgb`, `E3_nested_flow_ch_geo_bal`, `E4a_nested_static_graph`, `E4a_plus_modN_nested_lgb`, `E4b_nested_static_plus_NO`, `E5d_nested_cleanlab_lgb`, `E9b_conserved_transformer_ref`, `E10b_nested_plus_conserved_tx`, `E12_isotonic_nested_lgb`, `E12b_platt_nested_stack`.
   - Although `y[tr_m]` excludes `y[va_m]`, `p[tr_m]` consists of **outer OOF predictions** on folds `j != m`, whose fold models `M^(j)` trained on `tr_j` **containing `(X[va_m], y[va_m])`**. Hence `p[tr_m]` has indirect cross-fold dependency on `va_m`. Empirically visible on `E5d` (`fold_honest_thresholds = [0.25, 0.25, 0.25, 0.25, 0.25]` matching `oof_opt_threshold = 0.25`) and `E12` (`[0.51, 0.51, 0.51, 0.51, 0.47]`).
   - **Important Boundary Note:** This threshold-lookup caveat affects **ONLY `F1_FH`** for those 10 models; it has **ZERO effect** on their predicted probabilities (`outer_oof_predictions.parquet`), `ROC-AUC`, `PR-AUC`, `Brier`, `ECE`, or `F1_050` / `F1_046`.

---

## 3. Cleanlab Audit (`E5d_nested_cleanlab_lgb`)

Verified in [`full_r1_runner.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/full_r1_runner.py#L454-L531) and [`base_estimators.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/base_estimators.py#L36-L83):
1. **Strictly Nested Input (`PASS`):** `cl_probs = np.column_stack([1.0 - in_oof_lgb, in_oof_lgb])` derives solely from `in_oof_lgb`, predicted by 4 inner customer-grouped splits (`_safe_inner_group_splits`) using inner-only Module N/O features and inner-only pruning (`df_itr -> df_iva`) entirely inside `tr_m`.
2. **Outer Label Isolation (`PASS`):** `find_label_issues(labels=y_tr, pred_probs=cl_probs, ...)` inspects only `y_tr`. Flagged accounts (`[546, 491, 516, 529, 519]` across Folds `1..5`) receive weight `0.35` vs `1.0` solely in `sw_tr` (`post_cutoff_weighting_applied = false`, `va_labels_touched = false`).
3. **Weighted Inner Early Stopping (`PASS`):** `fit_predict_lgb_nested(..., sample_weight_tr=sw_tr)` slices `sw_itr = sw_tr[itr]` using `_inner_es_split(y_tr, g_tr)`, stops on `(X_tr[iva], y_tr[iva])` (choosing `[108, 100, 105, 107, 100]` trees), refits `X_tr_p` with `sw_tr`, and scores untouched `X_va_p`.
4. **Class-Weight Interaction Observation (Valid Behavior):** At `base_estimators.py:64-65`, `scale_pos_weight` (`~10.0`) is set only `if sample_weight_tr is None`. Therefore `E5d` trains near natural `2.79%` base odds (with `0.35` noise damping), yielding near-unbiased `mean_pred_prob = 0.026870` (explaining why its peak F1 threshold is `0.25` instead of `~0.46`). Note: `E5d`'s `F1_FH` threshold search itself hit the `else` branch in Audit Area 2.

---

## 4. Calibration Audit (`E12_isotonic_nested_lgb` & `E12b_platt_nested_stack`)

1. **Fitting Boundaries (`PASS`):**
   - **`E12` (`full_r1_runner.py:567-569`):** `IsotonicRegression(out_of_bounds="clip").fit(in_oof_lgb, y_tr)` is fitted strictly on `tr_m`'s inner 4-fold OOF predictions and `y_tr`, then applied via `iso.transform(va_lgb)` to untouched outer `va_m`.
   - **`E12b` (`lines 545-549, 571-573`):** Within `tr_m`, fits sub-models `LogisticRegression(C=meta.C_[0])` across `sgkf_meta` splits to obtain inner meta-OOF `in_meta_oof`, then fits `LogisticRegression(C=1.0).fit(_to_logit(in_meta_oof).reshape(-1, 1), y_tr)` and transforms `_to_logit(va_stack).reshape(-1, 1)`. Zero `va_m` features or labels participate. *(Minor internal detail: `meta.C_[0]` comes from `LogisticRegressionCV` on `(Z_tr, y_tr)`, remaining 100% inside `tr_m` with zero `va_m` leakage.)*
2. **Brier & ECE Formula Verification (`PASS`):**
   - `brier_score_loss(y, p)` and `compute_ece(y, p, n_bins=10)` (`baseline_and_forensics.py:69-78`) implement standard mean squared error and equal-width 10-bin ECE `sum_i (cnt_i / n) * |mean(y_i) - mean(p_i)|` over `[0.0, 0.1), ..., [0.9, 1.0]`.
   - Independent recalculation from `outer_oof_predictions.parquet` confirms **`CAL_EXACT_MATCH: True`** for all 16 models (`E12`: `Brier = 0.007304`, `ECE = 0.000685`; `E12b`: `Brier = 0.007254`, `ECE = 0.001778`).
   - *Diagnostic note:* Equal-width decile binning under `2.79%` prevalence concentrates `96.65%` of `E12` rows (`92,877 / 96,091`) inside `[0.0, 0.1)`; the calculation itself is exact and consistent across `calibration_metrics.json` and `aggregate_metrics.json`.

---

## 5. Statistical Uncertainty Audit (`_customer_cluster_bootstrap`)

Verified in [`full_r1_runner.py:182-223, 720-722`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/full_r1_runner.py#L182-L223):
- **Resampling Unit (`PASS`):** Unique `customer_id` clusters (`n_cust = 95,820`), drawn uniformly with replacement (`size = 95,820`) for `B = 1,000` replicates.
- **Repeated Accounts per Customer (`PASS`):** Data contains `95,549` 1-account customers and `271` 2-account customers (`MAX_ACCTS_PER_CUST = 2`, `95,549 + 2 * 271 = 96,091`). Multiplicity counts `mult = np.bincount(drawn, minlength=n_cust)` map via `rw = mult[cust_codes]` to all accounts of a sampled customer before passing `sample_weight=rw[nz]` into `roc_auc_score` and `average_precision_score`, faithfully preserving intra-customer correlation.
- **Paired Comparisons (`PASS`):** Every replicate `b` scores baseline `E0_nested_128_lgb` and all 10 candidates (`E3, E4a, E4a+ModN, E4b, E5a, E5d, E7, E9b_TX, E10, E10b`) on the identical customer-cluster weight vector `rw`. *(Scope note: `E6`, `E8`, `E9a`, `E12`, `E12b` were not included in `boot_targets`.)*
- **CI Method & Interpretation (`PASS`):** Non-parametric 2.5th/97.5th percentile CIs and empirical proportions `(delta > 0).mean()`, explicitly labeled `"NOT a parametric p-value"`.
- **Random Seed (`PASS`):** Deterministic `np.random.default_rng(42)` (`RANDOM_SEED = 42`).
- **Fold Aggregation (`PASS` — documented assumption):** Resampling pools across all `95,820` customer clusters globally (each customer sits exclusively in 1 outer fold due to `0` cross-fold leaks), without fold-stratified block counts, allowing natural `O(1/sqrt(n_cust))` fold-share jitter per bootstrap replicate.

---

## 6. Post-Audit Integrity & Test Verification (All Read-Only, Freshly Executed)

- **Protected Artifacts (`scripts/phase1c_eval_diagnostics.py --skip-data`):** **`status: PASS`**, **`11/11`** SHA-256 checksums matched (`0` missing, `0` mismatches).
- **Research & Adversarial Leakage Suite (`.venv-research`, `tests/research_engine`):** **`12 passed`**.
- **Phase 3 Offline Regression Suites (`.venv-phase3`, 7 test files):** **`50 passed`**.
- **Phase 2B Transformer Diagnostics (`.venv-phase2b`, `test_phase2c_transformer_diagnostics.py`):** **`2 passed`**.

---

## 7. Actionable Summary Before Any Next Stage Authorization

1. **Keep `E10b_nested_plus_conserved_tx` excluded** from primary R1 strictly nested leaderboards due to 1-level Transformer OOF cross-fold training leakage into `Z_tr_b`.
2. **Use `E5d_nested_cleanlab_lgb`, `E6_nested_pruned_xgb`, `E7_nested_pruned_cb`, `E10_nested_tabular_stack`, and `E12`/`E12b`** using **`ROC-AUC`, `PR-AUC`, `Brier`, `ECE`, and `F1_050`** as cleanly nested primary comparisons, and limit **`F1_FH` claims** strictly to the **6 inner-OOF-thresholded models** (`E5a, E6, E7, E8, E9a, E10`) unless inner-OOF predictions are added for `E0..E4b, E5d, E12, E12b` in a future run.
3. No production code, models, or predictions were modified during this audit. Stopping cleanly pending explicit user authorization.
