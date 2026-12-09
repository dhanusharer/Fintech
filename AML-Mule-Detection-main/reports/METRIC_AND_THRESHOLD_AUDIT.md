# MULE-X — Metrics, Baselines, Calibration, Labels & Uncertainty Audit

## 1. E0 Historical Baseline Reconciliation ([models/model_registry.json](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/models/model_registry.json))

| Metric / Field | Previously Recorded Historical Value | Source of Record | New Full `E0_baseline_128_lgb` (`Stage C`) | Audit Reconciliation Verdict |
|---|---|---|---|---|
| **3-Model Blended Ensemble AUC** | `0.95078` | `model_registry.json` (`v7_GBDT_Ensemble`), `eval_v2["strict_gbdt_oof_score"] = 0.950779` | N/A (`E0` is standalone LightGBM) | `VERIFIED`: `0.95078` is the 3-model ensemble (`0.60 LGB + 0.35 XGB + 0.05 CB`), NOT standalone LightGBM. |
| **3-Model Blended Ensemble AP** | `0.746302` | `eval_v2["strict_gbdt_oof_score"]` (`0.74630` in `model_registry.json`) | N/A | `VERIFIED`: Same 3-model ensemble pooled OOF distinction. |
| **Standalone LightGBM AUC** | `0.95274` | `model_registry.json` line 32 (`lightgbm_standalone_cv_roc_auc`) | **`0.952743`** | `VERIFIED`: 5-decimal match to canonical standalone LightGBM OOF! |
| **Standalone LightGBM AP** | `0.74281` | `model_registry.json` line 33 (`lightgbm_standalone_cv_average_precision`) | **`0.742806`** | `VERIFIED`: 5-decimal match to canonical standalone LightGBM OOF! |
| **Historical F1 Score** | `0.79628` (`@ 0.46`) | `output/metrics.json` (hardcoded in `retrain_leakage_free_ensemble.py` line 263) | **`0.796280` (`@ 0.46`)** | `VERIFIED`: `E0` exact-matched standalone LightGBM's hardcoded `0.79628 @ 0.46`! |
| **Gate 2 vs Stage C Determinism** | `max_abs_diff = 0.0` | `e0_baseline_oof.parquet` vs `oof_predictions_pa.parquet` | `corr = 1.0`, `max_abs_diff = 0.0` | `VERIFIED`: Bit-exact reproduction between Gate 2 and Stage C. |

**Observed Implementation Differences Explained:**
1. **`lgb_models.pkl` vs New `E0`:** [retrain_leakage_free_ensemble.py](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/scripts/retrain_leakage_free_ensemble.py#L75-L109) passed NumPy arrays (`n_estimators=300`, `n_jobs=-1`, best iterations `[253, 128, 210, 236, 205]`, storing `Column_0..Column_127`), whereas new `E0` uses `n_estimators=500` and `n_jobs=4` (same `StratifiedGroupKFold(5, shuffle=True, random_state=42)` and identical `feature_cols.pkl` order -> early stopping fires identically before iteration `300`, yielding exact `0.952743` AUC / `0.742806` AP / `0.796280` F1).
2. **Fold AP Spread Difference:** `model_registry.json` lists fold APs `[0.80374, 0.68654, 0.71240, 0.74414, 0.75880]` (`mean 0.74112`) for the 3-model ensemble vs new `E0` standalone LightGBM `[0.79137, 0.69198, 0.71072, 0.74657, 0.75592]` (`mean 0.73931`). Do **not** conflate the 3-model ensemble (`0.95078 / 0.746302`) with standalone LightGBM (`0.95274 / 0.74281`).

---

## 2. Threshold & Metric Methodology Audit ([experiment_runner.py](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/training/experiment_runner.py#L127-L180))

- **`f1_fixed_050` & `f1_fixed_046` (`VERIFIED` Unbiased):** Static cutoff (`oof >= 0.50` or `0.46`) with zero evaluation-label access. Depends strongly on base-rate calibration (e.g., `E6_XGB` scores poorly at `0.50` unless calibrated).
- **`f1_fold_honest` (`VERIFIED` Recommended Unbiased F1):** For each fold `f in 1..5`, sweeps `[0.05..0.95]` strictly on `y[fold != f], oof[fold != f]` via `best_f1_over_grid` and applies that fold's threshold strictly to held-out `fold == f`.
- **`f1` / `f1_oof_tuned` (`best_threshold`) (`FAILED` as Unbiased Selection Metric):** Optimizes threshold across all `96,091` concatenated validation rows jointly (`best_f1_over_grid(y, oof)`). **Retained only as an in-sample OOF upper bound**; all model comparisons must anchor on **`f1_fold_honest`**, **`f1_fixed_050`**, **`PR-AUC`**, and **`ROC-AUC`**.

---

## 3. Calibration Audit (No New Calibration Fitted)

| Model | Base Weight / Objective Effect | Mean Pred Prob (True `0.027921`) | Brier | ECE (10-bin) | Fit/Eval Independence & Diagnosis |
|---|---|---:|---:|---:|---|
| `E0_LGB` | `scale_pos_weight=10.0`, logloss | `0.033229` | `0.010017` | `0.005308` | `VERIFIED` OOF; mild positive shift from weight `10`. |
| `E5a_LGB` | `scale_pos_weight=10.0`, logloss | `0.030844` | `0.007413` | `0.002982` | `VERIFIED` best uncalibrated probability calibration (`+46%` ECE drop vs E0). |
| `E6_XGB` | `scale_pos_weight=10.0`, `eval_metric=aucpr` | **`0.330668`** (`11.8x`) | `0.113414` | `0.309438` | `FAILED` probability scale: `spw=10` shifts log-odds by `+ln(10)≈2.30` and `aucpr` stopping preserves spread (`p50=0.328`), inflating Brier/ECE without Platt scaling. |
| `E7_CB` | `scale_pos_weight=10.0`, `PRAUC` | `0.083516` (`3.0x`) | `0.014139` | `0.055594` | `PARTIALLY VERIFIED` ranking only; moderate base-rate inflation (`spw=10`). |
| `E8_ET` | `balanced_subsample` (`~34.8x`) | n/a | `0.017781` | `0.076744` | `PARTIALLY VERIFIED` ranking only; balanced bootstrap over-predicts prior. |
| `E9b_TX` | Conserved Phase 2D2 raw score | `0.029987` | `0.007802` | `0.006505` | `VERIFIED` well-calibrated natively. |
| `E10_Stack` | `LogisticRegressionCV` over OOF probs | `0.027961` | **`0.007094`** | `0.002003` | `PARTIALLY VERIFIED` (1-level OOF); logistic fit matches true prevalence (`0.0280`). |
| `E11_RankAvg` | Global `.rank(pct=True)` mean | `~0.500000` | `0.263097` | `0.472084` | `FAILED` (transductive full-cohort rank mapping + non-probability uniform distribution). |
| `E12_Isotonic` | `IsotonicRegression` on `tr_idx` -> `va_idx` | `~0.0279` | `0.007347` | **`0.000466`** | `VERIFIED` outer fit/eval separation (`oof_e5` 1-level base). |
| `E12b_Platt` | `LogisticRegression` on `E10[tr_idx]` -> `va_idx` | `~0.0279` | `0.007565` | `0.001992` | `VERIFIED` outer fit/eval separation (inherits `E10` 1-level base). |

---

## 4. Label-Quality Audit (`E5d`, [label_audit_table.parquet](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v2/label_audit_table.parquet))

- **Counts Verified:** `664` Cleanlab suspected issues (`253` positive labels, `411` negative labels); `754` post-cutoff positives (`mule_flag_date > 2025-06-30`, top reason: `Routine Investigation = 204`, `null = 79`, `High-Value Activity on New Account = 66`); `11` overlap between sets.
- **Provenance Flaw Found (`FAILED` strict fold separation & post-alert leakage):**
  1. In [experiment_runner.py](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/training/experiment_runner.py#L583-L614), `find_label_issues(labels=y, pred_probs=prob_2d)` runs over all `96,091` `oof_e5` rows jointly. Because `oof_e5[tr_idx]` was generated by fold models that trained on `va_idx`, `soft_w[tr_idx]` indirectly encodes validation-fold labels!
  2. Using future `mule_flag_date > 2025-06-30` to downweight ONLY positives (`0.20`) injects future alert metadata asymmetrically into training priors without reweighting validation controls.
  3. **Rule Enforced:** Classify `E5d` strictly as an **exploratory diagnostic**, treat all `1,407` unique accounts as un-relabeled **human investigation candidates**, and do NOT use post-cutoff weighting cleanly in Protocol B.

---

## 5. Statistical Validity & Customer-Cluster Bootstrap (`B=500`, `95,820` Groups)

- **Why 5-Fold Paired t-Test Fails Rigor (`FAILED` inferential validity):** With `df = 4`, fold training sets share `75%` of data (`~75%` overlap), violating sample independence and inflating Type I error / collapsing statistical power (Nadeau & Bengio, 2003).
- **Read-Only `B=500` Customer-Cluster Paired Bootstrap (`VERIFIED` over saved OOF `oof_predictions_pa.parquet`):**

| Model vs `E0_baseline_128_lgb` | $\Delta$ ROC-AUC Mean | 95% Customer Bootstrap CI (AUC) | $P(\Delta\text{AUC} > 0)$ | $\Delta$ PR-AUC Mean | 95% Customer Bootstrap CI (AP) | $P(\Delta\text{AP} > 0)$ |
|---|---:|---|---:|---:|---|---:|
| **`E5a_LGB` (`693` feats)** | `+0.002122` | `[-0.001729, +0.005997]` | `0.882` | **`+0.045516`** | **`[+0.029988, +0.062585]`** | **`1.000`** |
| `E6_XGB` (`693` feats) | `-0.003086` | `[-0.008165, +0.001693]` | `0.122` | `+0.015272` | `[-0.000994, +0.030747]` | `0.966` |
| `E7_CB` (`693` feats) | `+0.001116` | `[-0.003406, +0.005755]` | `0.692` | `+0.023222` | `[+0.007350, +0.038631]` | `0.998` |
| `E9b_TX` (Transformer) | `-0.001500` | `[-0.006383, +0.003163]` | `0.272` | `+0.022661` | `[+0.005380, +0.041348]` | `0.996` |
| `E10_Stack` (Exploratory) | `-0.000034` | `[-0.004290, +0.004427]` | `0.482` | **`+0.031190`** | **`[+0.016199, +0.046154]`** | **`1.000`** |

- **Empirical Takeaway:** ROC-AUC differences (`±0.002`) fall well inside bootstrap noise (`95% CI` straddles `0.0`), whereas **precision-recall uplift in `E5a_LGB` (`+0.0455 AP`, `CI [+0.0300, +0.0626]`) is decisive and statistically robust** at the `2.79%` production prevalence.
