# MULE-X — Full Protocol A Post-Run Independent Technical Audit

- **Audit Date (Local):** `2026-12-03`
- **Audit Scope:** Strictly read-only technical audit of full-corpus Protocol A outputs (`output/research_v2/`, `features/v5_research/`, `models/research_v2/`). Zero models trained, zero matrices rebuilt, zero Optuna/Protocol B/test inference, `11/11` protected artifacts verified untouched.
- **Companion Deliverables:**
  - [STACKING_LEAKAGE_AUDIT.md](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/reports/STACKING_LEAKAGE_AUDIT.md)
  - [FEATURE_LINEAGE_AUDIT.md](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/reports/FEATURE_LINEAGE_AUDIT.md)
  - [METRIC_AND_THRESHOLD_AUDIT.md](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/reports/METRIC_AND_THRESHOLD_AUDIT.md)
  - [MODEL_SELECTION_RECOMMENDATION.md](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/reports/MODEL_SELECTION_RECOMMENDATION.md)

---

## Master Audit Matrix (Sections 1–10)

| Section | Audited Subject | Classification | Core Finding & Evidence |
|---|---|---|---|
| **1** | `E10` Stacking & Leakage Audit | **`PARTIALLY VERIFIED`** (`FAILED` on inner group-CV & 2-level nesting) | Base OOF (`E5a, E6, E7, E9a, E9b`) aligns on identical 5 canonical customer-grouped folds, and `E10` fits per fold on `tr_idx -> va_idx`. However: (a) `cv=3` is non-grouped (`GroupKFold(3)` sensitivity check gives `AUC 0.953103, AP 0.774175`); (b) outer early stopping used `va_idx`; (c) 2-level nested cross-fitting is absent; (d) `E11` rank averaging is transductive (`FAILED`). Classify `E10` as **exploratory**. |
| **2** | Feature-Count & Lineage Audit (`821 → 693`) | **`VERIFIED`** (`PARTIALLY VERIFIED` on `clean_128` 100% assumption) | Exact parity proven against `research_v2_bundle_pa.joblib["feature_cols"]`, schemas & manifest: **`125/128`** original + **`528`** new static (`mod_a..m,p`) + **`40`** `mod_n/o` = **`693`** retained (`3` zero-variance original features `f_clt_cash_fraction`, `f_loan_txn_fraction`, `f_pin_mismatch` + `12` new constant + `113` new collinear removed). |
| **3** | `E0` Historical Baseline Reconciliation | **`VERIFIED`** | Historical `0.95078 / 0.746302` (`model_registry.json`, `eval_v2`) was the **3-model ensemble** (`0.60 LGB + 0.35 XGB + 0.05 CB`), while `model_registry.json` explicitly lists standalone LightGBM = **`0.95274 / 0.74281`**, matching new `E0` (**`0.952743 / 0.742806 / F1@0.46 = 0.796280`**) across identical folds (`max_diff = 0.0` Gate 2 vs Stage C). |
| **4** | Threshold & Metric Methodology | **`VERIFIED`** (`FAILED` if `best_threshold` OOF F1 claimed unbiased) | `f1_fixed_050`, `f1_fixed_046`, and **`f1_fold_honest`** (`tr_idx`-tuned threshold applied to `va_idx`) have zero evaluation-set threshold leakage. Full-OOF `best_threshold` `f1` is strictly separated and flagged as an upper bound. |
| **5** | Calibration Audit | **`PARTIALLY VERIFIED`** (`FAILED` for uncalibrated `XGB`/`RankAvg`) | `E5a_LGB` (`ECE 0.002982`) & `E12` Isotonic (`ECE 0.000466`, outer fit/eval separated) are well calibrated. `E6_XGB` (`ECE 0.309438`, `mean=0.3307`) suffers `scale_pos_weight=10.0` log-odds shift + `aucpr` stopping; `E11` (`ECE 0.472084`) replaces probabilities with uniform ranks. |
| **6** | Feature Ablation Review | **`PARTIALLY VERIFIED`** | `E3` achieved peak `ROC-AUC = 0.957337` cleanly via recovered physics (`mod_d,i,j,k`). `E4a` achieved peak `PR-AUC = 0.791441` (`dAP=+0.0418`) & halved fold-AP std (`0.0459 -> 0.0291`). `E4b` (`+N/O`) lowered ranking slightly (`0.7895` AP) despite top-20 SHAP drivers (`mo_oof_composite_prior`, `mn_iforest_anomaly`); isolating `N` without `O` remains `UNVERIFIED`. |
| **7** | Label-Quality Review (`E5d`) | **`FAILED`** (for clean training); **`VERIFIED`** (as exploratory flag list) | `find_label_issues` ran over full `oof_e5` (`664` flagged), indirectly leaking `va_idx` labels into `tr_idx` sample weights; `754` post-cutoff positives downweighted (`0.20`) injects future flag metadata asymmetrically. Do NOT re-label or drop; keep `1,407` unique accounts as investigation candidates only. |
| **8** | Statistical Validity | **`FAILED`** (for `df=4` paired t-test); **`VERIFIED`** (for `B=500` customer bootstrap) | 5-fold `df=4` t-tests violate independence. `B=500` customer-cluster bootstrap (`95,820` groups) proves **decisive PR-AUC gain** for `E5a_LGB` (`+0.0455`, `95% CI [+0.0300, +0.0626]`, `P(>0)=1.000`), while ROC-AUC delta (`+0.0021`, `CI [-0.0017, +0.0060]`) straddles zero. |
| **9** | Temporal Localization Audit | **`VERIFIED` Proxy-Only** (`UNVERIFIED` true IoU) | `train_labels` has point `mule_flag_date` only (no interval GT). [adaptive_detector.py](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/temporal/adaptive_detector.py#L64-L103) `z >= 0.75` peak-expansion terminates on isolated 1-day bursts (`68.84%` `= 1.0d` across `1,929` accounts, `±7d` flag containment `0.0332` vs legacy `0.0752`). Zero true Temporal IoU claimed. |
| **10** | Protection & Regression Audit | **`VERIFIED`** | `11/11` protected SHA-256 hashes matched Gate 0; `0` test prediction files; `0` Phase 2D2 or frontend changes; `57/57` regression tests pass across `.venv-research` (`5`), `.venv-phase3` (`50`), and `.venv-phase2b` (`2`). |

---

## Required Pre-Next-Stage Remediation Checklist

Before launching **Protocol B** (`Stage B/C/D` under pre-alert censoring) or **Optuna**, address the following hygiene defects in `experiment_runner.py`:
1. Move `_prune_collinear_and_zero_var` strictly inside each outer fold (`tr_idx` only).
2. Replace `eval_set=[(X_va, y_va)]` outer early stopping with an inner customer-grouped validation slice inside `tr_idx`.
3. Implement 2-level nested `StratifiedGroupKFold(customer_id)` cross-fitting for `E10` stacking over **per-fold logit-calibrated base scores**, using `GroupKFold` for meta regularization CV.
4. Compute Cleanlab `find_label_issues` strictly on inner-OOF predictions within `tr_idx` (and remove post-cutoff future weighting in supervised training).
5. Replace global `.rank(pct=True)` in `E11` with training-fold empirical CDF mapping.
6. Keep temporal localization strictly labeled as `PROXY_ONLY` unless true interval ground truth is provided.

---

## Final Audit Verdict

**Decision: `B. Requires corrections before Protocol B.` (and `C. Requires additional validation before Optuna.`)**

- The **`397,874,967`-row feature extraction matrix (`full_candidate_matrix_pa.parquet`, `693` new features, `0` Inf/NaN/leakage cols) IS validated and sound (`VERIFIED`)**, delivering a statistically robust `+0.0455` PR-AUC uplift (`95%` customer-bootstrap `CI [+0.0300, +0.0626]`).
- However, the **evaluation & stacking harness (`experiment_runner.py`)** requires the nested cross-fitting, inner-split early stopping, fold-strict pruning, and label-weight isolation fixes itemized above **before** executing **Protocol B** or **Optuna HPO**.

Stopped here awaiting explicit authorization before making any code edits or starting Protocol B / Optuna.
