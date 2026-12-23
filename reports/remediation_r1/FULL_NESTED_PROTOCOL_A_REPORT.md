# MULE-X — R1: Full-Corpus Strictly Nested Protocol A Report

**Stage:** R1 — Full-Corpus Strictly Nested Protocol A Validation (`96,091` training accounts, zero test-account prediction)  
**Timestamp (UTC):** `2026-12-03T09:45:37.604658+00:00`  
**Execution Runner:** [`full_r1_runner.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/full_r1_runner.py)  
**Preflight Script:** [`preflight_r1.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/preflight_r1.py)  
**Artifact Output Root:** `output/research_v3_nested/full_protocol_a/` | `models/research_v3_nested/full_protocol_a/`  

---

## 1. Executive Summary

Stage R1 evaluated the complete strictly nested Protocol A research pipeline across all **`96,091` training accounts** (`2,683` positives = **`2.7921%`** true corpus prevalence, `93,408` negatives, `95,820` customer clusters) using **2-level nested `StratifiedGroupKFold` (`customer_id`)**: 5 outer folds × 4 inner folds (`inner4`), plus `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)` for meta-learner regularization selection (`C`).

Key verified outcomes:
1. **Strict Scope Compliance:** `optuna_enabled=false`, `protocol_b_enabled=false`, `test_predictions_generated=false`, `post_cutoff_weighting_applied=false`. All **11 protected artifacts** retained byte-exact SHA-256 parity with Gate 0 (`11/11` verified pre-run and post-run).
2. **Elimination of Outer-Fold Leakage & R0 Pilot Oversampling Inflation:** Moving from the `5,000`-account R0 pilot (`13.00%` positive prevalence) and leaked Protocol A v2 to unresampled full-corpus strict nesting (`2.7921%`) produced unbiased generalization estimates:
   - **`E0_nested_128_lgb` (Baseline, 128 cols):** `ROC-AUC = 0.950893`, `PR-AUC = 0.732204`, `Brier = 0.010162`, `ECE = 0.006130`, `F1_FH = 0.792352` (`F1_050 = 0.791232`).
   - **Inner-ES Impact on `E6_nested_pruned_xgb`:** Removing outer `va` early-stopping leakage and fitting ES strictly inside outer `tr_m` trimmed XGBoost to `54–99` trees (instead of 300), delivering the **highest single-model PR-AUC (`0.783941`)**, `+0.051737` PR-AUC over `E0`, and reducing ECE to `0.046954`.
   - **`E5d_nested_cleanlab_lgb` (Strict `tr_m`-Only Cleanlab):** Achieved the **highest ROC-AUC (`0.955908`, `dAUC = +0.004882`, 95% CI `[+0.000460, +0.009471]`)**, strong `PR-AUC = 0.779407` (`dAP = +0.046931`, 95% CI `[+0.031916, +0.062404]`), and highest strictly nested tabular `F1_FH = 0.860098` (`P = 0.838048`, `R = 0.883340`).
   - **`E10_nested_tabular_stack` & `E12` Calibration:** `E10` reached `F1_FH = 0.857917`, `Brier = 0.007265`, `ECE = 0.001786`; `E12_isotonic_nested_lgb` reduced calibration error to **`ECE = 0.000685`** (`8.9x` below `E0`); exploratory `E10b_nested_plus_conserved_tx` (+ conserved Phase 2D2 Transformer reference) reached `F1_FH = 0.866426` (`Brier = 0.007031`).
3. **`E11` Rank Averaging Formally Excluded:** Consistent with Remediation R0, transductive cohort-dependent rank averaging (`E11`) is excluded from standard deployment comparisons (`EXCLUDED_FROM_STANDARD_DEPLOYMENT_COMPARISON_DUE_TO_TRANSDUCTIVE_COHORT_DEPENDENCE`).

---

## 2. Preflight & Split Integrity

Preflight checks recorded in [`preflight_r1.json`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/full_protocol_a/preflight_r1.json) passed (`"preflight_status": "PASS"`):

| Verification Item | Verified Result |
|---|---|
| Full candidate matrix & v4 rows | `160,153` accounts (`653` feature cols in `full_candidate_matrix_pa.parquet`) |
| Training / Test split | `96,091` train (`2,683` pos / `93,408` neg = `2.7921%`) / `64,062` test |
| Customer-group leakage (`customer_id`) | `0` cross-fold customer leaks |
| Train/Test account overlap | `0` overlapping `account_id` values |
| Conserved Transformer OOF provenance | Exact `fold_id` and label alignment (`True`) |
| Inner `GroupKFold(3)` replacement | Replaced with `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)` |

### Outer & Inner Fold Positive Counts (`preflight_r1.json` & `fold_metrics.csv`)

| Outer Fold | `tr_n` | `tr_pos` (`tr_prev%`) | `va_n` | `va_pos` (`va_prev%`) | `inner4` `va_pos` range | `inner3` meta `va_pos` range | Cross-group Overlap |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 76,863 | 2,164 (`2.8154%`) | 19,228 | 519 (`2.6992%`) | Verified stratified | Verified stratified | `0` |
| 2 | 76,879 | 2,139 (`2.7823%`) | 19,212 | 544 (`2.8316%`) | Verified stratified | Verified stratified | `0` |
| 3 | 76,879 | 2,165 (`2.8161%`) | 19,212 | 518 (`2.6962%`) | Verified stratified | Verified stratified | `0` |
| 4 | 76,876 | 2,159 (`2.8084%`) | 19,215 | 524 (`2.7270%`) | Verified stratified | 717–725 (`2.7971%–2.8308%`) | `0` |
| 5 | 76,867 | 2,105 (`2.7385%`) | 19,224 | 578 (`3.0067%`) | 498–550 (`2.5900%–2.8622%`) | 688–709 (`2.6854%–2.7674%`) | `0` |

---

## 3. Nesting & Leakage-Elimination Guarantees

Every outer validation fold `va_m` remained strictly isolated throughout feature engineering, pruning, Cleanlab weighting, early stopping, stacking, calibration, and threshold optimization:

1. **Module N (25 cols) & Module O (15 cols):** Built strictly inside `tr_m` (`build_fold_no_split`, 4 inner splits for `tr_m` OOF values, full `tr_m` fit projected onto `va_m`; and rebuilt cleanly inside each inner split `itr -> iva` during Stage E inner cross-fitting). `va_labels_accessed = false` and `customer_group_overlap = 0` logged for all 5 folds.
2. **Pruning (`fold_strict_prune`, `corr_threshold=0.992`):** Fitted solely on `tr_m` (removing `15` constant cols and `110–121` collinear cols per fold while preserving `clean_128`), yielding `[686, 685, 696, 685, 695]` kept features per fold out of `821`. Repeated independently inside each `itr -> iva` inner split.
3. **Inner-Fold Early Stopping:** All GBDTs (`E0`, `E3`, `E4a`, `E4a+N`, `E4b`, `E5a`, `E5d`, `E6`, `E7`) select optimal trees on grouped validation sub-splits within `tr_m` (`g_tr`), never inspecting `va_m`.
   - Observed R1 best iterations across folds `[1..5]`:
     - `E0`: `[223, 190, 220, 145, 147]`
     - `E5a`: `[91, 99, 103, 88, 95]`
     - `E5d`: `[108, 100, 105, 107, 100]`
     - `E6`: `[77, 70, 54, 99, 98]`
     - `E7`: `[66, 40, 43, 40, 55]`
4. **Cleanlab (`E5d`):** `find_label_issues` runs exclusively on `(y_tr, in_oof_lgb)` from the 4 inner splits (`0.35` weight on flagged `tr_m` rows only; `0` post-cutoff adjustments; `va_m` never touched). Flagged `tr_m` counts by fold: `546 (215 pos / 331 neg)`, `491 (196/295)`, `516 (211/305)`, `529 (211/318)`, `519 (207/312)`.
5. **Fold-Honest Thresholds vs. Biased Upper Bound:** `f1_fold_honest` selects each fold's decision threshold purely from `tr_m`-side OOF predictions (never from `va_m`). `f1_oof_tuned_BIASED_UPPER_BOUND` is reported separately as non-honest reference.

---

## 4. Resource Telemetry & Verification Gates

From [`resource_telemetry.json`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/full_protocol_a/resource_telemetry.json):
- **Total Wall-Clock Runtime:** `9,921.37 s` (~`2 h 45 m 21 s`)
  - Per outer fold durations: `[1637.25, 1974.90, 1844.36, 1875.06, 1884.65]` s
- **Peak Python RSS:** `2.416 GiB` (well within host RAM `15.823 GiB`)
- **Minimum Free Disk:** `9.821 GiB` (above the `8.0 GiB` abort reserve)
- **DuckDB Limit:** `3500MB`
- **Checkpoint Footprint:** `28.75 MB` (`fold_1..5.npz` & `fold_1..5_meta.json`)

### Post-Run Automated Tests & Verification
- **Research & Adversarial Leakage Suite (`pytest tests/research_engine`):** `12 passed` (`5` research engine tests + `7` R0 adversarial leakage tests).
- **Phase 3 Core & Offline Regression Suites (`.venv-phase3`):** `50 passed` across model registry, Phase 1C readiness, Phase 2C eval/GBDT OOF, Phase 3 sensitivity/monitoring, temporal motifs, and decision replay.
- **Phase 2B Transformer Diagnostics (`.venv-phase2b`):** `2 passed`.
- **OOF Output Schema Verification (`outer_oof_predictions.parquet`):** `96,091` rows, `account_id` unique (`True`), test overlap (`0`), cross-fold customer leaks (`0`), nulls (`0`).

---

## 5. Companion Reports in `reports/remediation_r1/`

- [`FULL_MODEL_COMPARISON.md`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/reports/remediation_r1/FULL_MODEL_COMPARISON.md)
- [`FULL_FEATURE_ABLATION.md`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/reports/remediation_r1/FULL_FEATURE_ABLATION.md)
- [`FULL_CALIBRATION_REPORT.md`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/reports/remediation_r1/FULL_CALIBRATION_REPORT.md)
- [`FULL_STATISTICAL_UNCERTAINTY.md`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/reports/remediation_r1/FULL_STATISTICAL_UNCERTAINTY.md)
- [`FULL_STACKING_VALIDATION.md`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/reports/remediation_r1/FULL_STACKING_VALIDATION.md)
- [`PROTECTED_ARTIFACT_INTEGRITY.md`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/reports/remediation_r1/PROTECTED_ARTIFACT_INTEGRITY.md)
