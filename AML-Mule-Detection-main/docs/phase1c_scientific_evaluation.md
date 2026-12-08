# MULE-X Phase 1C — Scientific Evaluation Readiness & Robustness Claim Review

**Document Scope:** Milestone M5 (Phase 1C Requirement R5)  
**Target System:** MULE-X Temporal Motif Engine & Frozen `v7_GBDT_Ensemble` Serving Baseline  
**Dataset Snapshot:** `RBIH_NFPC_PHASE_2_FROZEN_202611` (`2020-07-01T00:00:00Z` to `2025-06-30T23:59:59Z`)  
**Policy & Registry Baseline:** `configs/motif_rules_v1.yaml` (`v1.0.0`) & `models/model_registry.json` (`model_registry_v2.2_frozen_claims`)

---

## 1. Purpose, Scope & Frozen-Artifact Invariants

This document establishes the scientific evaluation design, leakage-control specification, five-level evidence separation framework, and structural-vs-ML robustness boundary review for Phase 1C of MULE-X.

### 1.1 Phase 1C Non-Modification Contract
Phase 1C is strictly a production engineering, reliability, traceability, and scientific readiness milestone. Accordingly:
- **Zero model retraining:** `models/lgb_models.pkl`, `models/xgb_models.pkl`, `models/cb_models.pkl`, `models/ensemble_weights.pkl`, `models/best_threshold.pkl`, and `models/score_transform.pkl` remain byte-identical.
- **Zero feature-matrix mutation:** `features/all_features_v4.parquet` (`160,153 × 148`) and `models/feature_cols.pkl` (`128` active columns) remain strictly unmodified.
- **Zero threshold retuning:** All temporal motif detection thresholds and episode grouping gap thresholds in `configs/motif_rules_v1.yaml` remain strictly frozen.
- **Zero serving regeneration:** `data/serving/account_dimension.parquet` and `data/serving/account_predictions.parquet` remain byte-identical.

### 1.2 Protected Baseline Checksums (All 11 Protected Artifacts + Frozen Motif Catalogue)

| Artifact Path | Role / Scope | Verified SHA-256 Digest |
|---|---|---|
| `configs/motif_rules_v1.yaml` | Frozen Temporal Motif & Episode Catalogue (`v1.0.0`, `6,165` B) | `2ee565a20638b52d8d66188eef6d94d901ac4c3bcd1479aea8f0093250ab2f17` |
| `models/lgb_models.pkl` | 5-Fold LightGBM Models (`w = 0.60`, `14,255,927` B) | `429b1435096d13c26290887e5e0dd85cdddd18f3d7ceb1fe3b183e199853d9d7` |
| `models/xgb_models.pkl` | 5-Fold XGBoost Models (`w = 0.35`, `3,383,153` B) | `fd8b94e7863047b3d178655e4a97cd08fb6d3de45413774378f5f806efbabfdf` |
| `models/cb_models.pkl` | 5-Fold CatBoost Models (`w = 0.05`, `1,980,852` B) | `46f00241ac150ce241f765f5525e432c2bba8e48bce2b256c73be793146f2c0a` |
| `models/feature_cols.pkl` | 128 Leakage-Free Active Feature Index (`2,571` B) | `27df7fea6a683207ab1761dc8f5cdcc6ddfe8bbfc92f902088828dd37eb7a7ad` |
| `models/ensemble_weights.pkl` | Locked Ensemble Weights `(0.60, 0.35, 0.05)` (`41` B) | `95d9696228e73fa627800356e402c4ca55dbf1a94cbccf6b6ebf32ebfa2e6eb0` |
| `models/best_threshold.pkl` | Optimal F1 Operating Threshold `0.46` (`21` B) | `eb8a9aef66bf386390319a2e158516fb14cfc0a32192a0cdc96a452e0b27d756` |
| `models/score_transform.pkl` | Power Calibration Transform `power_0.85` (`59` B) | `9441f2a419b3167e0d940bf01befb1238fbed6df086902c505a29a307e13c74b` |
| `models/model_registry.json` | Authoritative Metrics & Governance Boundaries (`5,962` B) | `27d48fcccb5ce49f9b64f1474605fae3d8092a3605b7fa88a0240346163972c0` |
| `data/serving/account_dimension.parquet` | Serving Account Dimension (`160,153` accounts, `11,396,480` B) | `3600027400b2791a84041ecf681d3b5a5fb8327e65d8be43d5e25bd2f751a419` |
| `data/serving/account_predictions.parquet` | Frozen Serving Predictions (`160,153` accounts, `1,967,043` B) | `fbc279167ebd32251e54272e57e0af543357a4a9f1d1244294bd92e6e4d7b61b` |
| `features/all_features_v4.parquet` | Frozen Feature Matrix (`160,153 × 148`, `54,213,935` B) | `4a4e9c9239cb64cd2c4505c6db375928a60c4b716b181a2762e91fe7734a0149` |

**Audit Transparency Note on `ORIGINAL_REQUEST.md` Transcription Typos:**
All 11 protected artifacts on disk match the authoritative pre-Phase-1C baseline (`models/model_registry.json`, `docs/final_scientific_validation_report.md`, `docs/model_registry_final.md`, `audit/independent_scientific_audit.md`) verbatim. For complete audit transparency, the initial `ORIGINAL_REQUEST.md` prompt text contained three 1–2 hex-character transcription typos relative to those true baseline digests (recorded in `ORIGINAL_REQUEST_SHA256_TYPOS` inside `scripts/phase1c_eval_diagnostics.py`):
- `models/xgb_models.pkl`: prompt-transcribed `d718` (1-based pos 18–19 / 0-based 17–18) vs. true verified baseline `d178` (`fd8b94e7863047b3d178655e4a97cd08fb6d3de45413774378f5f806efbabfdf`).
- `models/cb_models.pkl`: prompt-transcribed `e402c` (1-based pos 30 / 0-based 29) vs. true verified baseline `e432c` (`46f00241ac150ce241f765f5525e432c2bba8e48bce2b256c73be793146f2c0a`).
- `models/ensemble_weights.pkl`: prompt-transcribed `400c4` (1-based pos 28 / 0-based 27) vs. true verified baseline `402c4` (`95d9696228e73fa627800356e402c4ca55dbf1a94cbccf6b6ebf32ebfa2e6eb0`).

All invariants above are programmatically verified by `scripts/phase1c_eval_diagnostics.py` and `tests/test_phase1c_eval_readiness.py`.

---

## 2. Frozen Motif Catalogue (`v1.0.0`, `episode_v1.0`) & Rationale for Threshold Freeze

### 2.1 Catalogue Metadata & Invariants (`configs/motif_rules_v1.yaml:1-20`)
- **Catalogue Version:** `"1.0.0"` (`MULE-X Temporal Motif Catalogue v1`)
- **Dataset Observation Bounds:** `2020-07-01T00:00:00Z` to `2025-06-30T23:59:59Z` (pre-2020-07-01 silence is flagged as `left_censored=True` and never treated as observed dormancy).
- **Negative Posting Policy:** `"ISOLATE_FROM_GROSS_FLOWS"` (negative reversals/adjustments are isolated from gross inflow/outflow calculations).
- **System Counterparty Exclusion:** `["BANK_INTEREST"]`.
- **Supporting ID Bounds:** `max_supporting_transaction_ids = 25` per motif instance; `50` per episode (exact total counts are preserved via `total_supporting_events` / `unique_transaction_count` and `supporting_ids_truncated`).
- **Episode Grouping (`episode_v1.0`):** Consecutive non-overlapping windows of the same `motif_type` merge iff `(next_window_start - current_last_observed_at) <= max_gap_hours`:
  - **`72h` gap:** `FAN_IN`, `FAN_OUT`, `RAPID_INFLOW_OUTFLOW`, `BURST_ACTIVITY`
  - **`168h` gap:** `DORMANT_TO_ACTIVE`, `REPEATED_AMOUNT_PATTERN`

### 2.2 Frozen Six-Rule Specification (`configs/motif_rules_v1.yaml:22-146`)

| `rule_id` (`1.0.0`) | `motif_type` | Status | Window (h) | Min Events | Min Counterparties | Req. History (d) | Min Baseline Events | Amount & Behavioral Conditions | Episode Gap (h) |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| `MOTIF_FAN_IN_V1` | `FAN_IN` | `EXPERIMENTAL` | 24 | 5 | 5 | 7 | 5 | `positive_amount_only=True`, `min_transaction_amount_inr=1.0`, `min_window_total_inflow_inr=10000.0` | 72 |
| `MOTIF_FAN_OUT_V1` | `FAN_OUT` | `EXPERIMENTAL` | 24 | 5 | 5 | 7 | 5 | `positive_amount_only=True`, `min_transaction_amount_inr=1.0`, `min_window_total_outflow_inr=10000.0` | 72 |
| `MOTIF_RAPID_INFLOW_OUTFLOW_V1` | `RAPID_INFLOW_OUTFLOW` | `POLICY_ALIGNED` | 24 | 2 | 1 | 7 | 4 | `positive_amount_only=True`, `min_inflow_amount_inr=10000.0`, `min_outflow_to_inflow_ratio=0.75`, `max_outflow_to_inflow_ratio=1.50`, `require_outflow_after_inflow=True` | 72 |
| `MOTIF_BURST_ACTIVITY_V1` | `BURST_ACTIVITY` | `POLICY_ALIGNED` | 24 | 6 | — | 60 | 20 | `positive_amount_only=True`, `min_velocity_multiplier=3.0` | 72 |
| `MOTIF_DORMANT_TO_ACTIVE_V1` | `DORMANT_TO_ACTIVE` | `POLICY_ALIGNED` | 168 | 2 | — | 120 | 3 | `positive_amount_only=True`, `min_inactivity_gap_days=90` | 168 |
| `MOTIF_REPEATED_AMOUNT_V1` | `REPEATED_AMOUNT_PATTERN` | `EXPERIMENTAL` | 72 | 5 | — | 14 | 5 | `positive_amount_only=True`, `exact_round_decimals=2`, `min_transaction_amount_inr=500.0` | 168 |

### 2.3 Claim-Boundary Disclaimer (`src/schemas/motifs.py:19-22`, `src/services/motif_service.py:17,131,403`)
Every API and detector output carries the mandatory epistemic boundary (`CLAIM_BOUNDARY_DISCLAIMER` in `src/schemas/motifs.py:19-22`, wired into `MotifService` at `src/services/motif_service.py:17,131,403`):
> *"Temporal motifs are derived behavioural indicators, not proof of financial crime. Rule execution does not establish criminal intent or trace ownership of funds."*

Complementarily, `AccountMotifAnalysisResult.analysis_disclaimer` (`src/ml/motifs/contracts.py:170-174`) states at the core detector contract level that temporal motifs summarize observed transaction sequences and heuristic pattern matches as investigation-support signals only, do not prove criminal activity or end-to-end funds tracing, and do not trigger automated account actions.

### 2.4 Why Motif and Episode Thresholds Remain Strictly Frozen in Phase 1C
1. **Exposure bias on labelled data:** All `96,091` labelled accounts in `data/train_labels.parquet` have already been exposed to v1–v7 feature engineering and hyperparameter tuning (`docs/final_scientific_validation_report.md:83`), while `data/test_accounts.parquet` (`64,062` accounts) has no ground-truth labels.
2. **Preventing post-hoc threshold overfitting:** Tuning `24h`/`72h`/`168h` windows, minimum event/counterparty counts, or `72h`/`168h` episode gaps against the `96,091` historical labels without an untouched holdout would leak label distribution properties directly into heuristic rules and invalidate future nested cross-validation.
3. **Preserving baseline comparability:** Freezing `v1.0.0` and `episode_v1.0` preserves an unambiguous, policy-traceable reference definition (`configs/motif_rules_v1.yaml`) before any future Level 3 exploratory association check or Level 4 nested CV ablation.

---

## 3. Label Provenance & Explicit Zero-Untouched-Holdout Disclosure

### 3.1 Exact Dataset & Label Accounting

| Dataset Artifact | Rows | Unique `account_id` | `customer_id` Status | Positive (`is_mule=1`) | Prevalence | Schema & Key Provenance Facts |
|---|---:|---:|---|---:|---:|---|
| `data/train_labels.parquet` | 96,091 | 96,091 | N/A (not in schema; `0` nulls via linkage) | 2,683 | 2.792145% | Columns: `account_id`, `is_mule`, `mule_flag_date`, `alert_reason`, `flagged_by_branch`. |
| `data/evaluation/train_labels.parquet` | 96,091 | 96,091 | N/A (not in schema; `0` nulls via linkage) | 2,683 | 2.792145% | Exact DataFrame duplicate (`train_labels.equals(eval_train_labels) == True`). |
| `data/test_accounts.parquet` | 64,062 | 64,062 | N/A (not in schema; `0` nulls via linkage) | — (unlabelled) | — | Schema: `['account_id']` ONLY. No `is_mule` or alert metadata columns. |
| `data/customer_account_linkage.parquet` | 160,153 | 160,153 | `0` nulls (`159,416` unique) | — | — | Exact union: `96,091 + 64,062 = 160,153`; `train ∩ test = ∅`. |
| `data/serving/account_dimension.parquet` | 160,153 | 160,153 | `0` nulls (`159,416` unique) | — (absent) | — | `35` columns; `split`: `96,091` `train` / `64,062` `test`; zero label columns (`is_mule`, `mule_flag_date`, `alert_reason`, `flagged_by_branch` absent); carries serving UI fields (`freeze_date`, `unfreeze_date`, masked display columns). |
| `features/all_features_v4.parquet` | 160,153 | 160,153 | N/A (not in schema; `0` nulls via linkage) | — (absent) | — | `account_id` + `147` `f_*` columns (`128` active + `19` excluded); no `is_mule` or `customer_id`. |
| `data/serving/account_predictions.parquet` | 160,153 | 160,153 | N/A (not in schema; `0` nulls via linkage) | — | — | `8` columns (`model_version='v7_GBDT_Ensemble'`); `model_score` range `[0.021615, 0.983827]` (`0` nulls); `calibrated_probability` is 100% null (`Arrow null`); `risk_tier`: `LOW=154,772` (`96.64%`), `CRITICAL=3,165` (`1.98%`), `MEDIUM=1,249` (`0.78%`), `HIGH=967` (`0.60%`). |

### 3.2 Temporal & Metadata Audit of `train_labels.parquet`
- **`mule_flag_date` span (`2,683` non-null rows; `93,408` null for `is_mule=0`):** Spans `2015-09-05` to `2026-03-20`:
  - `46` flags before `2020-07-01` (pre-extract history start)
  - `1,883` flags within `2020-07-01..2025-06-30`
  - **`754` flags (`28.10%` of mules) strictly after `2025-06-30`** (post-observation cutoff)
- **`alert_reason`:** `2,438` non-null entries spanning `14` alert typologies (`93,653` nulls).
- **`flagged_by_branch`:** `2,683` non-null entries spanning `1,551` distinct branches (`93,408` nulls).

### 3.3 Mandatory Zero-Untouched-Holdout Disclosure
Per `docs/final_scientific_validation_report.md:77-96` and `models/model_registry.json:64`:
> **No genuinely untouched labelled holdout exists in this repository.** Every one of the `96,091` labelled accounts in `data/train_labels.parquet` (and its identical duplicate `data/evaluation/train_labels.parquet`) was exposed during earlier model iterations (v1–v7), feature engineering decisions, and hyperparameter tuning, while all `64,062` accounts in `data/test_accounts.parquet` are unlabelled. Consequently, **customer-grouped 5-fold cross-validation is strictly an INTERNAL validation scheme** and must NEVER be described or marketed as an untouched final holdout.

### 3.4 Legacy Metric Artifact Reconciliation (`output/metrics.json`)
`output/metrics.json` (20 lines) is preserved read-only as a legacy pre-Phase-1C artifact and reconciles with `models/model_registry.json` as follows:
- **Exact numeric matches:** `auc_roc = 0.95078`, `best_f1 = 0.79628` at `best_threshold = 0.46`, `ensemble_lgb = 0.6`, `ensemble_xgb = 0.35`, `ensemble_cb = 0.05`, `score_transform = "power(0.85)"`, `n_train = 96091`, `n_mule = 2683`, `n_features = 128`, and `validation_strategy = "StratifiedGroupKFold(n_splits=5, group=customer_id)"`.
- **Documented omissions in `output/metrics.json`:** `output/metrics.json:13-18` lists only the **4 freeze columns** (`f_account_frozen`, `f_ever_frozen`, `f_freeze_unfreeze`, `f_days_frozen`) in `leakage_features_excluded`, whereas `models/feature_cols.pkl` actually excludes **19** columns from `features/all_features_v4.parquet` (those 4 freeze columns plus 3 branch-hotspot and 12 `f_cp2_*` columns). Additionally, `output/metrics.json` omits Average Precision (`0.74630`), ECE (`0.00531`), and Brier score (`0.01002`), for which `models/model_registry.json:30-53` is authoritative.

---

## 4. Customer-Grouped Partitioning & Multi-Layer Leakage Controls

### 4.1 Customer-Group Cardinality & Cross-Split Bridge (`343` Shared Customers)
Joining `data/customer_account_linkage.parquet` (`160,153` accounts across `159,416` unique `customer_id`s: `158,679` single-account and `737` two-account customers) reveals:
- **Training cohort (`96,091` accounts):** `95,820` unique `customer_id`s (`95,549` 1-account + `271` 2-account = `542` multi-account rows). Crucially, **`17` of the `271` multi-account training customers carry mixed `is_mule` labels** (one `0`, one `1`), while `254` have both accounts labelled `0`.
- **Test cohort (`64,062` accounts):** `63,939` unique `customer_id`s (`63,816` 1-account + `123` 2-account).
- **Critical Cross-Split Overlap:** `95,820 + 63,939 - 159,416 = 343` **`customer_id`s appear in BOTH `train_labels` and `test_accounts`** (one account in train, one in test). Of those `343` training-side accounts, `13` are positive (`is_mule=1`, `3.79%` prevalence).
  - **Implication:** Even when RBIH Phase 3 ground-truth labels for `test_accounts` become available externally, those `343` bridged test accounts are **not customer-independent** of `train_labels` and must be explicitly stratified or excluded when claiming out-of-customer generalization.

### 4.2 Mandatory Customer-Grouped Splitting Protocol (`StratifiedGroupKFold`)
All internal cross-validation and any future ablation experiment MUST partition by `customer_id` using:
```python
StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
```
with `groups = customer_id`. Verified properties on `sklearn==1.1.3`:
- **Zero customer leakage:** `0` `customer_id` overlap between `train_idx` and `val_idx` across all 5 folds (`19,164` unique customers per validation fold; `19,228 / 19,212 / 19,212 / 19,215 / 19,224` accounts; `519 / 544 / 518 / 524 / 578` positives; `2.6962%–3.0067%` fold prevalence).
- **Determinism & `sklearn==1.1.3` preconditions:** Must verify `customer_id.isna().sum() == 0` (nulls raise `TypeError`), `n_unique_groups >= n_splits` (otherwise `sklearn==1.1.3` silently yields empty validation folds), `n_samples >= n_splits`, `shuffle=True` when `random_state` is set, and `100%` disjoint fold coverage.

### 4.3 Five-Layer Leakage Control Architecture

1. **Layer 1 — Strict Temporal Cutoff (`2025-06-30T23:59:59Z`):**
   - `src/ml/motifs/transaction_semantics.py` excludes every transaction with `ts_utc > 2025-06-30T23:59:59Z`.
   - Static feature extraction (`build_static_features`) uses `today = 2025-06-30`.
   - The `754` post-cutoff `mule_flag_date` entries (`> 2025-06-30`) must never trigger post-cutoff windowing or label-derived features.
2. **Layer 2 — Label-Table Metadata Exclusion:**
   - `mule_flag_date`, `alert_reason`, and `flagged_by_branch` exist solely in `train_labels.parquet` and are strictly prohibited from feature generation, motif extraction, and serving stores.
3. **Layer 3 — Feature-Matrix Exclusion (`19` Excluded Columns vs `128` Active Features):**
   - `features/all_features_v4.parquet` contains `148` columns (`account_id` + `147` `f_*` features), of which **`19` post-outcome/leaky columns are strictly excluded** from `models/feature_cols.pkl` (`128` `v4_128_leakage_free` features):
     - **4 post-flag freeze columns:** `f_account_frozen`, `f_ever_frozen`, `f_freeze_unfreeze`, `f_days_frozen`
     - **3 branch-hotspot leakage columns:** `f_branch_is_hotspot`, `f_account_at_flagged_branch`, `f_account_at_top5_hotspot`
     - **12 iterative/target-encoded counterparty columns (`f_cp2_*`):** `f_cp2_n_hot_cps`, `f_cp2_hot_cp_ratio`, `f_cp2_max_mule_score`, `f_cp2_mean_mule_score`, `f_cp2_top3_mule_score`, `f_cp2_mule_vol`, `f_cp2_mule_vol_ratio`, `f_cp2_log_mule_vol`, `f_cp2_weighted_mule_score`, `f_cp2_has_hot_cp`, `f_cp2_n_cps`, `f_cp2_avg_cp_mule_score`
   - **Legacy Provenance Caveat (`configs/feature_lineage_manifest_v1.json:44-49`):** Across the `128` active features, `103` are `SOURCE_REPRODUCIBLE`, **`21` are `ARTIFACT_ONLY`**, and **`4` are `UNKNOWN_PROVENANCE`** (missing generator scripts in repo). Inference imputes nulls in `f_dormant_months` (`3,350` nulls) and `f_bal_near_zero_v2` (`159,415` nulls) via `.fillna(0)`. Note also that `scripts/run_leakage_and_ablation_validation.py:162` lists `safe_exceptions = ["f_branch_mule_rate_v2", "f_branch_is_hotspot_v2"]`, neither of which appears in `all_features_v4.parquet` or `feature_cols.pkl` (`scripts/phase1c_eval_diagnostics.py` explicitly verifies `safe_exceptions_present == []`).
4. **Layer 4 — Additive Isolation & Boundary Controls of `motif_v1.0` (`src/ml/motifs/motif_features.py`):**
   - `extract_motif_summary_features` (`MOTIF_FEATURE_VERSION = "motif_v1.0"`) emits a standalone 16-key dictionary preserving `None` for `UNSUPPORTED` / `INSUFFICIENT_HISTORY` / `DISABLED` (distinct from `0` detections) and never writes to `all_features_v4.parquet` or `feature_cols.pkl`.
   - **Episode & left-censoring boundaries:** `motif_v1.0` windows and episodes depend solely on each account's own pre-`2025-06-30T23:59:59Z` transactions with `left_censored=True` guarding pre-`2020-07-01` silence; no cross-account label propagation occurs.
5. **Layer 5 — Zero Threshold Tuning, Within-Fold Nested CV Boundary & Authoritative Ranking Metric (`average_precision_score`):**
   - Never tune rule or model thresholds on all `96,091` accounts.
   - **Within-fold nested CV boundary:** In any future Level 4 evaluation, feature scaling, `power_0.85` score calibration, operating threshold selection ($\tau^*$), and any future counterparty or graph-neighbor aggregations must be fitted **strictly within each training fold (`tr_idx`)** — never across all `96,091` accounts or across `customer_id` boundaries.
   - Use **`sklearn.metrics.average_precision_score`** against the **`0.02792` prevalence baseline** (verified by target-permutation null AP `0.02848`, null ROC-AUC `0.50657`), NOT trapezoidal `auc(recall_arr, precision_arr)` (which produces the `0.51396 = (1 + 0.02792145)/2` constant-baseline artifact in `scripts/run_leakage_and_ablation_validation.py:66-67`).

---

## 5. Strict Separation of the Five Evaluation Levels

Phase 1C requires strict epistemic separation across five distinct evaluation levels so that rule correctness or historical correlation is never conflated with predictive or external generalization:

| Level | Evaluation Question | Permitted Data & Method | Allowed Claims | Prohibited Claims | Current Phase 1C Status |
|---|---|---|---|---|---|
| **Level 1: Rule Execution Correctness** | Does the motif/episode engine execute deterministically, respect cutoff/negative isolation, and handle partition faults? | Synthetic unit tests, DuckDB full-scan equivalence samples, corrupt-partition fault tests (`configs/motif_rules_v1.yaml`). | Deterministic windowing, `72h`/`168h` episode merging, cutoff enforcement (`2025-06-30T23:59:59Z`), lossless ledger traceability. | Does **NOT** prove policy adequacy, label correlation, predictive power, or real-world crime detection. | **VERIFIED** (Synthetic unit tests, 33+5 account DuckDB equivalence sample, and Phase 1C diagnostic checks; full-corpus batch scoring not executed). |
| **Level 2: AML Policy Consistency** | Do rule definitions align with documented banking typology policies? | Comparison of `configs/motif_rules_v1.yaml` against `configs/risk_policy.yaml` and domain typology definitions. | `RAPID_INFLOW_OUTFLOW` (`24h`, `0.75` drain), `BURST_ACTIVITY` (`3.0x`), and `DORMANT_TO_ACTIVE` (`90d`) align with `risk_policy.yaml` (`POLICY_ALIGNED`). `FAN_IN`, `FAN_OUT`, `REPEATED_AMOUNT_PATTERN` remain `EXPERIMENTAL`. *(Minor tier note: `risk_policy.yaml:9` `high=0.68` vs `model_registry.json:23` `HIGH=0.70`.)* | Does **NOT** replace compliance officer validation or prove operational productivity / time savings. | **PARTIAL** (Software-verified; double-blind external AML compliance officer study **PENDING**). |
| **Level 3: Retrospective Association with Historical Labels** | Are frozen `motif_v1.0` indicators statistically associated with historical `is_mule` labels? | Exploratory enrichment / odds-ratio / coverage check on `train_labels.parquet` (`96,091` accounts) with **zero threshold tuning**. | Descriptive retrospective enrichment on an exposed historical extract (must disclose zero untouched holdout). | Must **NEVER** optimize thresholds on `96,091` accounts, **NEVER** claim out-of-sample predictive lift, and **NEVER** promote rules to predictive status. | **NOT EXECUTED / EXPLORATORY ONLY** (if run later, strictly descriptive with zero-holdout disclosure). |
| **Level 4: Predictive Usefulness in Nested Customer-Grouped CV** | Do `motif_v1.0` features add incremental out-of-fold lift over `v4_128_leakage_free`? | Strictly nested `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42, groups=customer_id)` retraining/ablation comparing `128 v4` (pooled OOF AP `0.74630`, ROC-AUC `0.95078`; standalone LGB AP `0.74281`) vs `128 v4 + motif_v1.0`, evaluated via `average_precision_score`, ECE (`0.00531`), and Brier (`0.01002`). | Incremental internal CV discrimination/calibration lift under identical customer-grouped folds (must still disclose `21 ARTIFACT_ONLY + 4 UNKNOWN_PROVENANCE` legacy features and exposed 96,091 cohort). | Does **NOT** establish untouched holdout performance or post-July 2025 generalization. | **DEFERRED TO FUTURE MODELLING PHASE** (Prohibited in Phase 1C; `models/` stay frozen). |
| **Level 5: Independent External Validation** | Does the combined system generalize to unseen customers, future time periods, or another bank? | (a) Prospective post-`2025-06-30` transactions, (b) RBIH Phase 3 labelled `test_accounts` (controlling for/excluding the `343` shared `customer_id`s), or (c) an external core banking ledger. | True out-of-time / out-of-customer / cross-institution generalization. | Cannot be claimed from internal 5-fold CV, synthetic graph masking, or historical rule checks. | **UNVERIFIED / PENDING** (`models/model_registry.json:65`). |

---

## 6. Structural Network Stability vs. ML Model Robustness Claim Review

### 6.1 Exact Behavior of `SensitivityService` (`src/services/sensitivity.py`)
Inspection of `src/services/sensitivity.py` and `src/schemas/sensitivity.py` (exposed via `POST/GET /api/v1/accounts/{account_id}/sensitivity-runs` in `src/api/v1/accounts.py:98-134`) proves that the sensitivity module evaluates **only structural graph and heuristic sensitivity, NOT ML model robustness**:
1. **No ML feature re-extraction or model rescoring:** `SensitivityService.run_sensitivity_analysis` reads the precomputed serving score `baseline_risk = float(acc.get("model_score", 0.5))` (`sensitivity.py:80`) and loads up to `limit=2000` transactions (`sensitivity.py:81`). LightGBM, XGBoost, CatBoost, and `all_features_v4.parquet` builders are **never invoked** on masked DataFrames.
2. **Score invariance by construction:** Every `SensitivityScenarioResult` (`sensitivity.py:253, 258-259`) sets `model_score_invariant=True`, `simulated_risk_score=round(baseline_risk, 4)`, and `risk_score_delta=0.0`. Every `SensitivityRunResponse` (`src/services/sensitivity.py:294-295`, `src/schemas/sensitivity.py:115-147`) hardcodes `ml_model_rescored=False` and `evaluation_scope="STRUCTURAL_NETWORK_ONLY"`, alongside explicit schema disclosures `stability_scope_note`, `model_graph_dependency_verdict`, and `limitations_disclaimer`.
3. **Deterministic step-function heuristics (not empirical correlation or live ledger replay):**
   - `spearman_rank_correlation_est` (`sensitivity.py:267-275`) takes only three hardcoded values (`0.94`, `0.78`, `0.52`) based on `top_k_stability_score` (`>=0.70`, `>=0.40`, `<0.40`).
   - `evidence_assertions_{retained,dropped}` and `recommendations_{retained,altered}` (`sensitivity.py:207-227`) are hardcoded tuples `(4,0,2,0)`, `(3,1,1,1)`, `(2,2,1,1)` per stability bucket rather than live `EvidenceLedgerService` or `VerificationService` re-executions.
4. **Known Reporting & Uncertainty Bugs in Legacy Sensitivity Benchmarks:**
   - **Script enum mismatch (`scripts/run_multi_account_sensitivity.py:104`):** Checks `if reco_val == "ROBUST"`, whereas `RecommendationStability` (`src/schemas/sensitivity.py:20-23`) defines `"UNCHANGED"`, `"ATTENUATED"`, `"SENSITIVE_TO_MISSING_LINKS"`. That mismatch produced `0.0%` in every `Reco Stability %` cell of `docs/multi_account_sensitivity_report.md:48-67`.
   - **Naive i.i.d. SE underestimation (`src/services/sensitivity.py:34`):** `_compute_stats` computes `se = std / sqrt(len(arr))`, which understated 95% confidence interval widths by **`5.0x–5.8x`** under degree-biased masking when pooling 30 correlated seeds per account (`docs/final_scientific_validation_report.md:155-176`); multi-account inference requires account-clustered bootstrap.

### 6.2 Why the 20% Random Masking Cliff Is a Deterministic Threshold Artifact
In the 60,000-scenario benchmark (`docs/multi_account_sensitivity_report.md:61-62`, `docs/final_scientific_validation_report.md:162-163`), `RANDOM_EDGE_MASKING` rank stability drops sharply from **`92.0%`** (or `91.6%` in bootstrap table) at `10%` masking to **`0.5%`** (or `0.4%`) at `20%` masking — and identically from **`93.3%` to `0.0%`** on single account `ACCT_156301` (`docs/sensitivity_validation_report.md:49-50`).

The exact cause is the deterministic rule at `src/services/sensitivity.py:207`:
```python
if abs(degree_delta_pct) <= 15.0 and vol_retention >= 75.0:
    rank_stability = RankStabilityStatus.STABLE
```
At `masking_rate = 0.20`, `RANDOM_EDGE_MASKING` drops `int(round(len(distinct_cps) * 0.20))` counterparties, yielding `degree_delta_pct ≈ -20.0%` (`|-20.0%| > 15.0%`), which deterministically fails the `<= 15.0%` degree condition even though mean volume retention remains `80.2% >= 75.0%` (`docs/multi_account_sensitivity_report.md:62`, 30-seed pooled run; `80.4%` in the clustered-bootstrap summary at `docs/final_scientific_validation_report.md:163`). As locked in `models/model_registry.json:68`, this cliff is purely a step-function boundary artifact of `src/services/sensitivity.py` and does **not** represent ML model failure.

### 6.3 Why Synthetic Edge Masking Does NOT Estimate Real-World Missingness Probability
Controlled rates `{5%, 10%, 20%, 40%}` and uniform/biased counterparty deletion are **synthetic counterfactual stress parameters** (`docs/multi_account_sensitivity_report.md:24-25`). They cannot estimate real-world missingness probabilities caused by inter-bank switch blind spots (NPCI UPI / NEFT / IMPS off-us legs), unmapped CBS endpoints, or adversarial concealment.

### 6.4 Requirements for True ML Model-Score Robustness Testing (Future Work)
Demonstrating genuine ML model-score stability (not attempted in Phase 1C) would require:
1. Perturbing the underlying raw transaction and linkage extracts under explicit masking/lag/missing-partition regimes (enforcing the `2025-06-30T23:59:59Z` cutoff).
2. Recomputing all `128` active tabular features (`models/feature_cols.pkl`) from the perturbed extracts (resolving or isolating the `21 ARTIFACT_ONLY + 4 UNKNOWN_PROVENANCE` feature gap first).
3. Re-executing the frozen ensemble (`lgb_models.pkl`, `xgb_models.pkl`, `cb_models.pkl`, `ensemble_weights.pkl`, `score_transform.pkl`) on the recomputed feature matrix.
4. Measuring empirical score shift ($\Delta\hat{p}$), risk-tier migration rates, and customer-grouped OOF `average_precision_score` / calibration (ECE, Brier) degradation across perturbation regimes.
