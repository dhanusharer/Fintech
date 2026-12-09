# MULE-X — Protocol B Leakage, Provenance & Completion Gate Audit

> [!NOTE]
> **Audit Verdict: PASS (All Temporal, Customer-Grouping, Feature-Provenance, Nested Validation, and Protected-Artifact Gates Verified).**

---

## 1. Temporal Boundary & Cutoff Provenance (`pb_index_cutoffs.parquet`, `edges_pb.parquet`)

- **Strict Inequality Enforced (`transaction_timestamp < eff_txn_cutoff`):** Direct verification on the full `3,245,437`-edge Protocol B bipartite graph (`features/v5_research/protocol_b/graph/edges_pb.parquet`) across `95,876` accounts and `125,116` counterparties confirms `max(txn_timestamp - eff_txn_cutoff) = -1.0` seconds (`strict_lt_enforced = true`, zero equal-timestamp or post-cutoff transactions).
- **Obs-Horizon Clipping for Post-Extract Alerts:** Positives flagged after `2025-06-30 23:59:59` (`obs_ref_cutoff = min(flag_dt, 2025-06-30 23:59:59)`) cannot accumulate artificial dormancy gaps against an empty post-extract transaction window.
- **No Target (`mule_flag_date`) Leakage:** `mule_flag_date` is never emitted as a model feature; `horizon_days` uses `obs_ref_cutoff` matched across positives and vintage-stratified negative controls.
- **Zero Test-Account Contamination:** Overlap between the `95,876` eligible Protocol B rows and `data/test_accounts.parquet` is **`0`**. Full-history artifacts (`features/all_features_v4.parquet`, `data/graph_v1/`) were never read.

---

## 2. Static Metadata As-Of Audit (`pb_as_of_metadata_audit.json`)

Post-cutoff overwrite inspection across raw master tables directly motivated explicit exclusion of **all post-outcome/end-of-extract snapshot fields**:

| Field Audited | Non-Null (`96,091`) | After PB Cutoff (All `96,091`) | After PB Cutoff (`95,876` Elig) | Elig Pos / Neg Split | Governance Decision |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `account_opening_date` | `96,091` | `154` | **`0`** | `0` / `0` | **SAFE (Included)**: `154` accounts opened after flag excluded via `POS_OPEN_AFTER_FLAG_DATE`. |
| `relationship_start_date` | `96,091` | `1,304` | `1,278` | `52` / `1,226` | **CLAMPED**: Clamped to `<= obs_ref_cutoff` (`LEAST(rel_dt, open_dt)` logic) for `ml_cust_rel_days`. |
| `last_kyc_date` / `kyc_compliant` | `96,091` | `10,477` | `10,303` | `693` / `9,610` | **EXCLUDED**: Overwritten post-cutoff without changelog (`41.8%` pos vs `13.7%` neg asymmetry). |
| `last_mobile_update_date` | `14,639` | `4,748` | `4,713` | `139` / `4,574` | **EXCLUDED**: Single latest overwrite date leaks post-cutoff update propensity even if masked. |
| `freeze_date` / `unfreeze_date` | `7,921` / `2,463` | `1,053` / `377` | `930` / `349` | `389` / `541` (`117` / `232`) | **EXCLUDED**: Post-outcome enforcement actions (`account_status` also excluded: `49.1%` pos vs `4.5%` neg frozen). |
| `address_last_update_date` | `96,091` | `4,098` | `4,037` | `112` / `3,925` | **EXCLUDED**: Overwritten post-cutoff without change log. |
| `passbook_last_update_date` | `67,044` | `6,268` | `6,193` | `149` / `6,044` | **EXCLUDED**: Overwritten post-cutoff without change log. |
| `accounts.*_avg_balance` (4 cols) | — | — | — | — | **EXCLUDED**: Replaced by strict pre-cutoff `Module K` `balance_after_transaction` trajectory (`ts < eff_txn_cutoff`). |
| Forbidden PII / Demographics | — | — | — | — | **EXCLUDED**: `nri_flag`, `gender`, `date_of_birth`, `name`, `phone_number`, `address`. |

Matrix verification (`pb_feature_verification.json`): **`forbidden_cols_found = []`** across all `636` candidate columns and all `636` entries of `pb_feature_manifest.csv`.

---

## 3. Nested Validation, Group Isolation & R2 Thresholding Audit

Inspection of `src/research_engine/protocol_b/pb_nested_runner.py` and `pb_experiment_manifest.json` verifies strict isolation across all 5 outer folds:

1. **Zero Customer Cross-Fold Overlap:** `(oof.groupby("customer_id")["fold_id"].nunique() > 1).sum() == 0` across all `95,876` rows (`pb_outer_oof_predictions.parquet` shape `(95876, 17)`, `0` nulls, `0` duplicates).
2. **Outer-Fold Module N & Module O Isolation:** `build_fold_no_split` operates strictly inside `tr_m` (both for outer `tr_m -> va_m` and inside each of the `4` inner cross-fitting splits `itr -> iva`) using ONLY `edges_pb.parquet` (`va_labels_accessed: false`, `customer_group_overlap: 0` across all 5 folds).
3. **Fold-Strict Pruning (`tr_m` only):** Constant (`13` per fold) and collinear (`r > 0.992`: `63..68` per fold) drops are fit solely on `tr_m`, yielding `[595, 596, 600, 595, 596]` kept features (with `E0` `84` baseline features protected).
4. **Cleanlab Weighting (`E5d`) Isolation:** Cleanlab `find_label_issues` consumes strictly inner 4-fold OOF predictions `in_oof_lgb` inside `tr_m` (and doubly-nested inner Cleanlab inside each `itr -> iva` split via `compute_inner_cleanlab_lgb_prediction`), flagging `[637, 588, 613, 618, 596]` rows across folds `1..5` (`va_labels_touched: false`, `post_cutoff_weighting_applied: false`).
5. **Stacking (`E10`) & Calibration (`E12`, `E12b`) Isolation:** `LogisticRegressionCV(cv=StratifiedGroupKFold(3))` trains strictly on inner-OOF logits inside `tr_m`; Platt scaling (`E12b`) fits on 3-fold `in_meta_oof`; Isotonic scaling (`E12`) fits on `in_oof_lgb`.
6. **R2 Strict Inner-OOF Thresholding on ALL 13 Models:** `best_f1_over_grid(y[tr_m], tr_inner_oofs[k][f_id])` selects each fold's threshold strictly from held-in `tr_inner_oofs[k]` (`va_m` probabilities and labels never enter threshold selection; `p[tr_m]` is never touched). Aggregate `cm_fh` and `cm_050` sums match `95,876` across every experiment in `pb_fold_metrics.csv` (`65` rows = `13 models x 5 folds`).
7. **Frozen Transformer Boundary:** `optuna_enabled: false`, `test_predictions_generated: false`, `frozen_transformer_retrained: false`; `E10b` excluded.

---

## 4. Verification Suite & Artifact Protection Parity (Post-Completion Gate)

| Check Scope | Command / Environment | Exact Result |
| :--- | :--- | :--- |
| **11 Protected Serving Artifacts (`SHA-256`)** | `.venv-phase3` `scripts/phase1c_eval_diagnostics.py --skip-data` | **`PASS`** (`verified_count: 11 / 11`, `zero_untouched_holdout_disclosed: true`, `pii_exposed: false`) |
| **Research & Isolation Test Suite** | `.venv-research` `pytest tests/research_engine` | **`18 passed`** (`0 failed`, `0 skipped` — includes `test_r3_protocol_b_isolation.py`, `test_r2_threshold_remediation.py`, `test_r0_nested_leakage.py`) |
| **Offline Phase 3 Production Suite** | `.venv-phase3` `pytest` across 14 Phase 3/Core suites | **`70 passed`** (`0 failed`, `0 skipped`) |
| **Phase 2B Transformer Diagnostics** | `.venv-phase2b` `pytest tests/test_phase2c_transformer_diagnostics.py` | **`2 passed`** (`0 failed`, `0 skipped`) |
| **Prior R1 & R2 Research Checkpoints** | File preservation check | **Intact** (`full_protocol_a/aggregate_metrics.json`, `threshold_remediation_v1/corrected_aggregate_metrics.json`, checkpoints unchanged) |
