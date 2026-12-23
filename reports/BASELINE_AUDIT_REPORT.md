# BASELINE AUDIT REPORT — FRBIH / MULE-X Backend Intelligence Expansion

**Generated:** `2026-12-02T14:38:17.085468+00:00`  
**Scope:** Gates 0, 1, and 2 (Existing Architecture Preservation, Full-Corpus Forensics, & Canonical `E0` Reproduction)

---

## 1. Existing Architecture & Historical Distinction
1. **Deprecated Legacy Path (`pipeline.py`, `train_model.py`, `make_submission.py`):** Uses non-grouped `StratifiedKFold`, retains post-outcome freeze features (`f_account_frozen`, `f_ever_frozen`, `f_freeze_unfreeze`, `f_days_frozen`) and global branch rates, plus test pseudo-labeling. Historical competition scores (`0.9819` public / `0.9813` private AUC) are explicitly separated from leak-free local validation.
2. **Active Clean Serving Baseline (`v7_GBDT_Ensemble`, `scripts/retrain_leakage_free_ensemble.py`):** Uses **`128` leakage-free features** (`models/feature_cols.pkl` out of `147` `f_*` columns in `features/all_features_v4.parquet`), grouped by `customer_id` via `StratifiedGroupKFold(n_splits=5, random_state=42)`.
3. **Conserved Phase 2D2 & Phase 3 Assets (Untouched):**
   - Pre-aggregated DuckDB graph index (`data/graph_v1/`): `5,608,271` edges across `160,153` accounts & `140,956` endpoints with verified identity separation (`CP_*` vs `ACCT_*`).
   - Full-corpus Temporal Transformer OOF (`output/temporal_transformer_oof_v1/`): aligned `96,091/96,091` accounts on identical folds (`canonical_fold_exact_match = True`).
   - Protected serving artifacts: **`11/11` SHA-256 baseline locked** in `output/research_v2/gate0_manifest.json`.

---

## 2. Full-Corpus Dataset Forensics (Gate 1 — Independently Verified)
- **Transactions (`396` parts):** `397,875,323` rows, `397,875,323` valid `^TXN_\d+$` IDs (`0`..`397875322`), `397,875,323` valid `^ACCT_\d+$` IDs, `null_amount = 0`, `1,960,227` negative postings, `4,855,825` `BANK_INTEREST` postings, `356` rows strictly `> 2025-06-30T23:59:59Z`.
- **Transactions Additional Sidecar (`311` parts):** `397,875,323` sidecar records (shares `transaction_id`, **NOT** a separate set of financial transactions; lacks `account_id`), `0` out-of-range GPS rows, `137,562,830` valid IPv4 rows.
- **Exact 1:1 Join Verification (`8 × 50M` Slices):** `slice_uniqueness_mismatches = 0`, `unmatched_join_rows = 0`, `exact_1_to_1_verified = True`.
- **Train vs. Test Temporal Coverage:** `[{"split": "test", "txns": 160066776, "min_ts": "2020-07-01 00:34:22", "max_ts": "2025-07-11T18:00:00", "post_cutoff_txns": 189}, {"split": "train", "txns": 237808547, "min_ts": "2020-07-01 06:57:26", "max_ts": "2025-07-12T18:00:00", "post_cutoff_txns": 167}]`

### Root Cause Confirmed in Legacy `all_features_v4.parquet` (`add_geo_features.py` Positional Bug)
Because `feature_builders/add_geo_features.py` joined `311` additional files (`~1.4M` rows/part) to `396` core files (`~1.0M` rows/part) by file index instead of `transaction_id`, legacy geo/balance signals collapsed:
```json
{
  "f_bal_near_zero_v2": {
    "non_null": 738,
    "non_zero": 696
  },
  "f_geo_unique_locs": {
    "non_null": 160153,
    "non_zero": 738
  },
  "f_bal_range": {
    "non_null": 160153,
    "non_zero": 738
  },
  "f_ip_per_txn": {
    "non_null": 160153,
    "non_zero": 738
  }
}
```

---

## 3. Canonical Baseline Reproduction (`E0` vs. Conserved Assets)

| Benchmark (All on Identical 5 Customer-Grouped Folds, `N = 96,091`, `2,683` Mules = `2.7921%`) | ROC-AUC | PR-AUC (AP) | F1 / Th | Brier / ECE-10 | Status |
|---|---:|---:|---:|---:|---|
| **`E0` Reproduced Clean LightGBM (`128` cols)** | `0.952743` | `0.742806` | `0.79628` `@ 0.46` | `0.010017` / `0.005308` | Reproduced in `101.76s` |
| **Frozen 3-Model Serving GBDT OOF (`v7`)** | `0.950779` | `0.746302` | — | — | Conserved Read-Only |
| **Phase 2D2 Temporal Transformer (Raw / Platt)** | `0.951398` | `0.765911` / `0.765787` | — | — | Conserved Read-Only |
| **Conserved Phase 3 Meta-Fusion (`GBDT + Transformer`)** | `0.952814` | `0.762559` | — | — | Conserved Read-Only |

### Observed Host Resource Telemetry
- Start Free Disk / RSS: `21.798 GiB` / `0.5 GiB`
- End Free Disk / RSS: `21.751 GiB` / `0.983 GiB`
