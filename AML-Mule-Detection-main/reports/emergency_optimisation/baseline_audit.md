# FIH 2026 — D1 Mule Account Baseline Audit Report

## 1. Baseline Submission (#1) Provenance & Portal Scores

| Field | Value |
|---|---|
| Submission File | `submissions/fih26/portal_ready/1_mule_accounts_D1.csv.gz` |
| Source Candidate | `submissions/fih26/candidate/D1_mule_accounts_v2.csv` |
| SHA-256 | `64fb1ce25cd83c4a49360110f98910c4df1ad05c8a5792992f6e3314cfde21d4` |
| Training Script | `src/fih26_engine/models/train_track_a_d1.py` (`--stage full`) |
| Feature Matrix | `258` features (`255` base/graph/D3/D4/D2-raw + `3` fold-isolated Empirical-Bayes encodings) |
| Validation Split | 5-fold `StratifiedGroupKFold` grouped strictly by `identity_cluster_id` (`668,902` connected components, `max_folds = 1`) |
| Ensemble Architecture | Nested `prob_blend` across `lgb_extra` (~56%), `lgb_opt_pu` (~25%), `lgb_base` (~12%), `catboost` (~6%), `xgb_hist` (0.0% — broken) |

### Official Portal Metrics (`Public Window: 2025-10-01 to 2025-12-31`) vs. Local H3 OOF (`2025-04-01 to 2025-09-30`)

| Metric | Portal Public (`2025-Q4`) | Local H3 Full OOF | Local H3 Clean-Neg OOF (excl. PU alerts/liens) | Implied Public Ceiling (`prev ≈ 0.272%`) |
|---|---:|---:|---:|---:|
| **Average Precision** | **0.538** | 0.35377 | 0.64764 | 1.000 |
| **ROC-AUC** | **0.986** | 0.93671 | 0.93920 | 1.000 |
| **Precision @ Top 1%** | **0.240** | 0.17366 | 0.18163 | ~0.272 |
| **Recall @ Top 1%** | **0.883** | 0.67779 | 0.69501 | 1.000 |
| **Precision @ Top 0.5%** | — | 0.32715 | 0.34656 | ~0.544 |
| **Recall @ Top 0.5%** | — | 0.63844 | 0.66304 | 1.000 |
| **Best F1** | — | 0.50694 | 0.67957 | 1.000 |

## 2. Saved Artifacts & Reproducibility Audit
- **Verified intact:** `output/fih26/d1_track_a_h3_oof_scores.parquet` (`1,110,766` rows), `output/fih26/d1_track_a_h4_eval_scores.parquet` (`1,151,692` rows), `output/fih26/checkpoints_d1_full/fold_0..4.npz`, `output/fih26/d1_full_report.json`, and all cached feature Parquets under `features/fih26/`.
- **Exact OOF reproduction:** `H3 Full OOF AP = 0.35377`, `ROC-AUC = 0.93671` matches `d1_full_report.json` verbatim.
- **Resource & safety check:** Zero competing training processes running; `RTX 3050` (`4 GiB` VRAM) available; `31.7 GiB` disk free; `11/11` protected legacy MULE-X artifacts preserved untouched.

## 3. Root-Cause Findings Driving Emergency Optimisation
1. **Self-counting bug in `xbnk_prior_half_cluster_mules` on H4:** All `6,938` prior-flagged `H1–H3` mules were self-counted (`>= 1`) in `H4` (never self-counted in `H2/H3` training), pushing `1,051` prior-flagged mules (`469` in Top 0.5%) to the top despite median `H4` pass-through collapsing to `0.052–0.069` (vs. `0.309` for active `H4` mules).
2. **Broken 3rd tree family & subsampled 4th tree family:** `xgb_hist` (`XGBoost 1.7.6` `gpu_hist`) saturated (`mean = 0.0485`, `max = 1.000`, `AP = 0.103`) and got `0%` ensemble weight; `catboost` was fit on only `45%` of negatives (`~6%` weight).
3. **Untapped strictly causal prior-window label history (`< H_start`):**
   - `ph_alert_extcomp` (`14.39x` H3 mule lift), `ph_lien_cnt` (`11.31x` lift), `sib_max_prior_risk` (`3.39x` lift), `ph_alert_open` (`3.09x` lift), `ph_alert_pos` (`2.26x` lift), and `ph_alert_neg` (`0.59x` lift — confirmed hard negatives!).
4. **Untapped cached quarterly burst, D3 fraud-session, product-peer, and self-excluded 2-hop CSR signals:** Zero 445M-row rescans needed; all computed from already-cached Parquets in `< 3` minutes.
5. **Leakage guard on `S5`:** Direct `S5` account inclusion is excluded because `S5` ends at `2025-09-30` with a 3× selection skew.
