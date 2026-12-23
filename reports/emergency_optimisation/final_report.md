# FIH 2026 — D1 Mule Account Emergency Optimisation Final Report

## 1. Executive Summary
- **Execution window:** `07:57 IST – 09:26 IST` (`89` minutes total, delivered ahead of the `09:30 IST` submission deadline).
- **Selected Candidate:** `HYBRID_S1_S2meta_30 + prior_flagged_parity_guard` (`70%` nested Stage-1 + Sub #1 probability blend + `30%` strictly leak-free Stage-2 collective graph Meta-LGB stacker, with train-serve parity guard on the `6,938` already-flagged `H1–H3` accounts).
- **Candidate File:** `submissions/emergency_optimisation/1_mule_accounts_D1_improved.csv.gz` (`12.23 MB`, `1,151,692` rows).
- **SHA-256:** `763cda27f5406dfe552ca0d3b116022046a91b6c1e76e94f91509ce525b20cea`.
- **Headline OOF Gains (`H3` full 1,110,766 accounts, 5-fold identity-grouped CV):**
  - **Full H3 AP:** `0.35377` -> **`0.36868`** (`+0.01491`, **+4.2%**), beating Submission `#1` on **5/5 folds** and **5/5 banks**.
  - **Clean-Neg H3 AP (Portal clean-truth mirror):** `0.64764` -> **`0.68460`** (`+0.03696`, **+5.7%**).
  - **ROC-AUC:** `0.93671` -> **`0.94495`** (`+0.00824`; Clean-Neg `0.93920 -> 0.94773`).
  - **Precision @ Top 1%:** `0.17366` -> **`0.17897`** (`+0.00531`; Clean-Neg `0.18163 -> 0.18696`).
  - **Recall @ Top 1%:** `0.67779` -> **`0.69852`** (`+2.07%`; Clean-Neg `0.69501 -> 0.71539`).
  - **Precision @ Top 0.5% / Recall @ Top 0.5%:** `0.32715 -> 0.34030` (`+0.01315`) / `0.63844 -> 0.66409` (`+2.57%`).
  - **Best F1:** `0.51006` -> **`0.51827`** (`+0.00821`; Clean-Neg **`0.71038 -> 0.74694`**, **+3.66%**).

---

## 2. What Was Reused vs. What Was Changed

### Reused (Zero Redundant 445M-Row Rescans)
- Cached feature Parquets under `features/fih26/` (`txn_halfblocks_d1_full`, `txn_quarterly_d1_full`, `csr_graph_halfblocks`, `unmasked_payee_halfblocks`, `d3_telemetry_halfblocks`, `d4_context_halfblocks`, `d2_raw_deltas_halfblocks`, `static_account_customer_features`, `identity_device_graph_features`, `account_master_folds`).
- Cached Track-C OOF & eval session scores (`output/fih26/d3_track_c_{oof,eval}_session_scores.parquet`).
- Exact same 5-fold `identity_cluster_id` split (`668,902` connected components, `max_folds = 1`) and Submission `#1` OOF/eval predictions (`d1_track_a_h3_oof_scores.parquet`, `1_mule_accounts_D1.csv`).

### Added & Fixed (Isolated Under `src/fih26_engine/emergency_opt/` & `features/fih26/emergency_opt/`)
1. **73 New Leakage-Safe Features (`258 -> 331` total features):**
   - **Strictly causal prior label history (`date < H_start`, `<= 2025-09-30` for H4):** prior alerts (`ph_alert_extcomp` `14.39x` H3 lift, `ph_alert_open` `3.09x`, `ph_alert_pos` `2.26x`, bank-cleared `ph_alert_neg` `0.59x` hard-negative detector), prior liens (`ph_lien_cnt` `11.31x` lift), prior complaints, and recency (`ph_alert_days_since`).
   - **Peak-quarter & single-quarter burst features** from the 40 already-cached quarterly Parquets (`q1..q8`): `q_max_maxday_pt`, `q_cr_asym`, `q_max_rapid1h` (`3.06x` lift), `q_max_pt_ratio`, `q_dr_amt_logratio`, `q_ucr_logratio`.
   - **Self-excluded identity-cluster sibling features** (`sib_max_prior_risk` `3.39x` lift, `sib_max_pt`, `sib_max_rapid1h`, `sib_max_log_turn`).
   - **Within-`(bank_id, product_family)` peer deviations & income-ratio legitimacy signals:** `turn_to_declared_inc_log` (#5 feature overall in CatBoost!), `pf_peer_*`, `legit_merch_pos_share`, plus domain Top-1% interactions.
   - **Cross-track OOF/Eval `D3` Track-C fraud session risk** (`d3_s_fraud_max/sum/mean/cnt50`).
   - **Exact self-excluded 2-hop CSR Graph v2** (`A_pay` & `A_dev` MEAN + MAX over pass-through, rapid-1h, max-day-pt, prior risk, and D3 session risk).
2. **Train-Serve Parity Fixes (No Hard Exclusion Rules):**
   - Fixed self-counting bug in `xbnk_prior_half_cluster_mules` on `H4` (where all `6,938` prior-flagged mules had self-counted `>= 1`).
   - Applied conservative parity guard (`np.minimum(s_new, s_sub1)`) on the `6,938` already-flagged `H1–H3` accounts so pre-flag `ph_*` history cannot falsely boost inactive prior mules into the Top 1%: reduced inactive `H1/H2/H3` prior mules in Top 1% from `1,051` (Sub #1) / `1,720` (raw `ph_*`) down to `697` (while raising their active `pt_ratio > 0.15` share from `22.0%` -> `40.8%` and freeing `+354` Top-1% slots for fresh `H4` mules!).
3. **4 Diverse 5-Fold Models + Stage-2 Collective Graph Stacking (`25` model fits + `10` Stage-2 meta fits):**
   - `cb_gpu_d6` (5 folds, RTX 3050 GPU, `456s`, `H3 AP = 0.33853`)
   - `cb_gpu_d8` (5 folds, RTX 3050 GPU, `407s`, `H3 AP = 0.33701`)
   - `lgb_et_pu2` (5 folds, ExtraTrees-95, refined PU + hard-negative `1.25` weights, `627s`, `H3 AUC = 0.94303`, `Clean AP = 0.66457`)
   - `lgb_et_143_origpu` (5 folds, ExtraTrees-143, `786s`, **`H3 AP = 0.35447`, `ROC-AUC = 0.94299`, `Clean AP = 0.68435`** — single model beat Submission `#1`'s entire 5-model ensemble!)
   - **Stage-2 Collective Graph Stacking (`320s`):** strictly fold-isolated 2-hop `A_pay` (`19.2M/21.2M` edges), `A_dev`, and `identity_cluster_id` propagation of fold-`f` Stage-1 scores (`S2_logit_graph_stack` `Clean AP = 0.68767`, `HYBRID_S1_S2meta_30` `Full AP = 0.36868` & `ROC-AUC = 0.94495`).

---

## 3. Baseline vs. Best Candidate Comparison

### Official Portal Baseline (#1) vs. Local H3 OOF Validation (`reports/emergency_optimisation/model_comparison.csv`)

| Metric | Portal Baseline (`#1`, Public `2025-Q4`) | Local H3 OOF Baseline (`#1`) | Local H3 OOF Best (`HYBRID_S1_S2meta_30`) | OOF Delta | Local Clean-Neg Baseline -> Best |
|---|---:|---:|---:|---:|---:|
| **Average Precision** | 0.538 | 0.35377 | **0.36868** | **+0.01491** | 0.64764 -> **0.68460 (+0.03696)** |
| **ROC-AUC** | 0.986 | 0.93671 | **0.94495** | **+0.00824** | 0.93920 -> **0.94773 (+0.00853)** |
| **Precision @ Top 1%** | 0.240 | 0.17366 | **0.17897** | **+0.00531** | 0.18163 -> **0.18696 (+0.00533)** |
| **Recall @ Top 1%** | 0.883 | 0.67779 | **0.69852** | **+0.02073** | 0.69501 -> **0.71539 (+0.02038)** |
| **Precision @ Top 0.5%** | — | 0.32715 | **0.34030** | **+0.01315** | — |
| **Recall @ Top 0.5%** | — | 0.63844 | **0.66409** | **+0.02565** | — |
| **Best F1** | — | 0.51006 | **0.51827** | **+0.00821** | 0.71038 -> **0.74694 (+0.03656)** |
| **Folds Beating `#1`** | — | — | **5 / 5** | — | — |

### Per-Bank H3 OOF AP Comparison (`reports/emergency_optimisation/per_bank_comparison.csv`)

| Bank ID | H3 Positives | Baseline AP | Improved AP | Delta AP | Baseline AUC | Improved AUC |
|---|---:|---:|---:|---:|---:|---:|
| `BNK_0D317PCJEW` | 46 | 0.12445 | **0.13406** | +0.00960 | 0.88493 | 0.88360 |
| `BNK_1DKTCR5W5B` | 539 | 0.38657 | **0.40592** | +0.01935 | 0.95426 | **0.96396** |
| `BNK_1HVW7FN4W8` | 1,085 | 0.43170 | **0.44977** | +0.01807 | 0.94194 | **0.95028** |
| `BNK_39NSYXAQ6V` | 932 | 0.29092 | **0.29318** | +0.00225 | 0.92789 | **0.93259** |
| `BNK_3KC40AK69X` | 244 | 0.21698 | **0.23844** | +0.02146 | 0.89823 | **0.91283** |

---

## 4. Leakage, Integrity & Submission Validation
- **Leakage checks:** Zero banned columns (`status`, `close_date`, `lien_amount`, `flag_date`, `S5` direct inclusion); all `ph_*` strictly `< H_start` (`<= 2025-09-30` for H4); EB target encodings & PU weights computed strictly inside outer-train folds; Stage-2 graph propagation uses strictly fold-`f` model scores (`h3_all`) that never saw fold-`f` labels; `identity_cluster_id` strictly grouped (`max_folds = 1`).
- **Protected legacy artifacts:** `11/11 MATCH` (`manifest_and_guards.py --verify-protected`).
- **Original Submission `#1` untouched:** `submissions/fih26/portal_ready/1_mule_accounts_D1.csv.gz` SHA-256 verified identical (`64fb1ce25cd83c4a49360110f98910c4df1ad05c8a5792992f6e3314cfde21d4`).
- **Candidate read-back check (`submissions/emergency_optimisation/1_mule_accounts_D1_improved.csv.gz`):**
  - Header: `account_id,score`
  - Rows: `1,151,692 / 1,151,692` (`100.00%` exact ID & order match vs. `sample_submission_mule_accounts.csv`)
  - Duplicates / Nulls / NaNs / Infs / Scientific notation: `0`
  - Unique continuous scores: `113,271` (`min = 0.0001173`, `p99 = 0.0384944`, `max = 0.8729065`, `ties_at_p99 = 0`)
  - SHA-256: `763cda27f5406dfe552ca0d3b116022046a91b6c1e76e94f91509ce525b20cea`
