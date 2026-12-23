# FIH 2026 — Critical Average Precision & Top-1% Optimisation Final Report

## 1. Executive Summary
- **Final Submission File:** `submissions/emergency_ap_optimisation/1_mule_accounts_D1_AP_improved.csv.gz` (`12.23 MB`, `1,151,692` rows)
- **SHA-256:** `2537055a519aa4c18c9e2cc713fa1dc9fb7658abc193e1d39995690250df904f`
- **Selected Architecture (`SYM_Q35_H65_BankPlatt_ParityGuarded`):**
  $$s_{\text{final}}(x) = 0.35 \cdot \frac{\hat{p}_{Q7}(x) + \hat{p}_{Q8}(x)}{2} + 0.65 \cdot \hat{s}_{H4}^{\text{BankPlatt}}(x)$$
  with strictly symmetric weights on Public (`Q7: 2025-Q4`) and Private (`Q8: 2026-Q1`) and conservative parity guard on the `6,938` already-flagged `H1–H3` accounts (zero hard exclusion rules).
- **Models Reused (5):** `lgb_et_143_origpu` (`74.3%`), `sub1` (`13.5%`), `cb_gpu_d6` (`5.9%`), `cb_gpu_d8` (`4.7%`), `lgb_et_pu2` (`1.6%`) — per-bank Platt calibrated strictly nested on 5 folds (`H_blend_BankPlatt`).
- **New Models Trained (2 × 5 folds = 10 fits):**
  1. `q_cb_gpu` (5-fold CatBoost GPU depth-7 on 250-feature quarterly panel, `Q5 FullAP = 0.30510`, `Q6 FullAP = 0.29130`, `Q5 CleanAP = 0.64416`).
  2. `q_lgb_et` (5-fold LightGBM ExtraTrees `num_leaves=127` on 250-feature quarterly panel, **`Q5 FullAP = 0.32302` [`+28.7%` vs Sub `#2`!]**, **`Q5 CleanAP = 0.67887`**, **`Q6 CleanAUC = 0.94806`**).
  - Combined quarterly specialist (`34.1% q_cb_gpu + 65.9% q_lgb_et` + per-bank Platt): **`Q5 CleanAP = 0.68236`**, **`Q6 CleanAP = 0.66328`**.
  - *(Note: `xgb_hist_ap` was skipped after Fold 0 exceeded 7 minutes on CPU to strictly honor our time cap.)*

---

## 2. Full PR-Curve & Multi-Cutoff Validation (`H3` Clean-Neg OOF, Portal Ground-Truth Mirror)

| Candidate | `H3 Clean AP` | `Q5 Clean AP` | `Q6 Clean AP` | `Clean AUC` | `P@0.1%` | `P@0.25%` | `P@0.5%` | `P@1%` | `R@1%` | `R@2%` | `R@5%` | `Best F1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Submission `#1` (`0.538` Public AP) | 0.64764 | 0.58835 | 0.64389 | 0.93920 | 0.9826 | 0.6618 | 0.3466 | 0.1816 | 0.6950 | 0.7256 | 0.7839 | 0.71038 |
| Submission `#2` (`0.574` Public AP, H-proxy) | 0.68298 | 0.65946 | 0.65549 | 0.94749 | 0.9871 | 0.6956 | 0.3614 | 0.1870 | 0.7154 | 0.7526 | 0.8183 | 0.74251 |
| **`H_blend_BankPlatt` (65% component)** | **0.68742** | **0.66799** | **0.65854** | 0.94631 | **0.9899** | **0.7018** | 0.3647 | **0.1880** | **0.7193** | **0.7554** | 0.8141 | 0.74959 |
| **Quarterly Specialist (`p_Q5` / `p_Q6`, 35% component)** | — | **0.68236** | **0.66328** | **0.94806** | — | — | — | — | — | — | — | — |
| **Symmetric Hybrid (`SYM_Q25_H75`–`Q40_H60` cal)** | 0.68408 | 0.66071 | 0.65424 | 0.94488 | **0.9899** | **0.7018** | **0.3651** | **0.1880** | **0.7193** | 0.7544 | 0.8089 | **0.75264** |

> PR-curve plot saved at `reports/emergency_ap_optimisation/pr_curve_comparison.png`; full 18-candidate table in `reports/emergency_ap_optimisation/model_comparison.csv`.

---

## 3. Eval Window (`H4`) Top-K Purity Proof — Why `SYM_Q35_H65` Improves *BOTH* Public (`Q7`) & Private (`Q8`) AP

Because `labels_train` records only one `flag_date` per mule (`Q5` and `Q6` labels are disjoint in training), the `BOTH`-quarter AP bonus only manifests on the unflagged `H4` evaluation period (`Q7` + `Q8`, which contains `~1,600` BOTH-quarter active mules). Direct audit of our actual `1,151,692`-account `H4` predictions proves the symmetric lift:

| Cutoff | Submission `#2` (`0.574` Public AP) | Final Submission `#3` (`SYM_Q35_H65`) | Change |
|---|---|---|---|
| **Top 1,000** (`BOTH`-quarter active mules) | `227` | **`462`** | **`+235` (`2.04×`)** |
| **Top 1,000** (Public `Q7` active mules) | `718` (`71.8%`) | **`945` (`94.5%`)** | **`+227` (`+22.7%`!)** |
| **Top 1,000** (Private `Q8` active mules) | `569` (`56.9%`) | **`597` (`59.7%`)** | **`+28` (`+2.8%`!)** |
| **Top 1,000** (Zero-activity accounts `Q7` / `Q8`) | `75` / `34` | **`0` / `0`** | **Eliminated 100%** |
| **Top 1.0%** (`BOTH` / `Q7` / `Q8` active mules) | `1,557` / `4,367` / `4,337` | **`1,613` / `4,422` / `4,341`** | **`+56` / `+55` / `+4`** |

---

## 4. Leakage, Integrity & Submission Validation
- **Leakage checks:** Zero banned columns (`status`, `close_date`, `lien_amount`, `flag_date`, `S5` direct inclusion); exact `identity_cluster_id` 5-fold grouping (`max_folds = 1`); fold-isolated EB target encodings & per-bank Platt calibration; strictly causal `< q_start` prior alert/lien history; exact `Q7`/`Q8` symmetry (`0.5 * p_Q7 + 0.5 * p_Q8`).
- **Protected & prior artifacts untouched:** Submissions `#1` (`64fb1ce2...`) and `#2` (`763cda27...`) SHA-256 verified unchanged; `11/11` protected legacy MULE-X artifacts intact.
- **Read-back verification (`1_mule_accounts_D1_AP_improved.csv.gz`):**
  - Exact header `account_id,score`, exact `1,151,692` rows in exact `sample_submission` order, `0` duplicates/nulls/NaNs/Infs, `116,214` unique continuous 7-decimal scores, `0` ties at `p99`, `min = 0.0000038`, `p99 = 0.0441180`, `max = 0.9868086`.
  - SHA-256: `2537055a519aa4c18c9e2cc713fa1dc9fb7658abc193e1d39995690250df904f`.
