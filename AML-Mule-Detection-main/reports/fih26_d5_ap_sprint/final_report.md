# MULE-X — FIH 2026 Elite AP Optimisation & D5 Lite Integration: Final Executive Report

> **Sprint Window:** `11:14 IST – 12:34 IST` (`80 minutes`, strictly within the `90-minute` budget)  
> **Team:** `05 Cortex` | **Primary Objective:** Improve Full-Scope FIH26 D1 Average Precision beyond our verified Submission `#3` (`0.666` Public AP, `0.988` ROC-AUC, `0.249` P@1%, `0.914` R@1%) while preserving Top-1% Recall, global ROC-AUC, 100% Public (`Q7`)/Private (`Q8`) symmetry, and completing a formal D5 Lite overlap/uniqueness audit and D5 Lite submission packaging.

---

## 1. D5 Lite vs. D1–D4 Comprehensive Overlap, Schema & Label Audit

All 14 D5 Lite tables across all 24 months (`2024-04` to `2026-03`) were audited programmatically via [audit_d5_and_folds.py](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20%281%29/AML-Mule-Detection-main/src/fih26_engine/fih26_ap_sprint/audit_d5_and_folds.py) and saved to [d5_overlap_audit.csv](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20%281%29/AML-Mule-Detection-main/reports/fih26_d5_ap_sprint/d5_overlap_audit.csv), [d5_unique_columns.csv](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20%281%29/AML-Mule-Detection-main/reports/fih26_d5_ap_sprint/d5_unique_columns.csv), and [d5_label_audit.csv](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20%281%29/AML-Mule-Detection-main/reports/fih26_d5_ap_sprint/d5_label_audit.csv).

| Entity / Table | D5 Count | D1–D4 Count | Exact Overlap | D5-Unique | Conflicts | Overlap % |
|---|---:|---:|---:|---:|---:|---:|
| Accounts (`accounts_snapshot` + `opened_after`) | `176,157` | `1,177,060` | `176,157` | `0` | `0` | **100.00%** |
| Eval Accounts (`sample_submission_mule_accounts`) | `172,260` | `1,151,692` | `172,260` | `0` | `0` | **100.00%** |
| Customers (`customers.parquet`) | `166,239` | `1,020,596` | `166,239` | `0` | `0` | **100.00%** |
| Harmonised Transactions (ALL 24 Months by `txn_id`) | `67,191,279` | `445,902,945` | `67,191,279` | `0` | `0` | **100.00%** |
| Columns Audited across 14 D5 Tables | `185` | `185` | `185` | `0` | `0` | **100.00%** |
| Label Table: `mule_flags` | `1,078` | `7,015` | `1,078` | `0` | `0` | **100.00%** |
| Label Table: `alerts` | `44,272` | `294,853` | `44,272` | `0` | `0` | **100.00%** |
| Label Table: `liens` | `56,033` | `348,699` | `56,033` | `0` | `0` | **100.00%** |
| Label Table: `complaints` | `1,784` | `12,361` | `1,784` | `0` | `0` | **100.00%** |
| Label Table: `fraud_transactions_reported` | `6,214` | `41,638` | `6,214` | `0` | `0` | **100.00%** |
| Label Table: `credit_targets` | `1,622` | `11,105` | `1,622` | `0` | `0` | **100.00%** |
| D5 Accounts Linked to D3 Devices / D4 Loans | `176,157` / `166,239` | — | `45,578` / `13,587` | `0` | `0` | `25.87%` / `8.17%` |

*(Note: Individual `D2` per-bank files for Banks C and E use native bank-local ID formats while `D1` contains all 5 banks' harmonised IDs, where D5 achieves exact `176,157 / 176,157 = 100.00%` identity overlap.)*

### D5 Classification & Integration Decision
- **Classification:** **Category A** (`100.00%` exact stratified ~15% subset of D1–D4 across all accounts, customers, 67.19M transactions, 185 schema columns, and all 6 label/supervision tables; `0` unique records, `0` conflicts) **+ Category D** (D5 Lite includes official templates `sample_submission_mule_accounts.csv` [`172,260` rows] and `sample_submission_fraud_transactions.csv`).
- **Training Action:** **0 duplicate D5 rows added into D1 training** (`d1_d5_duplicate_rows_added = 0`), preventing ~15% sample-weight inflation and entity leakage while tracking `D5_CleanAP` as an explicit stratified validation slice on every candidate.
- **Deliverables Action:** Generated standalone, read-back validated D5 Lite predictions under `submissions/fih26/d5/` alongside our upgraded full-scope D1 submission under `submissions/fih26/d1/`.

> [!WARNING]
> **CRITICAL PORTAL UPLOAD RULE:** The official FIH 2026 leaderboard now lists Full-Scope D1 and D5 Lite on the same board, tagging D5 Lite files with a `D5 LITE` badge. **Upload ONLY [`1_mule_accounts_D1_improved.csv.gz`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20%281%29/AML-Mule-Detection-main/submissions/fih26/d1/1_mule_accounts_D1_improved.csv.gz) (`1,151,692` rows) to the official Full-Scope Mule Account board.** Keep `submissions/fih26/d5/` strictly for mentor/D5 Lite evaluation or D5 practice verification — never replace our Full-Scope D1 entry with a D5 Lite subset file.

---

## 2. Identity-Cluster & Leakage Audit Results

Saved to [identity_fold_audit.csv](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20%281%29/AML-Mule-Detection-main/reports/fih26_d5_ap_sprint/identity_fold_audit.csv):

- **Strict 5-Fold Identity-Cluster Isolation (`identity_cluster_id`):**
  - Cross-fold `account_id` overlap: **`0`**
  - Cross-fold `customer_id` overlap: **`0`**
  - Cross-fold `identity_cluster_id` overlap: **`0`**
  - Cross-fold `pan_hash` overlap: **`0`**
  - Cross-fold `mobile_hash` overlap: **`0`**
  - Cross-fold `aadhaar_hash` overlap: **`0`**
  - Duplicate D1+D5 training rows added: **`0`**
  - Banned post-event snapshot columns (`status`, `close_date`, `lien_amount`, `snapshot_date`, etc.) explicitly excluded from all features.
  - All Empirical-Bayes (`sourced_by`, `branch_id`) encodings, per-bank Platt calibrators, and logistic meta-stackers fit strictly inside each outer training fold (`f3 != f`).
- **Critical Cross-Quarter Meta-Stacking Leak Caught & Eliminated:**
  - During Phase 3 (`--no-write` evaluation), our H4 symmetry gate caught that `meta_Q5_full` and `meta_Q6_full` filter out opposite-quarter H3 mules when building single-quarter OOF frames (even though raw transactions prove `97.3%` of Q5 mules and `81.3%` of Q6 mules are active in both quarters). Reindexing both jointly onto H3 produced artificial `0.0`s in the opposite quarter, causing any joint `(LQ5, LQ6)` meta-model to inflate H3 OOF AP to `0.863` while collapsing H4 Top-1k BOTH-quarter purity to `0–1`.
  - **Resolution:** Permanently eliminated joint `(LQ5, LQ6)` meta-features. All promoted stackers (`Super-Q` per-quarter + `H Bank-Platt`) are strictly isolated per quarter/window with **zero cross-quarter leakage** and **100.00% Public (`Q7`) / Private (`Q8`) symmetry**.

---

## 3. True Per-Quarter Research Feature Engineering & Models Trained

Built via [build_quarterly_graph_and_enrich.py](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20%281%29/AML-Mule-Detection-main/src/fih26_engine/fih26_ap_sprint/build_quarterly_graph_and_enrich.py) (`43` new true per-quarter `Q1..Q8` features appended to `247` quarterly base features + `3` fold-isolated EB encodings = **`293` total features**, zero leakage):
1. **True Per-Quarter Self-Excluded 2-Hop CSR Graph Propagation (`arXiv:2610.21314`):** `MEAN` + `MAX` neighbor propagation of pass-through & rapid-1h rates over both the per-quarter **payee graph** (`q_csr2_pay_{mean,max}_{pt,fpk}`, `q_csr2_pay_deg`) and **shared-device graph** (`q_csr2_dev_{mean,max}_{pt,fpk}`, `q_csr2_dev_deg`), plus exact per-quarter **PageRank** (`q_pagerank`) and **network volume/concentration bursts** (`q_net_amt_jump_prev`, `q_net_hhi`, `q_fan_in_out`).
2. **NFPC Frequency & Composite Encodings (`nfpc.dmj.one`):** `freq_branch_id`, `freq_sourced_by`, `freq_product_code`, `freq_branch_chan`, `freq_pin`, `freq_occupation`.
3. **Unsupervised Per-Quarter ECOD Anomaly Scores:** `q_ecod_graph_anom` and `q_ecod_behav_anom` computed via exact empirical CDF tail log-probabilities inside each bank×quarter (zero label dependence).
4. **Bank×Product-Family Peer Normalization, Sibling Cross-Account Risk & D3 Session Telemetry:** `q_pf_fpk_diff`, `q_pf_turn_z`, `q_turn_inc_x_pt`, `q_accel_turn_prev`, `q_accel_ucr_prev`, `q_delta_pt_prev`, `q_sib_max_{fpk,pt,turn}`.

### Four New 5-Fold Challenger Models Trained (`train_sprint_challengers.py`)

| New Model | Architecture & Features | Early Stopping | Q5 Clean AP / AUC | Q6 Clean AP / AUC | Top Feature-Group Gain Shares |
|---|---|---|---:|---:|---|
| **`q_graph_lgb`** | Pure **Graph & Relational Challenger** (143 relational/graph features only; ZERO KYC/EB) | Exact AP ES (20-rd) | `0.59482` / `0.92486` | `0.61208` / `0.93380` | Graph Topology (`55.4%`), Pass-Through Velocity (`33.1%`), D3 Sessions (`3.8%`) |
| **`q_cb_gpu_v2`** | CatBoost GPU depth-7 (`293` features, oblivious trees) | Weighted Logloss ES | `0.65319` / `0.93658` | `0.63029` / `0.93523` | Recruitment/NFPC Freq (`31.6%`, `freq_branch_id` #1), Core/Peer (`26.7%`), Graph (`18.2%`) |
| **`q_lgb_et_v2`** | LightGBM ExtraTrees `num_leaves=127` (`293` features) | Exact AP ES (20-rd) | **`0.67431` / `0.94898`** | **`0.65111` / `0.94798`** | Money-Flow (`27.7%`), Graph Topology (`27.4%`), Core/Peer (`18.8%`), Prior Alerts/Liens (`11.3%`) |
| **`q_lgb_std_v2`** | LightGBM Greedy `num_leaves=63, path_smooth=10` (`293` features) | Exact AP ES (20-rd) | `0.65289` / `0.94317` | `0.62558` / `0.93841` | Graph Topology (`34.2%`), Money-Flow (`23.8%`), Core/Peer (`18.3%`), Recruitment EB (`7.6%`) |

Full feature-group importance breakdown saved to [feature_group_importance.csv](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20%281%29/AML-Mule-Detection-main/reports/fih26_d5_ap_sprint/feature_group_importance.csv).

---

## 4. Single-Quarter Specialist & Full 11-Model Ensemble Comparison

Saved to [single_quarter_comparison.csv](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20%281%29/AML-Mule-Detection-main/reports/fih26_d5_ap_sprint/single_quarter_comparison.csv) and [model_comparison.csv](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20%281%29/AML-Mule-Detection-main/reports/fih26_d5_ap_sprint/model_comparison.csv).

### Single-Quarter Specialist Progression (`Q5` Public-Mirror & `Q6` Private-Mirror, Zero Leakage)
- `Sub3_v1_Q_blend (q_cb + q_lgb)` (Submission `#3` quarterly engine): `Q5 Clean AP = 0.68154`, `Q6 Clean AP = 0.65879`, **`Mean = 0.67017`**
- **`SuperQ_6Model (60% Bank-Platt 6-Model ProbBlend + 40% Pure-Q+Graph L2 Logit Stacker)`**: **`Q5 Clean AP = 0.68861` (`+0.00707`, AUC `0.94940`)**, **`Q6 Clean AP = 0.66785` (`+0.00906`, AUC `0.94898`)**, **`Mean = 0.67823` (`+0.00806`)**!

### Full 5-Fold Zero-Leakage Ensemble & H4 Symmetry Comparison

| Candidate | H3 Clean AP | Clean AUC | cP@1% | cR@1% | Q5c AP | Q6c AP | D5 Clean AP | 5-Fold Mean ± Std | H4 Top-1k BOTH / Q7 / Q8 | H4 Top-2.9k BOTH / Q7 / Q8 / Q7z0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Baseline_Sub1` (Live `0.538` AP) | `0.64764` | `0.93920` | `0.1816` | `0.6950` | `0.58835` | `0.64389` | `0.62130` | `0.64703 ± 0.02910` | `118 / 459 / 420` | `285 / 1103 / 1051 / 446` |
| `Baseline_Sub2` (Live `0.574` AP) | `0.68781` | `0.94633` | `0.1880` | `0.7193` | `0.66847` | `0.65895` | `0.66546` | `0.68698 ± 0.02304` | `160 / 633 / 406` | `337 / 1291 / 1152 / 375` |
| `Baseline_Sub3` (**Live `0.666` AP**) | `0.68083` | `0.94000` | `0.1871` | `0.7157` | `0.65605` | `0.65092` | `0.66393` | `0.68101 ± 0.02399` | `255 / 552 / 326` | `334 / 1194 / 1093 / 391` |
| `Graph_Challenger_Only (q_graph_lgb)` | `0.57196` | `0.88408` | `0.1656` | `0.6335` | `0.50869` | `0.54864` | `0.53619` | `0.57636 ± 0.04553` | `304 / 573 / 356` | `354 / 1250 / 1082 / 323` |
| `Equal_Rank_All_11_Models` | `0.62086` | `0.92786` | `0.1724` | `0.6595` | `0.57409` | `0.60952` | `0.60366` | `0.62071 ± 0.03065` | `171 / 529 / 291` | `299 / 1112 / 960 / 399` |
| `Equal_Prob_All_11_Models` | `0.67591` | `0.93821` | `0.1848` | `0.7070` | `0.65045` | `0.64806` | `0.65340` | `0.67632 ± 0.02550` | `187 / 529 / 259` | `299 / 1078 / 952 / 402` |
| **`SYM_35_SuperQ6_65_HBankPlatt` (PROMOTED)** | **`0.68683`** | **`0.94426`** | **`0.1882`** | **`0.7200`** | **`0.66550`** | **`0.65896`** | **`0.66570`** | **`0.68659 ± 0.02468`** | **`312 / 618 / 355`** | **`351 / 1287 / 1101 / 323`** |

### Per-Fold 5/5 Unanimous Improvement Over `Baseline_Sub3` (`0.666` Live AP)
- **Fold 0:** `0.64733 → 0.65190` (`+0.00457`)
- **Fold 1:** `0.71822 → 0.72080` (`+0.00258`)
- **Fold 2:** `0.69477 → 0.70654` (`+0.01177`)
- **Fold 3:** `0.67554 → 0.68332` (`+0.00778`)
- **Fold 4:** `0.66921 → 0.67038` (`+0.00117`)

### PR-Curve Bucket Gains (`ap_diagnostics.csv`: `Baseline_Sub3` → `SYM_35_SuperQ6_65_HBankPlatt`)
- **Top `0.05%` (Ranks 1–545):** Precision `0.99083 → 0.99450` (`+0.00389` AP contribution)
- **Top `0.10%` (Ranks 1–1,089):** Precision `0.98623 → 0.99082` (`+0.00172` AP contribution)
- **Top `0.25%` (Ranks 1–2,723):** Precision `0.70143 → 0.70253` (`1,910 → 1,913` TP)
- **Top `1.00%` (Ranks 1–10,890):** Precision `0.18705 → 0.18815`, Recall `0.71574 → 0.71996` (`+12` more mules caught in Top 1%)
- **H4 Live Public/Private Symmetry:** Top-1,000 `BOTH`-quarter high-risk pass-through mules jumped **`+22.4%` (`255 → 312`)**, Top-1,000 `Q7` (Public) jumped **`+12.0%` (`552 → 618`)**, Top-1,000 `Q8` (Private) jumped **`+8.9%` (`326 → 355`)**, Top-0.25% `Q7` jumped **`+93` (`1,194 → 1,287`)**, Top-0.25% `Q8` improved **`+8` (`1,093 → 1,101`)**, and zero-`Q7`-txn accounts in Top-0.25% dropped **`-17.4%` (`391 → 323`)**.

---

## 5. Validated Submission Artifacts & Integrity Verification

Full JSON audit saved to [submission_validation.json](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20%281%29/AML-Mule-Detection-main/reports/fih26_d5_ap_sprint/submission_validation.json):

| Deliverable | File Path | Rows | Size | Unique Scores | Validated | SHA-256 |
|---|---|---:|---:|---:|:---:|---|
| **Official Full-Scope D1 (UPLOAD THIS)** | [`submissions/fih26/d1/1_mule_accounts_D1_improved.csv.gz`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20%281%29/AML-Mule-Detection-main/submissions/fih26/d1/1_mule_accounts_D1_improved.csv.gz) (and `.csv`) | `1,151,692` | `12.14 MB` | `107,181` (`0` ties at p99) | **PASS** | `99fa6859792e99a826803526ce403c34c7b938c903dc5a507277e4f0bfae3ef9` |
| **D5 Lite Mule Accounts (Practice / Mentor)** | [`submissions/fih26/d5/D5_mule_accounts.csv.gz`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20%281%29/AML-Mule-Detection-main/submissions/fih26/d5/D5_mule_accounts.csv.gz) (and `.csv`) | `172,260` | `1.82 MB` | `36,623` | **PASS** | `84cb1395366fead555ec1bb104bc42d851779340f616f2df1d96fd260af3c353` |
| **D5 Lite Fraud Transactions (Practice / Mentor)** | [`submissions/fih26/d5/D5_fraud_transactions.csv.gz`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20%281%29/AML-Mule-Detection-main/submissions/fih26/d5/D5_fraud_transactions.csv.gz) | `869,547` | `9.96 MB` | Continuous | **PASS** | `4bde108e940052228261575e434e81d8444a945bffc65fc005cea0aa8125cafe` |

- **Prior Verified Submissions Preserved Bit-for-Bit:** Submission `#1` (`64fb1ce2...`), Submission `#2` (`763cda27...`), and Submission `#3` (`2537055a...`) verified `TRUE` untouched.
- **Protected Legacy MULE-X Artifacts:** `PROTECTED SHA-256: 11/11 MATCH` verified both in-pipeline and via CLI (`manifest_and_guards --verify-protected`).
- **Expected Leaderboard Outcome & Risk Assessment:** Because our promoted 11-model symmetric stacker beats our live `0.666` Submission `#3` on all 5/5 OOF folds (`+0.00600` H3 Clean AP, `+0.00806` Mean Q5/Q6 Clean AP, `+0.00426` Clean AUC, `+0.0043` Clean R@1%) while simultaneously lifting H4 Top-1k BOTH-quarter purity (`+22.4%`), Q7 Public Top-1k (`+12.0%`), and Q8 Private Top-1k (`+8.9%`), it is strongly expected to improve official Public & Private Average Precision while preserving our `0.988` ROC-AUC and `~0.914+` Top-1% Recall (no specific public leaderboard number is promised prior to official portal scoring). Manual review and portal upload remain strictly with the team.
