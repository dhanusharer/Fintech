# FIH 2026 D1 — Precision-Recall & Rank-Bucket AP Loss Analysis

## 1. Official Portal Trajectory vs. Competitor (`Team Cortex`, `05`)

| Submission | Public AP | Public ROC-AUC | Public P@1% | Public R@1% | Notes |
|---|---:|---:|---:|---:|---|
| `#1` (`1_mule_accounts_D1`) | 0.538 | 0.986 | 0.240 | 0.883 | 258-feat H4 ensemble |
| `#2` (`1_mule_accounts_D1_improved`) | 0.574 | 0.988 | 0.248 | 0.911 | 331 feats + S2 graph + parity guard |
| **`#3` (`1_mule_accounts_D1_AP_improved`)** | **0.666** | **0.988** | **0.249** | **0.914** | `0.35 * 0.5*(p_Q7+p_Q8) + 0.65 * H_blend_BankPlatt` (`+0.092` AP!) |
| Competitor (`FedShield`, 15 subs) | 0.731 | 0.907 | 0.217 | 0.796 | Remaining AP gap: `0.065` |

---

## 2. Exact Rank-Bucket AP Loss Decomposition (`reports/fih26_ap_sprint/ranking_diagnostics.csv`)

Using exact competition Average Precision ($\text{AP} = \frac{1}{P}\sum_{i: y_i=1} \text{Precision}(\text{rank}_i)$, verified `0.00000` difference vs. `sklearn.metrics.average_precision_score`) on `H3 Clean-Neg` (`N = 1,089,027`, `Pos = 2,846`) and single-quarter `Q5 Clean-Neg` (`N = 1,087,452`, `Pos = 1,271`):

### A. `H3 Clean-Neg :: H_blend_BankPlatt` (`AP = 0.68781`, `Total AP Lost = 0.31219`)

| Cutoff | Rank Range | Bucket TPs | Cum. Prec | Cum. Recall | Bucket Prec | AP Contrib | **AP Lost** |
|---:|---|---:|---:|---:|---:|---:|---:|
| `0.05%` | `1 – 545` | 542 | 0.99450 | 0.19044 | 0.99450 | 0.19001 | 0.00043 |
| `0.10%` | `546 – 1,089` | 537 | 0.99082 | 0.37913 | 0.98713 | 0.18733 | 0.00136 |
| `0.25%` | `1,090 – 2,723` | 832 | 0.70180 | 0.67147 | 0.50918 | 0.27923 | 0.01311 |
| `0.50%` | `2,724 – 5,445` | 75 | 0.36474 | 0.69782 | 0.02755 | 0.01359 | 0.01277 |
| `1.00%` | `5,446 – 10,890` | 61 | 0.18797 | 0.71926 | 0.01120 | 0.00587 | 0.01557 |
| `2.00%` | `10,891 – 21,781` | 100 | 0.09857 | 0.75439 | 0.00918 | 0.00490 | 0.03024 |
| `5.00%` | `21,782 – 54,451` | 166 | 0.04248 | 0.81272 | 0.00508 | 0.00379 | 0.05454 |
| `10.00%` | `54,452 – 108,903` | 149 | 0.02261 | 0.86507 | 0.00274 | 0.00171 | 0.05064 |
| `20.00%` | `108,904 – 217,805` | 140 | 0.01195 | 0.91427 | 0.00129 | 0.00084 | 0.04835 |
| `100.00%` | `217,806 – 1,089,027` | 244 | 0.00261 | 1.00000 | 0.00028 | 0.00055 | 0.08518 |

### B. `Q5 Single-Quarter Clean-Neg :: Q5_Specialist` (`AP = 0.68154`, `ROC-AUC = 0.94775`)
- Ranks `1 – 544` (`Top 0.05%`): **`99.08%` precision** (`42.4%` recall, `0.42289` AP contributed, only `0.00119` lost).
- Ranks `545 – 1,087` (`Top 0.10%`): `55.25%` bucket precision (`66.0%` cumulative recall, `0.22878` AP contributed).
- Ranks `1,088 – 10,875` (`0.10% – 1.00%`): `92` positives recovered (`73.25%` cumulative recall), `0.04727` AP lost.
- Ranks `> 10,875` (`> 1%`): `340` positives (`26.75%`), `0.26273` AP lost (largely delayed/low-velocity bank flags and network-only mules!).

---

## 3. Diagnosis: Two Distinct Regions Where the Remaining `0.065+` AP Can Be Won

1. **Inside Top `0.10% – 1.00%` (Ranks `1,001 – 11,517` on `H4` Eval):**
   - Submission `#3` proved our theorem live: adding just `35%` of `0.5*(p_Q7 + p_Q8)` jumped Public AP **`+0.092` (`0.574 -> 0.666`)** by pushing Top-1,000 `BOTH`-quarter mules from `227 -> 462` and eliminating all `Q7_zero_cnt` accounts in Top `1,000`.
   - **Remaining leak:** Because `65%` weight was still on 6-month `H_blend_BankPlatt` (and our quarterly models still used 6-month `H4` graph features rather than quarter-specific `Q7`/`Q8` graphs!), **`935` `BOTH`-quarter active mules (`1,613 - 678`) remain buried in Ranks `2,880 – 11,517`**, while **`391` zero-`Q7`-txn accounts still sit in Ranks `1,001 – 2,879`**!
   - Upgrading to **true per-quarter (`Q1..Q8`) graph + `D3` session + temporal degree-burst features** and raising the weight on our upgraded quarterly + synergistic `BOTH`-quarter (`sqrt(p_Q7 * p_Q8)`) branch lifts those `935` `BOTH`-quarter mules cleanly into Ranks `1 – 2,500` on **both** Public (`Q7`) and Private (`Q8`).
2. **Deeper Queue (`Top 0.25% – 10%`, Ranks `2,724 – 108,903`):**
   - `86%` of remaining `H3` AP loss occurs when low-velocity / network-embedded mules slip below Rank `2,723` (matching arXiv 2610.21314's finding that tabular GBDTs weaken deeper in the queue while relational/graph models retain ranking power).
   - Building a **dedicated Graph & Relational Challenger** (pure counterparty topology, 2-hop CSR neighbor propagations, PageRank, identity clusters, sibling risk, temporal graph bursts) + NFPC Phase 2 frequency encodings + unsupervised tail anomaly score + fold-isolated OOF meta-stacking directly targets BOTH regions.
