# MULE-X — Feature Ablation Review & Model Selection Recommendation

## 1. Feature Ablation Analysis (`E0 → E4b` in [metrics_pa.json](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v2/metrics_pa.json))

| Stage & Module Groups Added | Feats | ROC-AUC | PR-AUC (AP) | Fold-Honest F1 | Brier | Observed Incremental Value |
|---|---:|---:|---:|---:|---:|---|
| `E0` (`clean_128` baseline) | 128 | `0.952743` | `0.742806` | `0.792208` | `0.010017` | Baseline anchored to `model_registry.json` (`0.95274 / 0.74281`). |
| `E1` (`+mod_a,c,e` stats/velocity/structuring) | 281 | `0.955206` | `0.757229` | `0.811536` | `0.009411` | `+0.0144 AP`, `+0.0193 F1_FH`; all 5 folds improved AUC, 4/5 improved AP. |
| `E2` (`+mod_b` dormancy/multi-horizon) | 371 | `0.955901` | `0.765050` | `0.806313` | `0.009463` | `+0.0078 AP` over `E1` (Fold 4/5 lifted strongly). |
| **`E3`** (`+mod_d,i,j,k` FIFO flow, channel/MCC, geo/IP, balance) | 547 | **`0.957337`** | `0.789899` | `0.846939` | `0.007675` | **Highest ROC-AUC (`+0.0046` vs E0)**, `+0.0248 AP` & **`+0.0406 F1_FH`** over `E2` (`md_near_zero_sweep_cnt`, `mi_mcc_hhi`, `mi_mcc_entropy`). |
| **`E4a`** (`+mod_f,g,h,l,m,p` graph/motif/account/branch) | 781 | `0.955698` | **`0.791441`** | `0.850521` | `0.007468` | **Highest PR-AUC (`+0.0486` vs E0)**; improved ALL 5 folds vs E0 (`[0.8064..0.8094]`, `mh_gather_scatter_7d_product`, `mh_multi_ch_edge_share`, `mh_in_burst_24h_edges`). |
| `E4b` (`+mod_n,o` fold-isolated priors & anomalies) | 821 | `0.954528` | `0.789517` | **`0.852281`** | `0.007409` | Slightly lower ranking than `E4a` (`-0.0012 AUC`, `-0.0019 AP`), slightly higher `F1_FH` & lower Brier. |

### Observed Mechanisms (Carefully Separated from Causal Claims)
1. **Why `E3` Achieved Highest ROC-AUC:** Recovering full pre-cutoff transaction physics (fixed geo/IP bug in `mod_j`, strict FIFO/LIFO hold times in `mod_d`, MCC HHI/entropy in `mod_i`, and post-credit sweep ratios in `mod_k`) sharply separated bulk low- and moderate-risk accounts at lower rank thresholds without tree split dilution from high-dimensional graph embeddings (`547` vs `781` features at `feature_fraction=0.7`).
2. **Why `E4a` Achieved Highest PR-AUC & Stable Fold Gains:** Graph temporal bursts (`mh_gather_scatter_7d_product` SHAP `0.1623`, `mh_multi_ch_edge_share` SHAP `0.1356`, `mh_in_burst_24h_edges` SHAP `0.0920`) and SVD embeddings concentrated extreme true-positive mule rings at the very top of the alert queue, lifting AP on **all 5 folds** relative to `E0` (`Fold AP std` also dropped from `0.0459` in `E3` down to `0.0291` in `E4a` — `PARTIALLY VERIFIED` fold stability benefit).
3. **Why `E4b` Underperformed `E4a` in Ranking Metrics & Module `N/O` Value:**
   - Top-20 drivers in [feature_importance.csv](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v2/feature_importance.csv) include `mo_oof_composite_prior` (rank `#8`, SHAP `0.0422`), `mn_iforest_anomaly` (rank `#16`, SHAP `0.0198`), and `mn_km24_min_dist` (`0.0183`), confirming `N/O` carry measurable signal.
   - However, adding `40` coarse fold-estimated cluster/prior summaries on top of `781` rich signals degraded Fold 1 AUC (`0.9547 -> 0.9452`) while improving Fold 2 (`0.9429 -> 0.9476`) and Fold 5 (`0.9631 -> 0.9647`). Whether isolating `Module N` alone (without `Module O`) preserves `E4a`'s ranking remains `UNVERIFIED` until ablated separately.

---

## 2. Pragmatic Model Selection Recommendation (Based on Unbiased Evidence)

| Candidate Architecture | Role Recommended | Evidence Justification |
|---|---|---|
| **1. `E5a_pruned_lgb_gbdt` (`693` feats) + `E12` Isotonic** | **Primary Authoritative Tabular Candidate** | Strongest validated standalone balance: `ROC-AUC = 0.955002`, `PR-AUC = 0.788208`, `Fold-Honest F1 = 0.852792` (`+0.0606` vs E0), native `ECE = 0.002982` (`0.000466` isotonic), `B=500` bootstrap **`dAP = +0.0455` (`95% CI [+0.0300, +0.0626]`)**. |
| **2. `E4a` (`781` feats, static + graph/motif)** | **Top Ranking Challenger (Evaluate `Module N` Ablation)** | Peak `PR-AUC = 0.791441` without nested `Module O` variance; lowest fold-to-fold AP volatility (`std = 0.0291`). |
| **3. `E9b_conserved_phase2d2_transformer`** | **Mandatory Orthogonally-Trained Sequence Partner** | Unusually high precision at operating cutoff (`F1_FH = 0.860431` on sequence signal alone) with `B=500` bootstrap `dAP = +0.0227`. |
| **4. Nested-Cross-Fitted Logit Stack (`E5a + E9b + Calibrated E7_CB`)** | **Future Meta-Ensemble Architecture (Post-Fixes)** | `E10` exploratory stack reached `F1_FH = 0.865715` and `Brier = 0.007094`, proving `Tree + Transformer` complementarity, **but** must be rebuilt with 2-level nested cross-fitting and logit-space inputs (`E6_XGB` dropped or Platt-calibrated first due to `ECE = 0.3094`). |
| **`E11_rank_averaging` / `E5d_soft_weighted`** | **Reject for Direct Production Scoring** | `E11` breaks calibration (`ECE 0.4721`) and is transductive; `E5d` leaks validation labels via full-OOF Cleanlab weights. |
