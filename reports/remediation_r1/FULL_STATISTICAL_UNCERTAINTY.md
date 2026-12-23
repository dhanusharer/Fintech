# MULE-X — R1: Customer-Cluster Bootstrap Statistical Uncertainty (`95,820` Clusters)

**Source Data:** [`bootstrap_results.json`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/full_protocol_a/bootstrap_results.json)  
**Bootstrap Design:** Paired cluster bootstrap (`B = 1,000` replicates sampled with replacement over `95,820` distinct `customer_id` clusters covering all `96,091` training accounts), comparing each candidate directly against the baseline `E0_nested_128_lgb` on exact identical resampled cohorts.  
**Methodology Note:** Empirical exceedance proportions `P(Delta > 0)` are **paired bootstrap exceedance proportions**, not frequentist p-values.

---

## 1. Paired Bootstrap Confidence Intervals vs. `E0_nested_128_lgb`

| Candidate Experiment | `Δ ROC-AUC` Mean | 95% CI `[Low, High]` | `Prop(ΔAUC > 0)` | `Δ PR-AUC` Mean | 95% CI `[Low, High]` | `Prop(ΔPR-AUC > 0)` | Statistically Clear Superiority vs `E0` |
|---|---:|:---:|---:|---:|:---:|---:|---|
| `E3_nested_flow_ch_geo_bal` | `+0.004811` | `[+0.000982, +0.008698]` | `0.991` | `+0.024327` | `[+0.008105, +0.039989]` | `0.999` | **Both AUC & PR-AUC CIs > 0** |
| `E4a_nested_static_graph` | `+0.002726` | `[-0.001213, +0.006865]` | `0.908` | `+0.038576` | `[+0.023242, +0.053637]` | `1.000` | **PR-AUC CI > 0** (`1000/1000`) |
| `E4a_plus_modN_nested_lgb` | `+0.002368` | `[-0.001789, +0.006608]` | `0.881` | `+0.034226` | `[+0.018374, +0.048400]` | `1.000` | **PR-AUC CI > 0** (`1000/1000`) |
| `E4b_nested_static_plus_NO` | `+0.000998` | `[-0.002864, +0.004910]` | `0.705` | `+0.041882` | `[+0.025858, +0.057137]` | `1.000` | **PR-AUC CI > 0** (`1000/1000`) |
| `E5a_nested_pruned_lgb` | `+0.003169` | `[-0.000769, +0.007013]` | `0.945` | `+0.031628` | `[+0.016726, +0.046026]` | `1.000` | **PR-AUC CI > 0** (`1000/1000`) |
| **`E5d_nested_cleanlab_lgb`** | **`+0.004882`** | **`[+0.000460, +0.009471]`** | **`0.988`** | **`+0.046931`** | **`[+0.031916, +0.062404]`** | **`1.000`** | **Both AUC & PR-AUC CIs > 0** |
| **`E7_nested_pruned_cb`** | `+0.002550` | `[-0.001481, +0.006686]` | `0.886` | **`+0.048484`** | **`[+0.033851, +0.062736]`** | **`1.000`** | **PR-AUC CI > 0** (`1000/1000`) |
| `E9b_conserved_transformer_ref` | `+0.000204` | `[-0.004664, +0.005356]` | `0.532` | `+0.033138` | `[+0.017707, +0.049257]` | `0.999` | **PR-AUC CI > 0** (`999/1000`) |
| `E10_nested_tabular_stack` | `+0.000996` | `[-0.003565, +0.005480]` | `0.668` | `+0.037272` | `[+0.021613, +0.051857]` | `1.000` | **PR-AUC CI > 0** (`1000/1000`) |
| `E10b_nested_plus_conserved_tx` | `+0.001394` | `[-0.003672, +0.006208]` | `0.722` | `+0.036188` | `[+0.021278, +0.051666]` | `1.000` | **PR-AUC CI > 0** (`1000/1000`) |

---

## 2. Uncertainty Interpretation

1. **Unambiguous Precision-Recall Dominance Across All Candidates:** At genuine **`2.7921%`** prevalence, **every evaluated pipeline (`E3` through `E10b`) beats `E0_nested_128_lgb` in PR-AUC with `99.9%–100.0%` bootstrap consistency**, with strictly positive 95% confidence bounds spanning `+0.0081` (`E3` low) up to **`+0.0627`** (`E7` high).
2. **Joint ROC-AUC + PR-AUC Significance (`E5d` and `E3`):** Only two tabular configurations exceed `E0` in **both** `ROC-AUC` and `PR-AUC` across full 95% customer-cluster intervals: **`E5d_nested_cleanlab_lgb`** (`ΔAUC CI [+0.000460, +0.009471]`, `ΔAP CI [+0.031916, +0.062404]`) and `E3_nested_flow_ch_geo_bal` (`ΔAUC CI [+0.000982, +0.008698]`, `ΔAP CI [+0.008105, +0.039989]`).
3. **Why Global ROC-AUC Intervals Overlap Zero Despite Massive PR-AUC Gains:** Because `93,408` negative accounts heavily dominate global ROC-AUC specificity, discrimination gains among high-risk top-3% accounts move `PR-AUC` by `+0.037` to `+0.048` while shifting `ROC-AUC` by `+0.001` to `+0.005`, where the `±0.004` paired customer-cluster sampling width straddles zero for `E4a`, `E4b`, `E7`, `E9b`, `E10`, and `E10b`. This validates prioritizing **`PR-AUC`**, **`Brier`**, **`ECE`**, and **fold-honest `F1`** over global ROC-AUC alone.
