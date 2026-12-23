# MULE-X — R1: Full-Corpus Calibration Report (`96,091` Accounts)

**True Corpus Positive Prevalence:** `2,683 / 96,091 = 0.027921` (`2.7921%`)  
**Source Data:** [`calibration_metrics.json`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/full_protocol_a/calibration_metrics.json), [`aggregate_metrics.json`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/full_protocol_a/aggregate_metrics.json)

---

## 1. Probability Calibration Summary Across Core & Calibrated Models

All post-hoc calibrators (`E12` Isotonic on `E5a` LightGBM; `E12b` Platt on `E10` stack logits) were fitted strictly on **`tr_m` inner-OOF scores** (`in_oof_lgb` or `in_meta_oof`) and applied out-of-sample to untouched `va_m`.

| Experiment | Mean Predicted Prob | Bias vs True (`0.027921`) | Brier Score | 10-Bin ECE | Top `[0.9, 1.0]` Bin (`n / pos / emp_rate`) | `[0.8, 0.9)` Bin (`n / pos / emp_rate`) |
|---|---:|---:|---:|---:|---|---|
| `E0_nested_128_lgb` | 0.034051 | `+0.006130` | 0.010162 | 0.006130 | `1,886 / 1,573 / 0.834040` | `446 / 338 / 0.757848` |
| `E5a_nested_pruned_lgb` | 0.030669 | `+0.002748` | 0.007422 | 0.002889 | `2,002 / 1,699 / 0.848651` | `561 / 473 / 0.843137` |
| `E5d_nested_cleanlab_lgb` | 0.026870 | `-0.001051` | 0.007323 | 0.002716 | Not separately dumped* | Not separately dumped* |
| `E6_nested_pruned_xgb` | 0.074875 | `+0.046954` | 0.010335 | 0.046954 | Balanced `scale_pos_weight` shift | — |
| `E7_nested_pruned_cb` | 0.073673 | `+0.045752` | 0.011272 | 0.045751 | Balanced weighting shift | — |
| `E9a_nested_pruned_mlp` | 0.050594 | `+0.022673` | 0.012243 | 0.022672 | Reweighted focal/BCE shift | — |
| `E9b_conserved_transformer_ref` | 0.029987 | `+0.002066` | 0.007802 | 0.006505 | Uncalibrated ref threshold `~0.88` | — |
| **`E10_nested_tabular_stack`** | **0.028118** | **`+0.000197`** | 0.007265 | 0.001786 | `911 / 754 / 0.827662` | `1,459 / 1,260 / 0.863605` |
| **`E12_isotonic_nested_lgb`** | 0.028551 | `+0.000630` | 0.007304 | **0.000685** | `1 / 1 / 1.000000` | `2,639 / 2,233 / 0.846154` |
| **`E12b_platt_nested_stack`** | **0.028128** | **`+0.000207`** | **0.007254** | **0.001778** | `1,093 / 912 / 0.834401` | `1,316 / 1,137 / 0.863982` |

*\*Full decile entries for all 10 logged models are stored in [`calibration_metrics.json`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/full_protocol_a/calibration_metrics.json); high-confidence bins (`[0.0,0.1)` through `[0.9,1.0]`) for `E0`, `E5a`, `E5d`, `E10`, `E12`, `E12b` are summarized below.*

---

## 2. Reliability Bin Audit (`E0` vs `E5a` vs `E12` vs `E12b`)

### `E12_isotonic_nested_lgb` (`ECE = 0.000685` — `8.9x` Lower ECE than `E0`)
| Probability Bin | Count | Positives | Mean Predicted Prob | Empirical Positive Rate |
|---|---:|---:|---:|---:|
| `[0.0, 0.1)` | 92,877 | 261 | 0.002961 | 0.002810 |
| `[0.1, 0.2)` | 232 | 28 | 0.136288 | 0.120690 |
| `[0.2, 0.3)` | 26 | 5 | 0.245052 | 0.192308 |
| `[0.3, 0.4)` | 32 | 9 | 0.357023 | 0.281250 |
| `[0.4, 0.5)` | 82 | 22 | 0.454182 | 0.268293 |
| `[0.5, 0.6)` | 57 | 26 | 0.529777 | 0.456140 |
| `[0.6, 0.7)` | 71 | 39 | 0.654061 | 0.549296 |
| `[0.7, 0.8)` | 74 | 59 | 0.761534 | 0.797297 |
| `[0.8, 0.9)` | 2,639 | 2,233 | 0.851775 | 0.846154 |
| `[0.9, 1.0]` | 1 | 1 | 0.950000 | 1.000000 |

### `E12b_platt_nested_stack` (`ECE = 0.001778`, `Brier = 0.007254`)
| Probability Bin | Count | Positives | Mean Predicted Prob | Empirical Positive Rate |
|---|---:|---:|---:|---:|
| `[0.0, 0.1)` | 93,033 | 263 | 0.002733 | 0.002827 |
| `[0.1, 0.2)` | 146 | 25 | 0.139827 | 0.171233 |
| `[0.2, 0.3)` | 82 | 27 | 0.249343 | 0.329268 |
| `[0.3, 0.4)` | 61 | 34 | 0.345899 | 0.557377 |
| `[0.4, 0.5)` | 34 | 26 | 0.448227 | 0.764706 |
| `[0.5, 0.6)` | 51 | 34 | 0.553711 | 0.666667 |
| `[0.6, 0.7)` | 95 | 75 | 0.652365 | 0.789474 |
| `[0.7, 0.8)` | 180 | 150 | 0.760166 | 0.833333 |
| `[0.8, 0.9)` | 1,316 | 1,137 | 0.869341 | 0.863982 |
| `[0.9, 1.0]` | 1,093 | 912 | 0.915183 | 0.834401 |

---

## 3. Calibration Diagnostics & Operational Implications

1. **Class-Weight Distortion on Non-LGB Models:** `E6_nested_pruned_xgb` (`mean_pred = 0.074875`), `E7_nested_pruned_cb` (`0.073673`), `E8_nested_pruned_et` (`ECE = 0.076331`), and `E9a_nested_pruned_mlp` (`0.050594`) predict systematically above true `0.027921` prevalence due to class-reweighted/balanced objectives. Consequently, evaluating `F1 @ 0.50` severely penalizes `E8` (`0.759752`) and `E7` (`0.826589`) even though their underlying ranking quality (`PR-AUC 0.764–0.781`) is strong.
2. **Stacking Absorbs Log-Odds Mis-calibration:** Because `E10_nested_tabular_stack` operates in logit space and fits regularized `LogisticRegressionCV` against true `tr_m` targets, its raw meta-output is already near-perfectly calibrated (`mean_pred = 0.028118` vs `0.027921`, `ECE = 0.001786`), leaving only marginal gain from additional Platt scaling (`E12b`, `ECE = 0.001778`, `Brier = 0.007254`).
3. **Isotonic Calibration vs. Coarse Steps:** `E12_isotonic_nested_lgb` achieves the lowest global `ECE` (`0.000685`) and stabilizes `fold_honest_thresholds` tightly around `[0.51, 0.51, 0.51, 0.51, 0.47]` (`F1_FH = 0.853160` vs `0.850402` raw `E5a`), though isotonic plateaus compress top-decile resolution (`2,639` accounts in `[0.8, 0.9)`, `PR-AUC` shifting slightly `0.763671 -> 0.769441` compared to raw `E5a` foldwise plateaus).
