# MULE-X — R1: Full-Corpus Model Comparison (`96,091` Accounts)

**Cohort:** `96,091` training accounts (`2,683` positives = `2.7921%`, `95,820` customer clusters)  
**Source Data:** [`aggregate_metrics.json`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/full_protocol_a/aggregate_metrics.json), [`fold_metrics.csv`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/full_protocol_a/fold_metrics.csv)  
**Policy Note:** `E11_rank_avg` is `EXCLUDED_FROM_STANDARD_DEPLOYMENT_COMPARISON_DUE_TO_TRANSDUCTIVE_COHORT_DEPENDENCE`.

---

## 1. Master Strictly Nested Benchmark Table (16 Experiments)

> Threshold discipline: **`F1_050`** uses fixed `0.50`; **`F1_046`** uses production reference `0.46`; **`F1_FH`** uses strictly fold-honest thresholds selected inside outer `tr_m`; **`F1_UB`** (`oof_opt_threshold_BIASED_UPPER_BOUND`) is shown purely as a biased upper bound and never used for model selection.

| Experiment | Feats / Fold | ROC-AUC | PR-AUC | Brier | ECE (10-bin) | F1 @ 0.50 | F1 @ 0.46 | F1 (Fold-Honest) | P_FH / R_FH | F1 (Biased UB) | Runtime (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E0_nested_128_lgb` | 128 | 0.950893 | 0.732204 | 0.010162 | 0.006130 | 0.791232 | 0.793030 | 0.792352 | 0.761071 / 0.826314 | 0.793066 | 210.96 |
| `E3_nested_flow_ch_geo_bal` | 547 | 0.955786 | 0.756376 | 0.007703 | 0.003202 | 0.848000 | 0.847378 | 0.847414 | 0.828409 / 0.867313 | 0.849005 | 327.21 |
| `E4a_nested_static_graph` | 781 | 0.953794 | 0.770869 | 0.007510 | 0.002694 | 0.851744 | 0.852186 | 0.851485 | 0.823468 / 0.881476 | 0.852607 | 414.42 |
| `E4a_plus_modN_nested_lgb` | 806 | 0.953446 | 0.766651 | 0.007495 | 0.002970 | 0.851778 | 0.851852 | 0.850282 | 0.830490 / 0.871040 | 0.851980 | 396.99 |
| `E4b_nested_static_plus_NO` | 821 | 0.952075 | 0.774150 | 0.007444 | 0.002831 | 0.853663 | 0.852287 | 0.852823 | 0.833986 / 0.872531 | 0.853920 | 1460.57 |
| `E5a_nested_pruned_lgb` | 685–696 | 0.954228 | 0.763671 | 0.007422 | 0.002889 | 0.853769 | 0.854506 | 0.850402 | 0.816964 / 0.886694 | 0.854506 | 358.78 |
| **`E5d_nested_cleanlab_lgb`** | 685–696 | **0.955908** | 0.779407 | 0.007323 | 0.002716 | 0.850843 | 0.853240 | **0.860098** | 0.838048 / 0.883340 | 0.860098 | 350.16 |
| **`E6_nested_pruned_xgb`** | 685–696 | 0.955501 | **0.783941** | 0.010335 | 0.046954 | 0.843816 | 0.841217 | 0.848375 | 0.822541 / 0.875885 | 0.849640 | 382.94 |
| `E7_nested_pruned_cb` | 685–696 | 0.953607 | 0.781099 | 0.011272 | 0.045751 | 0.826589 | 0.819142 | 0.847795 | 0.823096 / 0.874022 | 0.848058 | 311.73 |
| `E8_nested_pruned_et` | 685–696 | 0.953213 | 0.764247 | 0.017666 | 0.076331 | 0.759752 | 0.723752 | 0.842412 | 0.823949 / 0.861722 | 0.843865 | 74.72 |
| `E9a_nested_pruned_mlp` | 685–696 | 0.950102 | 0.765242 | 0.012243 | 0.022672 | 0.793883 | 0.783877 | 0.838391 | 0.822748 / 0.854640 | 0.839273 | 501.38 |
| `E9b_conserved_transformer_ref` | 1 | 0.951398 | 0.765911 | 0.007802 | 0.006505 | **0.860635** | 0.860478 | 0.860431 | 0.843784 / 0.877749 | 0.860903 | 0.00 |
| `E10_nested_tabular_stack` | 5 | 0.952081 | 0.769573 | 0.007265 | 0.001786 | 0.851708 | 0.852459 | 0.857917 | 0.831933 / 0.885576 | 0.859367 | 5914.07 |
| **`E10b_nested_plus_conserved_tx`** *(exploratory)* | 6 | 0.952561 | 0.768536 | **0.007031** | 0.001810 | 0.859036 | **0.860504** | **0.866426** | 0.840042 / 0.894521 | **0.868081** | 0.00 |
| **`E12_isotonic_nested_lgb`** | 1 | 0.952643 | 0.769441 | 0.007304 | **0.000685** | 0.853575 | 0.852755 | 0.853160 | 0.829577 / 0.878122 | 0.854390 | 0.00 |
| `E12b_platt_nested_stack` | 1 | 0.952218 | 0.770802 | 0.007254 | 0.001778 | 0.851975 | 0.853093 | 0.858283 | 0.836280 / 0.881476 | 0.859573 | 0.00 |

---

## 2. Confusion Matrices (`@ Fold-Honest Threshold` and `@ 0.50`)

Total positives = `2,683`, negatives = `93,408` (`N = 96,091`):

| Experiment | Fold-Honest Thresholds (`F1..F5`) | FH `TN / FP / FN / TP` | `@ 0.50` `TN / FP / FN / TP` | Net FP Reduction vs `E0` (FH) | Net TP Gain vs `E0` (FH) |
|---|---|---:|---:|---:|---:|
| `E0_nested_128_lgb` | `[0.49, 0.46, 0.48, 0.48, 0.48]` | `92,712 / 696 / 466 / 2,217` | `92,727 / 681 / 481 / 2,202` | — | — |
| `E3_nested_flow_ch_geo_bal` | `[0.54, 0.54, 0.54, 0.42, 0.54]` | `92,926 / 482 / 356 / 2,327` | `92,923 / 485 / 351 / 2,332` | `-214` | `+110` |
| `E4b_nested_static_plus_NO` | `[0.51, 0.51, 0.52, 0.54, 0.53]` | `92,942 / 466 / 342 / 2,341` | `92,938 / 470 / 335 / 2,348` | `-230` | `+124` |
| `E5a_nested_pruned_lgb` | `[0.34, 0.29, 0.48, 0.42, 0.34]` | `92,875 / 533 / 304 / 2,379` | `92,936 / 472 / 333 / 2,350` | `-163` | `+162` |
| **`E5d_nested_cleanlab_lgb`** | `[0.25, 0.25, 0.25, 0.25, 0.25]` | **`92,950 / 458 / 313 / 2,370`** | `92,990 / 418 / 387 / 2,296` | **`-238`** | **`+153`** |
| `E6_nested_pruned_xgb` | `[0.65, 0.64, 0.64, 0.59, 0.72]` | `92,901 / 507 / 333 / 2,350` | `92,819 / 589 / 295 / 2,388` | `-189` | `+133` |
| `E7_nested_pruned_cb` | `[0.69, 0.65, 0.67, 0.75, 0.68]` | `92,904 / 504 / 338 / 2,345` | `92,684 / 724 / 283 / 2,400` | `-192` | `+128` |
| `E8_nested_pruned_et` | `[0.68, 0.66, 0.67, 0.67, 0.66]` | `92,914 / 494 / 371 / 2,312` | `92,196 / 1,212 / 297 / 2,386` | `-202` | `+95` |
| `E9a_nested_pruned_mlp` | `[0.90, 0.88, 0.88, 0.85, 0.86]` | `92,914 / 494 / 390 / 2,293` | `92,463 / 945 / 295 / 2,388` | `-202` | `+76` |
| `E9b_conserved_transformer_ref` | `[0.88, 0.71, 0.71, 0.88, 0.88]` | `92,972 / 436 / 328 / 2,355` | `92,968 / 440 / 324 / 2,359` | `-260` | `+138` |
| `E10_nested_tabular_stack` | `[0.23, 0.30, 0.29, 0.29, 0.23]` | `92,928 / 480 / 307 / 2,376` | `92,982 / 426 / 377 / 2,306` | `-216` | `+159` |
| **`E10b_nested_plus_conserved_tx`** | `[0.10, 0.11, 0.19, 0.10, 0.14]` | **`92,951 / 457 / 283 / 2,400`** | `92,991 / 417 / 349 / 2,334` | **`-239`** | **`+183`** |
| `E12_isotonic_nested_lgb` | `[0.51, 0.51, 0.51, 0.51, 0.47]` | `92,924 / 484 / 327 / 2,356` | `92,924 / 484 / 325 / 2,358` | `-212` | `+139` |
| `E12b_platt_nested_stack` | `[0.28, 0.32, 0.28, 0.30, 0.28]` | `92,945 / 463 / 318 / 2,365` | `92,981 / 427 / 375 / 2,308` | `-233` | `+148` |

---

## 3. Fold-to-Fold Dispersion (`fold_roc_auc_mean ± std`, `fold_pr_auc_mean ± std`)

| Experiment | Fold ROC-AUC Mean ± Std | Fold PR-AUC Mean ± Std | Min–Max Fold ROC-AUC | Min–Max Fold PR-AUC |
|---|---:|---:|---:|---:|
| `E0_nested_128_lgb` | `0.951495 ± 0.008009` | `0.736750 ± 0.040597` | `0.938488 – 0.957959` | `0.683774 – 0.788816` |
| `E3_nested_flow_ch_geo_bal` | `0.956620 ± 0.005406` | `0.766222 ± 0.045629` | `0.948141 – 0.962586` | `0.708307 – 0.815626` |
| `E4a_nested_static_graph` | `0.954081 ± 0.008046` | `0.778703 ± 0.033419` | `0.941614 – 0.962323` | `0.728531 – 0.809787` |
| `E4b_nested_static_plus_NO` | `0.952562 ± 0.005260` | `0.774178 ± 0.027803` | `0.946799 – 0.960380` | `0.739720 – 0.804010` |
| `E5a_nested_pruned_lgb` | `0.955701 ± 0.006755` | `0.770968 ± 0.036618` | `0.944801 – 0.961929` | `0.725518 – 0.791754` (`F1=0.812550`) |
| `E5d_nested_cleanlab_lgb` | `0.955565 ± 0.005885` | `0.779610 ± 0.032289` | `0.947666 – 0.964229` | `0.739998 – 0.822707` |
| `E6_nested_pruned_xgb` | `0.955890 ± 0.006271` | `0.774219 ± 0.033259` | `0.948030 – 0.964621` | `0.729836 – 0.804502` |
| `E7_nested_pruned_cb` | `0.952932 ± 0.008431` | `0.773773 ± 0.042626` | `0.938894 – 0.959717` | `0.718375 – 0.817926` |
| `E8_nested_pruned_et` | `0.953608 ± 0.005505` | `0.767246 ± 0.036843` | `0.944442 – 0.958544` | `0.723919 – 0.815323` |
| `E9a_nested_pruned_mlp` | `0.950031 ± 0.006167` | `0.769249 ± 0.036287` | `0.939065 – 0.953786` | `0.726725 – 0.821860` |
| `E9b_conserved_transformer_ref` | `0.951580 ± 0.006185` | `0.769049 ± 0.031050` | `0.940721 – 0.956120` | `0.739165 – 0.809239` |
| `E10_nested_tabular_stack` | `0.952313 ± 0.006782` | `0.773719 ± 0.040045` | `0.940953 – 0.958845` | `0.727391 – 0.831244` |
| `E10b_nested_plus_conserved_tx` | `0.953624 ± 0.007197` | `0.774169 ± 0.036424` | `0.941589 – 0.960008` | `0.728623 – 0.818243` |
| `E12_isotonic_nested_lgb` | `0.954968 ± 0.006243` | `0.773597 ± 0.026449` | `0.944759 – 0.959755` | `0.731812 – 0.799481` |

---

## 4. Analytical Takeaways

1. **Removing Outer ES Leakage Fixed Tree Overfitting:** On pooled full-corpus Protocol A v2 (where `va_m` was passed directly to `early_stopping`), XGBoost (`E6`) had severe calibration drift (`ECE ~0.31`) and depressed PR-AUC (`~0.758`). Under strict inner-split ES, `E6` stopped early (`54–99` trees) and surged to **`0.783941` PR-AUC** (best single model overall).
2. **Cleanlab Strictly Inside `tr_m` Holds Up at Full Scale (`E5d`):** Downweighting only `519 ± ~20` noisy training accounts per fold (`2.79%` unresampled prevalence, zero post-cutoff rules) lifted `E5a` from `0.954228 / 0.763671` to **`0.955908` ROC-AUC / `0.779407` PR-AUC / `0.860098` `F1_FH`**, cutting `E0` false positives by **`34.2%`** (`696 -> 458`) while capturing **`+153` true mules**.
3. **Tabular + Temporal Transformer Complementarity (`E10b`):** Combining the nested 5-model tabular meta-space with the conserved Phase 2D2 Transformer signal achieves the highest operational accuracy (`F1_FH = 0.866426`, `Brier = 0.007031`, `2,400 TP` / `457 FP`), confirming non-redundant sequence-vs-tabular signal for later authorized Protocol B evaluation.
