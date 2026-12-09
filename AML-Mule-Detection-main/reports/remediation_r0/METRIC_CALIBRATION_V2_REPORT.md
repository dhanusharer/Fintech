# MULE-X — Remediation R0 Metric, Calibration & Statistical Uncertainty Report

## 1. Metric & Threshold Separation ([nested_runner.py](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/nested_runner.py#L71-L154))
- **`f1_fixed_050` / `f1_fixed_046`:** Evaluated strictly with constant thresholds `0.50` / `0.46` (zero threshold tuning).
- **`f1_fold_honest` (Recommended Unbiased F1):** For every outer fold `f`, optimal F1 threshold is swept `[0.05..0.95]` strictly using **training fold inner-OOF predictions** (`in_oof_lgb`, `in_oof_xgb`, `in_oof_cb`, `in_oof_et`, `in_oof_mlp`, or `in_meta_oof`), then applied untouched to held-out `va_m`.
- **`f1_oof_tuned_BIASED_UPPER_BOUND`:** Reported solely for audit transparency (`NEVER` used for model selection).

---

## 2. Calibration Audit (Inner-OOF Fit -> Untouched Outer `va_m`)

| Estimator / Calibrator | Fit Scope | `Brier` | `ECE (10-bin)` | Audit Assessment |
|---|---|---:|---:|---|
| `E0_nested_128_lgb` | Outer `tr_m` | `0.030699` | `0.012025` | Baseline benchmark on 5k pilot. |
| `E5a_nested_pruned_lgb` | Outer `tr_m` | `0.021677` | `0.008295` | `-29.4%` Brier reduction over `E0`. |
| `E6_nested_pruned_xgb` | Outer `tr_m`, `spw=10.0` | `0.031805` | `0.072460` | Expects base-rate inflation (`spw=10`); corrected via logit transform before `E10`. |
| `E7_nested_pruned_cb` | Outer `tr_m`, `spw=10.0` | `0.031143` | `0.063866` | Expects base-rate inflation (`spw=10`); corrected via logit transform before `E10`. |
| `E10_nested_tabular_stack` | Inner-OOF Logits + `GKF(3)` | `0.021462` | `0.006882` | Well calibrated directly (`F1_FH = 0.908360`). |
| **`E12_isotonic_nested_lgb`** | **`IsotonicRegression` on `in_oof_lgb`** | `0.021933` | **`0.004097`** | **Lowest ECE** (`2.9x` lower than `E0`); strictly nested. |
| **`E12b_platt_nested_stack`** | **`Platt` on `in_meta_oof` logits** | `0.021314` | **`0.004229`** | Matches Isotonic ECE with smooth parametric calibration. |

---

## 3. Customer-Cluster Bootstrap Uncertainty (`B = 500`, `4,987` Customer Clusters, [bootstrap_v3_pilot.json](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/bootstrap_v3_pilot.json))

Note: Below values are customer-cluster bootstrap 95% confidence intervals and empirical exceedance proportions over the `5,000`-account R0 nested pilot (historical Protocol A 500-bootstrap in `audit_findings_pa.json` remains preserved). Proportions are **not** formal parametric p-values.

| Candidate vs `E0_nested_128_lgb` | $\Delta$ ROC-AUC Mean | 95% CI (AUC) | `Prop(ΔAUC>0)` | $\Delta$ PR-AUC Mean | 95% CI (AP) | `Prop(ΔAP>0)` |
|---|---:|---|---:|---:|---|---:|
| **`E3_nested_flow_ch_geo_bal`** | `+0.009920` | `[+0.003346, +0.016309]` | `1.000` | `+0.020407` | `[+0.006854, +0.032629]` | `0.998` |
| `E4a_nested_static_graph` | `+0.006964` | `[-0.000184, +0.014423]` | `0.972` | `+0.019231` | `[+0.003434, +0.034722]` | `0.992` |
| **`E4b_nested_static_plus_NO`** | `+0.008565` | `[+0.002526, +0.014567]` | `0.998` | `+0.019633` | `[+0.006183, +0.031757]` | `1.000` |
| `E5a_nested_pruned_lgb` | `+0.003569` | `[-0.002813, +0.009973]` | `0.864` | `+0.018676` | `[+0.004434, +0.032692]` | `0.996` |
| **`E5d_nested_cleanlab_lgb`** | `+0.007980` | `[+0.000860, +0.014903]` | `0.984` | **`+0.023641`** | `[+0.010460, +0.037367]` | `1.000` |
| `E7_nested_pruned_cb` | `+0.002863` | `[-0.003267, +0.009052]` | `0.832` | `+0.020891` | `[+0.009337, +0.033417]` | `1.000` |
| `E10_nested_tabular_stack` | `+0.001240` | `[-0.006247, +0.008622]` | `0.626` | `+0.014419` | `[-0.000180, +0.030749]` | `0.972` |
| `E10b_nested_plus_conserved_tx` | `+0.001833` | `[-0.004327, +0.007947]` | `0.716` | `+0.018254` | `[+0.003119, +0.031509]` | `0.990` |

**Honest Interpretation:** Even under full 2-level nested evaluation on `5,000` accounts, PR-AUC improvements over `E0` (`+0.0187` to `+0.0236`) remain statistically consistent (`95%` CI cleanly above zero for `E3`, `E4a`, `E4b`, `E5a`, `E5d`, `E7`). Note `E10_nested_tabular_stack` matches `E5a` in Fold-Honest F1 (`0.9084`) while slight MLP/ET/XGB noise on `4k` inner slices leaves its `E10` CI spanning zero in pilot scale (`n=5,000` -> full corpus `n=96,091` awaits explicit approval).
