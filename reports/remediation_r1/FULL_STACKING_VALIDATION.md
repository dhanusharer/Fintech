# MULE-X — R1: Strictly Nested Stacking Validation (`E10` & Exploratory `E10b`)

**Protocol:** `"2-level nested StratifiedGroupKFold (5 outer x 4 inner) + StratifiedGroupKFold(3) meta-CV"`  
**Source Data:** [`experiment_manifest.json`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/full_protocol_a/experiment_manifest.json), [`aggregate_metrics.json`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/full_protocol_a/aggregate_metrics.json), [`full_r1_runner.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/full_r1_runner.py)

---

## 1. Two-Level Nested Stacking Architecture (Leakage Eliminated)

Unlike historical Protocol A v2 (where `LogisticRegressionCV` was fitted directly across all `96,091` outer OOF rows), R1 constructs `E10_nested_tabular_stack` strictly inside each outer training partition `tr_m`:

1. **Base Feature Matrix Inside Each Inner Split `(itr -> iva)` (4 splits per outer fold = `20` base-model pipelines):**
   - Rebuilds Module N (`25` cols) & Module O (`15` cols) strictly on `itr`, merges onto `tr_base_sub`, and runs `fold_strict_prune` (`corr_threshold=0.992`) inside `itr`.
   - Trains 5 heterogeneous base families (`E5a` LightGBM, `E6` XGBoost, `E7` CatBoost, `E8` ExtraTrees, `E9a` CUDA ResMLP) with grouped early stopping inside `itr`, producing genuinely out-of-fold inner meta-features `in_oof_{lgb,xgb,cb,et,mlp}` over `tr_m`.
2. **Grouped & Stratified Meta-CV (`StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)`):**
   - Replaces unstratified `GroupKFold(3)` so every meta-CV fold simultaneously maintains `0` customer-group overlap and balanced `~2.7%–2.9%` positive prevalence (`preflight_r1.json`).
   - Fits `LogisticRegressionCV(Cs=10, cv=sgkf_meta, max_iter=500, random_state=42)` on `logit(in_oof_*)` (`Z_tr`) purely against `y_tr`, then evaluates once on `Z_va = logit(va_*)` (where `va_*` comes from outer `tr_m -> va_m` base models).
3. **Strict Inner Meta-OOF for Thresholds & Platt Calibration (`E12b`):**
   - Fits per-`sgkf_meta`-split `LogisticRegression(C=meta.C_[0])` across `Z_tr` to produce `in_meta_oof` over `tr_m` without touching `va_m`.

---

## 2. Per-Fold `E10` Meta-Learner Coefficients & Regularization

Inputs are logit-transformed probabilities `[LGB, XGB, CB, ET, MLP]`:

| Outer Fold | Chosen `C` | Intercept | `LGB` | `XGB` | `CB` | `ET` | `MLP` | Outer Fold AUC | Outer Fold PR-AUC | Outer Fold `F1_FH` (thr) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `0.000774` | `-1.41183` | `0.28311` | `0.20949` | `0.19164` | `0.11805` | `0.21315` | 0.954690 | 0.831244 | 0.868246 (`0.23`) |
| 2 | `0.005995` | `-1.22037` | `0.39869` | `0.33683` | `0.17202` | `0.07260` | `0.14653` | 0.940953 | 0.727391 | 0.838537 (`0.30`) |
| 3 | `0.005995` | `-1.11157` | `0.47591` | `0.24253` | `0.19144` | `0.06418` | `0.13517` | 0.952191 | 0.748523 | 0.859535 (`0.29`) |
| 4 | `0.005995` | `-1.15344` | `0.44494` | `0.21410` | `0.16422` | `0.08739` | `0.16863` | 0.954885 | 0.770087 | 0.857668 (`0.29`) |
| 5 | `0.046416` | `-1.00088` | `0.53028` | `0.25360` | `0.16997` | `-0.01769` | `0.13795` | 0.958845 | 0.791352 | 0.865721 (`0.23`) |

---

## 3. Meta-Stack vs. Individual Base Learners & Exploratory `E10b`

| Model | Role | ROC-AUC | PR-AUC | Brier | ECE (10-bin) | `F1 @ 0.50` | `F1 (Fold-Honest)` | `TP / FP / FN` (FH) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `E5a_nested_pruned_lgb` | Base LGB | 0.954228 | 0.763671 | 0.007422 | 0.002889 | 0.853769 | 0.850402 | `2,379 / 533 / 304` |
| `E6_nested_pruned_xgb` | Base XGB | 0.955501 | **0.783941** | 0.010335 | 0.046954 | 0.843816 | 0.848375 | `2,350 / 507 / 333` |
| `E7_nested_pruned_cb` | Base CB | 0.953607 | 0.781099 | 0.011272 | 0.045751 | 0.826589 | 0.847795 | `2,345 / 504 / 338` |
| `E8_nested_pruned_et` | Base ET | 0.953213 | 0.764247 | 0.017666 | 0.076331 | 0.759752 | 0.842412 | `2,312 / 494 / 371` |
| `E9a_nested_pruned_mlp` | Base ResMLP | 0.950102 | 0.765242 | 0.012243 | 0.022672 | 0.793883 | 0.838391 | `2,293 / 494 / 390` |
| **`E10_nested_tabular_stack`** | Strictly nested 5-model stack | 0.952081 | 0.769573 | 0.007265 | **0.001786** | 0.851708 | **0.857917** | **`2,376 / 480 / 307`** |
| `E9b_conserved_transformer_ref` | Frozen 2D2 OOF ref | 0.951398 | 0.765911 | 0.007802 | 0.006505 | 0.860635 | 0.860431 | `2,355 / 436 / 328` |
| **`E10b_nested_plus_conserved_tx`** *(exploratory)* | 5-model stack + conserved TX logit | 0.952561 | 0.768536 | **0.007031** | 0.001810 | 0.859036 | **0.866426** | **`2,400 / 457 / 283`** |

### Key Conclusions
1. **Honest Calibration & F1 Win Over Every Single Unweighted Base Learner:** Even without `E5d` sample weights or Transformer features, `E10_nested_tabular_stack` outperforms every individual uncalibrated base family on `Brier` (`0.007265`), `ECE` (`0.001786`), and fold-honest `F1` (`0.857917`), cutting false positives cleanly below `E5a` (`533 -> 480`) while holding `2,376` true positives.
2. **Why `E6`/`E7` Have Higher Aggregate PR-AUC Than Linear Logit `E10`:** Linear `LogisticRegressionCV` optimizes log-loss across all five logits (including weaker/noisier `E8` ExtraTrees and `E9a` MLP, where `E8` coefficient shrunk to `-0.01769` on Fold 5), which strongly minimizes `Brier` (`0.007265`) and `ECE` (`0.001786`), whereas rank/precision-recall near the extreme top tail slightly favors `E6` (`0.783941`) and `E5d` (`0.779407`). Replacing linear meta-features with pruned/cleanlab `E5d` + gradient-boosted/constrained meta weights is a clear candidate for authorized Protocol B / Optuna tuning.
3. **Strong Transformer Complementarity (`E10b`):** Adding `logit(temporal_transformer_score)` in exploratory `E10b` lowered `Brier` further to **`0.007031`**, pushed recall to **`89.4521%` (`2,400 TP`, `283 FN`)** and lifted `F1_FH` to **`0.866426`** (`+0.0085` over `E10`, `+0.0060` over `E9b` alone).
