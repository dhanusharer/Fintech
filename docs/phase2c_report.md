# MULE-X — Phase 2C Engineering & Qualification Report
## Temporal Transformer Model Diagnostics, Scientific Evaluation & OOF Qualification

**Final Qualification Verdict:** **`PHASE 2C COMPLETE — QUALIFIED FOR OOF`**

---

## 1. Exact Reason for the Phase 2B Reported GBDT `1.0000` Result

The Phase 2B pilot runner ([`scripts/run_phase2b_pilot.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/scripts/run_phase2b_pilot.py)) did **not** run strict out-of-fold inference from the Fold-1 GBDT model (`models[0]`). Instead, it joined `data/serving/account_predictions.parquet` (`model_score`) onto the `32` Fold-1 validation accounts.

Inspection of [`scripts/retrain_leakage_free_ensemble.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/scripts/retrain_leakage_free_ensemble.py#L191-L206) and [`docs/serving_prediction_rebuild_report.md`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/docs/serving_prediction_rebuild_report.md) proved that `account_predictions.parquet` averages predictions across **all 5 CV fold models** (`0.60 * mean(lgb[0..4]) + 0.35 * mean(xgb[0..4]) + 0.05 * mean(cb[0..4])`, followed by power calibration `score**0.85`). Reconstructing this 5-fold serving formula matched `account_predictions.parquet` to a maximum absolute difference of **`1.98e-08`**.

Consequently, for every Fold-1 validation account in Phase 2B, **4 out of the 5 models averaged into `model_score` (Folds 2–5) had trained directly on that validation account (4/5 in-sample fold contamination)**:
- `ACCT_079132` (`is_mule=1`, Fold `1`): serving `model_score = 0.533881` vs **strict Fold-1 OOF (`models[0]`) = `0.036115`** (raw `0.020099`), placing it below `3` negative accounts in strict OOF evaluation (`ACCT_034911: 0.157815`, `ACCT_160574: 0.081094`, `ACCT_054712: 0.058796`).
- `ACCT_197932` (`is_mule=1`, Fold `1`): serving `model_score = 0.708109` vs **strict Fold-1 OOF (`models[0]`) = `0.338818`** (raw `0.279911`).

---

## 2. Exact-Cohort Recomputed GBDT & Comparator Metrics

Using explicit `account_id` alignment ([`evaluation_protocol.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/ml/temporal/evaluation_protocol.py)) and strict `models[0]` Fold-1 out-of-fold inference on the exact `32` Phase 2B validation accounts (`8` pos, `24` neg, `25.0%` prevalence):

| Model / Source (`N=32`, Fold `1` Exploratory Cohort) | AP | ROC-AUC | Status |
|---|---:|---:|---|
| Phase 2B Contaminated 5-Fold Serving Join (`account_predictions.parquet`) | 1.000000 | 1.000000 | Invalid comparator (4/5 in-sample fold leakage) |
| **Strict Fold-1 OOF Frozen `v7_GBDT_Ensemble` (`models[0]`)** | **0.965909** | **0.984375** | Valid strict OOF comparator on `N=32` |
| **`TemporalStatisticalBaseline`** (`64` train accts) | **0.625468** | **0.666667** | Valid Fold-1 comparator on `N=32` |
| **`HierarchicalTemporalTransformer`** (`v0` Pilot, `64` train accts) | **0.455435** | **0.520833** | Valid Fold-1 comparator on `N=32` |

*Full 5-fold population reconciliation:* Evaluating strict OOF GBDT (`models[f-1]` on validation Fold `f`) across all `96,091` train accounts (`2,683` pos, `2.792%` prev) matches [`models/model_registry.json`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/models/model_registry.json) to 5 decimal places: Fold-1 AP = `0.80374` (`AUC = 0.95838`, `N=19,228`, `519` pos), Fold-2 `0.68654`, Fold-3 `0.71240`, Fold-4 `0.74414`, Fold-5 `0.75880`, **Pooled OOF AP = `0.74630`, ROC-AUC = `0.95078`, Brier = `0.01235`**.

---

## 3. Transformer Pilot Diagnostics (`output/temporal_transformer_v0/`)

Inspecting the saved `checkpoint_best.pt` and tracing Epochs `0..5` with `seed=42` ruled out data corruption, NaN/Inf explosions, padding bugs, AMP collapse, or multi-chunk gradient domination:
- **Tensor Integrity:** Train chunks `(1177, 256, 41)` (`pad_frac = 0.0205`) and val chunks `(386, 256, 41)` (`pad_frac = 0.0313`) contained **`0` NaNs**, **`0` Infs**, **`0` empty chunks**, and `1.3162x` overlapping window duplication (`390,847 / 296,959`). OOV `<UNK>` rate was `0.0%` across all 8 categoricals in train and `<= 0.027%` (`mcc_code`) in val.
- **AMP & Gradient Flow:** `bfloat16` vs `float32` max abs validation logit delta was `0.001662`. Step gradient norms ranged `1.0414`–`2.0250`; single-chunk positive gradient (`event_embed = 7.794`, `classifier = 8.144`, `loss = 1.9849`) exceeded `56`-chunk negative gradient (`event_embed = 2.259`, `classifier = 2.962`, `loss = 0.7819`), confirming softmax MIL pooling prevents long accounts (`K=79`) from dominating gradients over `K=1` accounts.
- **True Cause of Collapse in Phase 2B (`0.4479–0.4923` scores, `best_epoch=1`):**
  1. **Insufficient Optimizer Steps in Warm-Start Plateau:** On `64` training accounts with `micro_batch_accounts=2` and `grad_accum_steps=4`, training performed only **`8` AdamW steps per epoch** (`40` steps before early stopping at Epoch 5). Logits stayed tightly clustered (`val_logit_mean = -0.1525`, `std = 0.0400`).
  2. **Forced Anchor Label/Length Confounder:** `10` of the `11` forced `TRAIN_ARCHETYPE_ANCHORS` in training were **negatives** (`label=0`), including all massive `4,038`–`15,148`-event accounts. Thus negatives averaged `19.88` chunks vs `13.94` for positives (`VAL`: `12.88` vs `9.62`), inducing a spurious chunk-count correlation (`corr(logit, num_chunks) = -0.6321` on val, `-0.3759` on train).

---

## 4. Statistical Baseline Recalculation (`N=32`)

Re-fitting `TemporalStatisticalBaseline` on the exact `64` Phase 2B train accounts and predicting on the `32` Fold-1 val accounts matched `val_predictions.parquet` to **`0.00000000`** max diff (`Train AP = 0.7569`, `AUC = 0.8893`; `Val AP = 0.6255`, `AUC = 0.6667`, `Prec@0.50 = 0.5000`, `Rec@0.50 = 0.6250`). Dominant standardized linear coefficients included `system_cp_ratio (+1.138)`, `events_per_day (-1.033)`, `rapid_in_out_24h_ratio (+1.030)`, `mean_log1p_abs_amount (+0.815)`, and `p95_log1p_abs_amount (+0.810)`.

---

## 5. Class Imbalance & Cohort-Sampling Analysis

- Full population prevalence across `96,091` train accounts is **`2.792%`** (`2,683` positives; Fold 1 = `2.699%`, `519 / 19,228`). Phase 2B sampled **`25.0%`** positives (`8 / 32`, `~9x` prevalence inflation), which mechanically raises Average Precision (`random baseline = 0.250` vs `0.0279`) and makes fixed `0.50` threshold metrics uncalibrated under `pos_weight=3.0` (`score_sigmoid` range `0.4479–0.4923`).
- Stage E therefore replaced anchor-skewed `N=96` sampling with an **unbiased customer-grouped `1,024`-account cohort (`12.50%` prev)** (`768` train across Folds `2..5`: `96` pos / `672` neg; `256` fresh Fold-1 val: `32` pos / `224` neg, **excluding all `32` Phase 2B exploratory accounts**), and also computed analytical prevalence reweighting down to `2.699%`.

---

## 6. Identified Data / Pipeline / Benchmarking Defects

1. **In-Sample Contaminated Benchmark Join (`run_phase2b_pilot.py`):** Joining `account_predictions.parquet` leaked 4/5 in-sample GBDT fold models onto validation accounts (`1.0000` vs strict OOF `0.9659`). Corrected in Phase 2C by [`evaluation_protocol.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/ml/temporal/evaluation_protocol.py) and `models[fold-1]` scoring.
2. **Anchor-Induced Length Skew (`run_phase2b_pilot.py`):** Hardcoding 10 negative long-history anchors into `TRAIN` skewed `neg_mean_chunks > pos_mean_chunks`, misleading early small-N MIL training.
3. **In-Memory Multi-Account Loader RAM Scaling (`sequence_builder.py`):** Loading `1,024` accounts simultaneously (`2,406,038` events) required **`1,749.87 s`** (`~29.2 min`) and **`3,180.72 MiB` traced Python heap (`~5.54 GB` OS working set)**, proving `1,024` accounts is the single-batch in-memory ceiling and `4,096+` accounts require streaming disk shards.
4. **Zero Architectural or Feature-Pipeline Defects:** All Phase 2A schemas, cutoff filtering, `Time2Vec`, Pre-LN Transformer blocks, padding-masked float32 `GatedMILPooling`, and gradient paths functioned cleanly once sufficient training steps and unbiased data were supplied.

---

## 7 & 8. Controlled Larger Experiment (Stage E) & One-Variable-at-a-Time Stabilization (Stage F)

All runs are saved separately under `output/temporal_transformer_experiments/` via [`run_phase2c_experiments.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/scripts/run_phase2c_experiments.py).

### Stage F — Inner Fold-2 Ablations (`581` Folds 3–5 train / `187` Fold-2 inner val, `14.97%` pos, Fold 1 untouched)

| Experiment ID | Variable Changed | Best Ep | TF Val AP | TF ROC-AUC | Stat Base AP | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|
| **`exp01_inner_baseline`** | **Baseline (`lr=3e-4, drop=0.15, accum=4, max_pw=10`)** | **7** | **0.90112** | **0.97226** | 0.48117 | 584.79 |
| `exp02_inner_lr_1e4` | `lr=1e-4` + `1` ep warmup | 8 | 0.72218 | 0.92037 | 0.48117 | 584.79 |
| `exp03_inner_dropout_030` | `dropout=0.30` | 8 | 0.85307 | 0.93194 | 0.48117 | 584.79 |
| `exp04_inner_grad_accum_1` | `grad_accum_steps=1` (eff batch `2`) | 1 | 0.29977 | 0.62691 | 0.48117 | 476.89 |
| `exp05_inner_unweighted_bce` | `max_pos_weight=1.0` | 4 | 0.90107 | 0.95317 | 0.48117 | 584.79 |

**Key Stabilization Insights:**
- At Epoch 1–2 (`~73–146` steps), `exp01_inner_baseline` exhibited the exact same flat plateau seen in Phase 2B (`val_ap = 0.3555 -> 0.4099`, `val_logit_std = 0.045 -> 0.114`). At Epoch 3 (`~219` steps), MIL attention broke symmetry sharply (`val_ap = 0.7680 -> 0.8876 -> 0.9011`), cleanly separating classes (neg mean logit `-4.819`, pos mean logit `+3.602`; `corr(logit, num_chunks) = -0.165`).
- Reducing effective batch size to `2` (`exp04_grad_accum_1`) collapsed learning (`0.2998 AP`, `best_epoch=1`), confirming gradient accumulation (`accum >= 4`, effective batch `8+`) is essential for stable positive-vs-negative MIL gradients under class imbalance.
- Baseline (`exp01`) outperformed all single-variable perturbations on inner Fold 2 (`0.9011 AP / 0.9723 AUC`), justifying **no architecture or hyperparameter changes** before Fold-1 evaluation.

### Stage E — Fresh Unseen Fold-1 Comparison (`exp06_stage_e_fold1_baseline`, `768` Folds 2–5 train / `256` fresh Fold-1 val, `12.50%` pos)

| Model (`N=256`, Fresh Fold-1 Accounts) | Val AP (`12.5%` prev) | Val ROC-AUC | Prec@0.50 | Rec@0.50 | Analytical `2.699%` Prev AP* |
|---|---:|---:|---:|---:|---:|
| `TemporalStatisticalBaseline` | 0.40525 | 0.73228 | 0.29310 | 0.53125 | 0.14888 |
| **Strict Fold-1 OOF `v7_GBDT_Ensemble`** | **0.87884** | **0.95787** | **0.93548** | **0.90625** | 0.67369 |
| **`HierarchicalTemporalTransformer` (`exp06`)** | **0.91006** | **0.98444** | 0.84375 | 0.84375 | **0.73716** |

*\*Analytical projection reweights the `224` unbiased Fold-1 negatives by `5.148x` to match Fold-1 population prevalence (`2.699%`); measured `v7_GBDT_Ensemble` AP across all `19,228` Fold-1 accounts is `0.80374`.*

- **`exp06` Trajectory & Provenance:** `best_epoch = 5`, `train_loss = 1.2029 -> 0.4301`, `val_ap = 0.6397 -> 0.91006`, `corr(label, num_chunks) = -0.1509`, `corr(tf_logit, num_chunks) = -0.1448` (no length shortcut), **`corr(tf_logit, strict_gbdt_oof) = 0.9013`** (strong agreement derived purely from event sequences), `peak_gpu_vram_allocated_mb = 478.81 MiB`, `checkpoint_reload_max_abs_logit_diff = 0.0`.
- **Calibration Note:** `transformer_score_sigmoid` remains an uncalibrated research score; `Brier` and `ECE` are programmatically withheld (`is_calibrated_probability=False`) until out-of-fold calibration (e.g. isotonic/Platt on OOF logits) is fitted.

---

## 9. Per-Fold Evaluation Methodology (Stage G)

Defined cleanly in [`src/ml/temporal/evaluation_protocol.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/ml/temporal/evaluation_protocol.py):
1. Preserve the frozen 5-fold `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped strictly by `customer_id` (`manifest_sha256: 65c6de2a87b61b6143c7b666c48de7985be31b11bcb58a81f45cd1af8dda1554`).
2. Keep `FoldLocalEventPreprocessor` (scalers + dynamic vocabularies) and `pos_weight` fitted strictly inside each fold's 4 training folds; zero `test_accounts` exposure.
3. Produce exactly one prediction per account (`account_id`-joined; duplicate/missing IDs raise errors).
4. Report per-fold AP, per-fold ROC-AUC, mean/std fold variability, pooled 96,091-account OOF AP/AUC, positive prevalence (`~2.79%`), operating-point precision/recall without threshold tuning on the same evaluation fold, and 10-bin equal-width ECE/Brier **only after strict out-of-fold probability calibration**.

---

## 10. Compute & Storage Requirements for Full 5-Fold OOF (`96,091` accounts)

Measured on RTX 3050 Laptop GPU (`4,096 MiB` VRAM, `C:` drive `33.39 GiB` free; total Phase 2C experiment footprint = `466.4 MB` across 6 runs + 430.8 MB cache):
- **GPU Training Throughput:** `47.1 s/epoch` for `768` accounts at **`478.81 MiB`** peak VRAM. Scaling linearly (`100x` to `~76,873` training accounts/fold) projects **`~78 min/epoch`** (`~6.5–10 hours/fold` for `5–8` epochs -> **`~33–50 hours` for all 5 folds**) well inside `4 GB` VRAM (`~480–850 MiB`).
- **Critical Memory & I/O Prerequisite (Observed):** Unsharded in-memory loading took **`1,749.87 s`** (`~29.2 min`) and **`5.54 GB` OS RAM** for `1,024` accounts (`~2,349` events/acct). Unsharded loading of `96,091` accounts (`~225.8M` events, `~1.19M` chunks) would OOM (`>300 GB` RAM) and consume `~29.9 GB` raw uncompressed float16/int16 chunk tensors vs **`33.39 GiB` free disk**.
- **Required Pre-OOF Operational Design:** Materialize **streaming Zstd-compressed fold-sharded memmap/Parquet chunk shards** in batches of `256–512` accounts (~`8–12 GB` compressed disk across all `96,091` accounts, `< 2 GB` peak RAM), rather than loading raw frames in-memory.

---

## 11. Complete Test Results (Post-Final-Edit)

| Suite / Environment | Command | Result |
|---|---|---|
| **PyTorch/CUDA + Pipeline Suite (`.venv-phase2b`)** | `.\.venv-phase2b\Scripts\python.exe -m pytest tests/test_phase2a_temporal_pipeline.py tests/test_phase2b_temporal_transformer.py tests/test_phase2c_evaluation_protocol.py tests/test_phase2c_transformer_diagnostics.py -v --tb=short` | **`18 passed`** (`0 failed, 0 skipped`) in `58.12s` |
| **Full Base Backend Suite** | `& "...python.exe" -m pytest --ignore=tests/test_phase2b_temporal_transformer.py --ignore=tests/test_phase2c_transformer_diagnostics.py -q --tb=short` | **`318 passed`** (`0 failed, 0 skipped`) in `188.01s` |
| **Protected Artifacts & Governance** | `& "...python.exe" scripts/phase1c_eval_diagnostics.py --skip-data` | **`PASS`** (`11/11` SHA-256 matched) |

New Stage J tests cover: exact `account_id` alignment & uniqueness ([`test_phase2c_evaluation_protocol.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/tests/test_phase2c_evaluation_protocol.py)), strict GBDT OOF vs 5-fold serving mismatch ([`test_phase2c_gbdt_oof.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/tests/test_phase2c_gbdt_oof.py)), calibration gating, Stage H OOF gate, account-vs-chunk loss isolation, padding mask invariance, end-to-end gradient flow, score spread diagnostics, deterministic checkpoint reload & repeat inference, zero label/cutoff leakage, and fold-local preprocessing ([`test_phase2c_transformer_diagnostics.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/tests/test_phase2c_transformer_diagnostics.py)).

---

## 12. Protected Artifact Hash Verification

`scripts/phase1c_eval_diagnostics.py --skip-data` returned **`status: PASS`**, **`verified_count: 11 / 11`** (`missing: []`, `mismatches: []`), zero rescoring (`ml_model_rescored: false`), and `output/temporal_transformer_v0/` timestamps remain strictly unchanged from Phase 2B.

---

## 13. Qualification Decision & Operational Next Step (Stage H Gate)

Programmatic Stage H gate evaluation (`evaluate_stage_h_oof_gate`) returned **`qualified_for_full_oof: true`** across all 8 engineering & empirical criteria (`strict_gbdt_oof_verified`, `zero_label_cutoff_leakage`, `account_level_loss_verified`, `zero_customer_fold_overlap`, `checkpoint_reload_deterministic`, `vram_sustainable: 478.81 / 4096 MiB`, `exceeds_prevalence_baseline`, `exceeds_statistical_baseline: 0.9101 vs 0.4052 AP`, matching strict Fold-1 OOF GBDT `0.8788 AP / 0.9579 AUC` on the identical 256-account validation cohort).

**Recommendation:** Qualify `HierarchicalTemporalTransformer` (`temporal_transformer_v0` config) for full 5-fold OOF training **only via a streaming disk-sharded tensor pipeline** (~`8–12 GB` compressed shards, ~`33–50 h` GPU runtime, or run Fold 1 full `96,091` accounts first as an operational milestone before Folds 2–5). Keep `v7_GBDT_Ensemble` frozen in production (`no promotion`).

---

## 14. Remaining Scientific Limitations

1. **No Untouched Labelled Holdout:** All evaluation uses internal customer-grouped 5-fold CV over `train_labels` (`96,091` accounts); `test_accounts` remain unlabelled and untouched, and post-July 2025 prospective performance is unverified.
2. **Enriched Prevalence (`12.5%` / `15.0%`) in `exp01..exp06`:** Controlled cohort experiments boosted positive rate (`4.5–5.4x` vs `2.79%`) so `28–32` validation positives exist; natural-prevalence `2.79%` AP across full Fold 1 (`19,228` accounts) will only be measured exactly after streaming full-fold OOF execution.
3. **Uncalibrated Output Scores:** `score_sigmoid` under `pos_weight=7.0` reflects weighted decision boundaries rather than true posterior probabilities; nested out-of-fold calibration is required after full 5-fold OOF generation.
4. **343 Cross-Split Customers:** `343` customer IDs span `train_labels` and `test_accounts` per Phase 2A manifest (`shared_customer_ids_train_test`); customer-grouped CV isolates splits cleanly inside `train_labels` only.

---

**PHASE 2C COMPLETE — QUALIFIED FOR OOF**
