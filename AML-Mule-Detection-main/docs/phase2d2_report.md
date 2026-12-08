# MULE-X — Phase 2D2 Engineering & Execution Report
## Full-Corpus Temporal Transformer Training & Five-Fold Out-of-Fold Evaluation

**Final Status:** **`PHASE 2D2 COMPLETE`**

> **Executive Summary:** All **5 customer-grouped outer folds** of `HierarchicalTemporalTransformer` (`596,163` parameters, `d_model=128`, `n_heads=4`, `n_layers=3`, `256`-event chunks, stride `192`) completed sequentially across the full **96,091-account** compressed temporal sequence store ([`data/temporal_sequences_v1/`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/data/temporal_sequences_v1/manifest.json); `376` Zstd shards, `237,808,380` retained events, `1,256,007` chunks, `9.833 GiB`). Strict out-of-fold evaluation across **96,091 unique accounts** (`2,683` positives, prevalence `0.027921`) achieved **Pooled AP = `0.765911`** (**Mean Fold AP = `0.769049 ± 0.031050`**) and **Pooled ROC-AUC = `0.951398`** (**Mean Fold ROC-AUC = `0.951581 ± 0.006185`**), outperforming the aligned frozen 5-fold GBDT OOF baseline (**Pooled AP = `0.746302`**, **Mean Fold AP = `0.741126 ± 0.044853`**, **Pooled ROC-AUC = `0.950779`**) by **`+0.019608` Pooled AP** (`+0.027923` Mean Fold AP) on raw chronological transaction sequences alone. All **22** isolated PyTorch/OOF tests, **320** base backend tests, and **11/11** protected artifact SHA-256 checks passed after all code edits and training runs.

---

## 1. Environment & Resource Constraints

Measured on Windows 11 (`x64`):
- **System RAM / Storage:** `15.82 GiB` physical RAM; **`21.40 GiB` free disk** on `C:` after completing all 5 folds and strict OOF outputs.
- **GPU & Runtime:** `NVIDIA GeForce RTX 3050 Laptop GPU` (`4,096 MiB` total VRAM), isolated venv `.venv-phase2b` (`Python 3.11.9`, `torch==2.14.1+cu126`, CUDA `12.6`, `torch.bfloat16` AMP).
- **Hardening Applied Prior to Multi-Day Execution:**
  - Added per-shard PyArrow arena cleanup (`del ev_df, ch_df, ch_by_acct; pa.default_memory_pool().release_unused()`) in [`sequence_shards.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/ml/temporal/sequence_shards.py) inside `iter_fold_account_tensors_from_store`, keeping training process RSS bounded between **`1,262.19 MiB`** and **`2,411.60 MiB`** (`< 3,584 MiB` guard).
  - Replaced direct `os.replace` calls in [`scripts/run_phase2d2_oof.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/scripts/run_phase2d2_oof.py) with `_replace_with_retry` for Windows Defender transient lock resilience during atomic checkpoint and Parquet writes.

## 2. Verified Full-Corpus Sequence Store & Stage C Gate (`100% COMPLETE`)

Built once and preserved untouched ([`store_validation_summary.json`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/temporal_transformer_oof_v1/store_validation_summary.json), `stage_c_passed: true`):
- **Shards & Size:** **`376 / 376`** Zstd shards, **`10,558,290,386` bytes (`9.833 GiB`)**.
- **Cohort Coverage:** **`96,091 / 96,091`** labelled accounts (`64,062` `test_accounts` strictly excluded); canonical `FoldManifest` SHA-256 `65c6de2a87b61b6143c7b666c48de7985be31b11bcb58a81f45cd1af8dda1554`.
- **Event & Chunk Fidelity:** **`237,808,547`** scanned → **`237,808,380`** retained (`167` post-cutoff excluded, `0` duplicate IDs, `0` silent truncation); **`1,256,007`** chunks (`256` max len, stride `192`, `64`-event overlap verified across `93,388` multi-chunk accounts); **`92,833`** accounts with negative postings; **`17,012`** left-censored accounts; **`27,628`** accounts flagged with missing partition enrichment; **`phase2a_max_numeric_diff = 0.0`**.
- **Privacy & Anti-Leakage:** Zero PII columns and zero `is_mule` / `FORBIDDEN_EVENT_MODEL_FIELDS` across `events/`, `chunks/`, and `index/`.

## 3. Five-Fold Training Protocol & Per-Fold Execution Record

Each fold trained sequentially under the fixed schedule (`epochs=6`, `micro_batch_accounts=8`, `grad_accum_steps=1`, `CosineAnnealingLR(3e-4 -> 3e-5)`, `weight_decay=1e-2`, `dropout=0.15`, `max_pos_weight=10.0`, `bfloat16` AMP, no early stopping or hyperparameter tuning on outer validation). Outer validation ran **once per completed fold** after reloading `checkpoint_best.pt`:

| Fold | Train / Val Accts (Pos) | Preprocessor SHA-256 (`...`) | Checkpoint SHA-256 (`...`) | Reload Diff | Peak VRAM (`MB`) | Peak RSS (`MB`) | Notes |
|---:|---|---|---|---:|---:|---:|---|
| 1 | `76,863 / 19,228` (`519`) | `765657bd159f...` | `db065035994d...` | `0.0` | `1331.41` | `1262.19` | Single continuous run (`21,119.86s`) |
| 2 | `76,879 / 19,212` (`544`) | `1f2db65c3be5...` | `fdfcc6ff2962...` | `0.0` | `1425.43` | `2411.60` | Single continuous run (`17,290.41s`) |
| 3 | `76,879 / 19,212` (`518`) | `80b1a0b5c8b9...` | `fc8943e6adfe...` | `0.0` | `1248.82` | `1645.04` | Clean resume from Epoch `2/6` after server restart |
| 4 | `76,876 / 19,215` (`524`) | `231c2a8c6107...` | `c04bf987a778...` | `0.0` | `1298.15` | `2308.20` | Single continuous run (`19,932.62s`) |
| 5 | `76,867 / 19,224` (`578`) | `e4bc8117c968...` | `8d24c09a58a8...` | `0.0` | `1477.93` | `2402.75` | Clean resume from Epoch `5/6` (`7,302.70s` resumed segment) |

> *Deterministic Reload Guarantee:* Every outer fold recorded `checkpoint_reload_max_abs_logit_diff = 0.0` on validation reload parity checks. Peak GPU VRAM never exceeded `1,477.93 MiB` (well inside the RTX 3050's `4,096 MiB` limit).

## 4. Strict 96,091-Account OOF Comparison: Temporal Transformer vs. Frozen GBDT

Aggregated across **all 96,091 unique accounts** (`2,683` positives, `93,408` negatives, `0` missing, `0` duplicates, exact `account_id` / `label` / `fold_id` alignment between [`oof_predictions.parquet`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/temporal_transformer_oof_v1/oof_predictions.parquet) and [`strict_gbdt_oof_96091.parquet`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/temporal_transformer_oof_v1/strict_gbdt_oof_96091.parquet); recorded in [`evaluation_summary.json`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/temporal_transformer_oof_v1/evaluation_summary.json)):

### 4.1 Pooled & Fold-Averaged Metrics

| Metric (`N = 96,091`, Positives = `2,683`) | Temporal Transformer (Sequences Only) | Frozen GBDT OOF Baseline | Delta (Transformer − GBDT) |
|---|---:|---:|---:|
| **Pooled AP (PR-AUC)** | **`0.765911`** | `0.746302` | **`+0.019608`** |
| **Mean Fold AP (`± std`)** | **`0.769049` (`±0.031050`)** | `0.741126` (`±0.044853`) | **`+0.027923`** |
| **Pooled ROC-AUC** | **`0.951398`** | `0.950779` | `+0.000618` |
| **Mean Fold ROC-AUC (`± std`)** | `0.951581` (`±0.006185`) | **`0.952560`** (`±0.006440`) | `-0.000979` |
| **Operating Point `0.46` (Prec / Rec / Flagged)** | `0.842500` / `0.879240` (`2,800`) | `0.728841` / `0.850540` (`3,131`) | Uncalibrated Transformer score vs calibrated GBDT |
| **Operating Point `0.50` (Prec / Rec / Flagged)** | `0.842801` / `0.879240` (`2,799`) | `0.742942` / `0.843459` (`3,046`) | Uncalibrated Transformer score vs calibrated GBDT |
| **Calibration (Brier / 10-bin ECE)** | Withheld (`calibrated_interpretation_justified: false`) | `0.012351` / `0.038698` | Transformer outputs remain uncalibrated rank signals |

### 4.2 Per-Fold Alignment Table

| Outer Fold | `n_accounts` (`n_pos`) | Transformer AP | GBDT AP | AP Delta | Transformer ROC-AUC | GBDT ROC-AUC |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | `19,228` (`519`) | **`0.809239`** | `0.803745` | `+0.005494` | `0.954052` | `0.958382` |
| 2 | `19,212` (`544`) | **`0.739165`** | `0.686541` | `+0.052624` | `0.940721` | `0.942950` |
| 3 | `19,212` (`518`) | **`0.752467`** | `0.712401` | `+0.040066` | **`0.952813`** | `0.949951` |
| 4 | `19,215` (`524`) | **`0.749236`** | `0.744141` | `+0.005095` | `0.954196` | `0.958246` |
| 5 | `19,224` (`578`) | **`0.795137`** | `0.758801` | `+0.036337` | **`0.956120`** | `0.953272` |

### 4.3 Score Distribution & Cross-Model Complementarity

- **Transformer OOF Quantiles (`min / p25 / p50 / p75 / p95 / p99 / max`):** `0.000519` / `0.000553` / `0.000667` / `0.000710` / `0.009126` / `0.992184` / `0.994940` (finite on all `96,091` rows; `0` NaNs).
- **Cross-Model Alignment:** Pearson `r = 0.891096`, Spearman `ρ = 0.166398` (high agreement on flagged high-risk accounts alongside distinct ordering in the benign low-score tail, consistent with strong pure-sequence discrimination).

## 5. Limitations & Governance Disclosures

1. **Internal Customer-Grouped CV Only:** No independent labelled holdout split exists in this dataset; `64,062` `test_accounts` remain untouched for unlabelled evaluation/serving boundaries.
2. **Prior Development Exposure:** Small Fold-1 and Fold-2 subcohorts inspected during earlier Phase 2B/2C development (`temporal_transformer_v0`, `exp01..exp06`) mean 5-fold pooled CV cannot be framed as a zero-touch external benchmark.
3. **Uncalibrated Research Outputs:** `temporal_transformer_score` is raw sigmoid of uncalibrated `BCEWithLogitsLoss(pos_weight)` logits and must not be interpreted as calibrated probability or replace production GBDT serving weights without downstream calibration and fusion governance.
4. **`343` Cross-Split Customer Bridges:** Inherited from the canonical frozen `FoldManifest`.

## 6. Post-Completion Test Suites & Protected Artifact Verification (`PASS`)

Executed **after all code edits and final 5-fold aggregation**:

| Check / Suite | Command | Verified Result |
|---|---|---|
| **PyTorch & OOF Suite (`.venv-phase2b`)** | `.\.venv-phase2b\Scripts\python.exe -m pytest tests/test_phase2a_temporal_pipeline.py tests/test_phase2b_temporal_transformer.py tests/test_phase2c_evaluation_protocol.py tests/test_phase2c_transformer_diagnostics.py tests/test_phase2d1_sequence_shards.py tests/test_phase2d1_pytorch_loader.py tests/test_phase2d2_oof_pipeline.py -v --tb=short` | **`22 passed, 0 failed, 0 skipped`** (`72.97s`) |
| **Base Backend Suite** | `& "C:\Users\DHANUSH A G\AppData\Local\Programs\Python\Python311\python.exe" -m pytest --ignore=tests/test_phase2b_temporal_transformer.py --ignore=tests/test_phase2c_transformer_diagnostics.py --ignore=tests/test_phase2d1_pytorch_loader.py --ignore=tests/test_phase2d2_oof_pipeline.py -q --tb=short` | **`320 passed, 0 failed, 0 skipped`** (`207.64s`) |
| **Protected Artifacts (`11/11`)** | `& "C:\Users\DHANUSH A G\AppData\Local\Programs\Python\Python311\python.exe" scripts/phase1c_eval_diagnostics.py --skip-data` | **`PASS`** (`11/11` SHA-256 unchanged, `0` mismatches) |

## 7. Produced Artifacts

- Fold outputs: `output/temporal_transformer_oof_v1/fold_{1..5}/` (`checkpoint_best.pt`, `checkpoint_last.pt`, `config.json`, `fold_state.json`, `manifest.json`, `preprocessor.json`, `training_log.json`, `validation_predictions.parquet`).
- Strict OOF & summary: [`oof_predictions.parquet`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/temporal_transformer_oof_v1/oof_predictions.parquet) (`96,091` rows), [`evaluation_summary.json`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/temporal_transformer_oof_v1/evaluation_summary.json), [`strict_gbdt_oof_96091.parquet`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/temporal_transformer_oof_v1/strict_gbdt_oof_96091.parquet).
- Code hardened: [`sequence_shards.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/ml/temporal/sequence_shards.py), [`run_phase2d2_oof.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/scripts/run_phase2d2_oof.py).

---

**`PHASE 2D2 COMPLETE`**
