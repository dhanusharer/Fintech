# MULE-X — Phase 2B Engineering Report
## Hierarchical Temporal Transformer — Model Architecture, Training & Controlled Pilot

**Final Status:** **PHASE 2B COMPLETE**

---

## 1. Environment and PyTorch Isolation Summary

- **Base Python Environment (Unchanged):** `C:\Users\DHANUSH A G\AppData\Local\Programs\Python\Python311\python.exe` (Python `3.11.9`). Zero packages were installed or modified globally; PyTorch was not added to base Python.
- **Isolated Phase 2B Virtual Environment:** `.venv-phase2b\Scripts\python.exe` (Python `3.11.9`).
  - `torch==2.14.1+cu126` (CUDA `12.6`, AMP `torch.bfloat16` verified on Ampere `NVIDIA GeForce RTX 3050 Laptop GPU`).
  - No `torchvision`, `torchaudio`, or PyTorch Geometric (`PyG`) packages were installed.
  - Core scientific & Phase 2A runtime dependencies pinned inside `.venv-phase2b`: `numpy==1.26.4`, `pandas==2.2.3`, `pyarrow==18.1.0`, `duckdb==2.0.1`, `scikit-learn==1.5.2`, `scipy==1.17.1`, `pydantic==2.14.4`, `pydantic-settings==2.16.3`, `pyyaml==6.0.4`, `pytest==9.2.0`.
- **Windows DLL Load-Order Finding & Guard:** Inside `.venv-phase2b` on Windows, importing `numpy`/`pyarrow`/`duckdb` prior to `torch` caused `OSError: [WinError 1114]` initializing `torch\lib\c10.dll`. Importing `torch` first resolves the conflict cleanly. Implemented via [`tests/conftest.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/tests/conftest.py) (no-op when PyTorch is absent) and explicit top-of-module `import torch` order across [`transformer_model.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/ml/temporal/transformer_model.py), [`temporal_trainer.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/ml/temporal/temporal_trainer.py), [`run_phase2b_pilot.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/scripts/run_phase2b_pilot.py), and [`test_phase2b_temporal_transformer.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/tests/test_phase2b_temporal_transformer.py). Keeping `src/ml/temporal/__init__.py` PyTorch-free preserves full compatibility for the base Python runtime.

## 2. Phase 2A Re-Verification Summary & Documented Fixes

All existing Phase 2A data contracts (`EVENT_SCHEMA_VERSION`, `SPLIT_CONFIG_VERSION = "sgkf_5_seed42_customer_id_v1"`, canonical fold manifest `manifest_sha256 = 65c6de2a87b61b6143c7b666c48de7985be31b11bcb58a81f45cd1af8dda1554`, `160,153` accounts, `96,091` train / `64,062` test, `343` shared customer IDs disclosed) were re-verified cleanly before and after edits.

Two environment/scale compatibility fixes were applied with external backups saved under the artifact scratch folder (`transaction_semantics.py.bak`, `sequence_builder.py.bak`):

1. **Pandas 2.2 Mixed ISO Timestamp Parsing ([`transaction_semantics.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/ml/motifs/transaction_semantics.py)):** Added `_parse_utc_timestamps` using `format="mixed"` on Pandas `>= 2` so fractional/mixed ISO-8601 strings (e.g., `2025-06-30T23:59:59.500Z`) parse reliably instead of coercing to `NaT`.
2. **Empty-Account Enrichment Columns & Out-of-Core Batched Loader ([`sequence_builder.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/ml/temporal/sequence_builder.py), [`sequence_dataset.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/ml/temporal/sequence_dataset.py)):** Fixed empty (`n == 0`) event frames missing the 9 enrichment columns when `include_enrichment=True`, replaced an $O(N \times M)$ scan in `_resolve_additional_files_for_tids` with `bisect_left`, and added `load_batch_account_event_frames` (single footer-pruned union query with explicit `t.<col>` qualification preventing DuckDB `BinderException`) wired into `build_account_sequences_from_source`.

## 3. Protected Artifact Integrity Verification

Verified via `& "C:\...\python.exe" scripts/phase1c_eval_diagnostics.py --skip-data`:
- **`status`**: `PASS`
- **`verified_count`**: `11 / 11` matched (`missing: []`, `mismatches: []`) across `models/lgb_models.pkl`, `models/xgb_models.pkl`, `models/cb_models.pkl`, `models/feature_cols.pkl`, `models/ensemble_weights.pkl`, `models/best_threshold.pkl`, `models/score_transform.pkl`, `models/model_registry.json`, `data/serving/account_dimension.parquet`, `data/serving/account_predictions.parquet`, and `features/all_features_v4.parquet`.
- Frozen `128` active GBDT features and `v7_GBDT_Ensemble` claims remain completely untouched (`ml_model_rescored: false`).

## 4. Exact Model Architecture & Component Diagram

Implemented in [`src/ml/temporal/transformer_model.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/ml/temporal/transformer_model.py) via `HierarchicalTemporalTransformer`:

- **Input Contract (`TemporalTransformerConfig`):** `numeric_dim=41`, `categorical_cols` (8 columns: `flow_class`, `txn_type`, `channel`, `mcc_code`, `counterparty_type`, `part_transaction_type`, `transaction_sub_type`, `atm_deposit_channel_code`), `max_seq_len=256`, `d_model=128`, `n_heads=4`, `n_layers=3`, `d_ff=256`, `dropout=0.15`.
- **Stage 1 — `EventEmbeddingLayer`:** Zeroes padded positions first; linearly projects the `41` numeric features (`numeric_proj_dim=64` + `GELU`), concatenates `nn.Embedding(..., padding_idx=0)` categorical embeddings (`8+4+16+16+8+4+4+4 = 64`), and `Time2Vec(17)` over `delta_t_log1p_sec` (`dt_col_idx=2`: `1` linear + `16` `sin` periodic components), normalized via `LayerNorm` -> Linear -> `GELU` -> `Dropout` -> `LayerNorm` to `d_model=128`, plus `SinusoidalPositionalEncoding`.
- **Stage 2 — `chunk_encoder`:** `3`-layer Pre-LN (`norm_first=True`) `nn.TransformerEncoder` (`d_model=128`, `nhead=4`, `dim_feedforward=256`, `activation="gelu"`, `enable_nested_tensor=False`) with boolean `src_key_padding_mask` (`True` = masked padding) and `chunk_microbatch_size=16`.
- **Stage 3 — `token_pool` (`GatedMILPooling`):** Float32-enforced (AMP disabled inside pooling) Ilse et al. (2018) gated `tanh * sigmoid` attention pooling with `-1e9` masking over padded steps, producing one `128`-dim chunk representation per chunk.
- **Stage 4 — Account Aggregator (`pool_account_chunks`):** Adds `chunk_meta_proj(4 -> 128)` over `[rel_chunk_idx, rel_start_in_acct, rel_end_in_acct, log1p_valid_len]`, optionally refines multi-chunk sequences (`k > 1`) via `1`-layer `chunk_context_encoder`, applies float32 `account_pool` (`GatedMILPooling`), and handles `K == 0` accounts cleanly via `empty_account_emb`.
- **Stage 5 — `classifier`:** `LayerNorm(128) -> Linear(128, 64) -> GELU -> Dropout(0.15) -> Linear(64, 1)` producing one raw logit per account.

```
Chronological Account Events (N <= 256 per chunk, K >= 0 chunks/account)
   ├── Numeric (41) ──> Linear(64) + GELU ──────────┐
   ├── Categorical (8, pad=0) ──> Embeddings (64) ──┼──> Pre-LN Proj (128) + Sinusoidal PE
   └── delta_t_log1p_sec ──> Time2Vec (17) ─────────┘          │
                                                               ▼
                  [3x Pre-LN TransformerEncoder (128d, 4h, 256ff, padded mask)]
                                                               │
                                                               ▼
                       [Float32 GatedMILPooling (Token -> Chunk Vec)]
                                                               │
                                         + chunk_meta_proj (4 -> 128)
                                                               │
                                                               ▼
                    [1x Cross-Chunk Context Encoder (k > 1) -> Account MIL Pool]
                                                               │
                                                               ▼
                     [MLP Head -> 1 Raw Account Logit (Research Score Only)]
```

## 5. Parameter Count Verification

Observed directly from [`training_metrics.json`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/temporal_transformer_v0/training_metrics.json) (`fold 1` vocab sizes: `flow_class=7`, `txn_type=5`, `counterparty_type=7`, `channel=38`, `mcc_code=61`, `part_transaction_type=7`, `transaction_sub_type=6`, `atm_deposit_channel_code=5`):
- **`total_parameters`**: **`596,163`**
- **`trainable_parameters`**: **`596,163`**

Compact and well within the `4 GB` RTX 3050 architecture budget.

## 6. Handling of Padding, Chunk Pooling, and Account-Level Supervision

- **Padding:** `EventEmbeddingLayer` zeros numeric slots and forces categorical indices to `0` where `attention_mask == False`. `GatedMILPooling` masks padded slots to `-1e9` in float32 before `softmax`, guaranteeing zero weight on padded positions (`assert torch.all(w_clean[0, vlen:] == 0.0)` and `atol=1e-6` output invariance under arbitrary noise in padded slots).
- **Empty Sequences (`K == 0`):** Unmasked cleanly via learned `empty_account_emb`, producing finite account-level logits without `NaN`s.
- **Account-Level Loss Only:** In [`temporal_trainer.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/ml/temporal/temporal_trainer.py), `_pack_microbatch` packs variable chunk counts (`K_i`) across `micro_batch_accounts=2` accounts, `forward_accounts` pools each account independently into `(N_accounts,)` logits, and `BCEWithLogitsLoss` is computed strictly per account against `labels_t`, never per chunk.

## 7. Data Loading & Micro-Batching Strategy for 4 GB VRAM

- **Out-of-Core Sequence Loading:** Accounts are queried on-demand via Parquet footer-pruned union partitions (`load_batch_account_event_frames`) and privacy-filtered `transactions_additional` lookup without loading raw IPs or coordinates or scanning all 396 partitions blindly across every individual query.
- **GPU Memory Discipline:** Training runs with `micro_batch_accounts=2`, `grad_accum_steps=4` (effective step batch = `8` accounts), `chunk_microbatch_size=16` inside `encode_chunks`, gradient norm clipping (`max_grad_norm=1.0`), and native Ampere `torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)` (keeping MIL pooling softmax strictly in `float32`).

## 8. Customer-Grouped Evaluation Protocol & Fold Integrity

- Pilot accounts are drawn exclusively from `train` split (`test_accounts` untouched), grouped cleanly on `customer_id` via [`_select_stratified_pilot_accounts`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/scripts/run_phase2b_pilot.py#L71-L152).
- Fold `eval_fold = 1` ([`fold_manifest_summary.json`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/temporal_transformer_v0/fold_manifest_summary.json)):
  - **`pilot_train_accounts`**: `64` (`63` unique customers; positives: `16`, negatives: `48`)
  - **`pilot_val_accounts`**: `32` (`32` unique customers; positives: `8`, negatives: `24`)
  - **`customer_overlap`**: **`0`** (enforced programmatically in `split_samples_for_eval_fold` and `train_hierarchical_transformer`).
- **`FoldLocalEventPreprocessor`** (`preprocessor_fold_1.json`, `preprocessor_sha256: 4f3ddb92743cd86e568c59d8adf0b5e398a6ff6fc5990bd3f41aa7329bbb4ca0`) and `pos_weight_train_fold = 3.0` (`48 / 16`) were fitted strictly on the `64` training-fold accounts.

## 9. Confirmation That Zero Labels, Cutoff Violations, or Test Accounts Leak

- `is_mule` is never part of `EventFeatureSpec` (`validate_no_forbidden_fields` enforced by Phase 2A and re-verified in `test_phase2a_temporal_pipeline.py`). Target labels are joined solely onto `AccountTensorSample.label` after tensor encoding inside `prepare_account_samples`.
- Observation cutoff (`2025-06-30T23:59:59Z`) filters every transaction prior to event framing (`SYN_B_00` verifies `post_cutoff_excluded == 1`; real-data anchors include `ACCT_108407`).
- Freeze dates, post-outcome signals, raw IPs, and GPS coordinates are excluded (`additional_enrichment` propagates availability flags + `signed_log1p_balance_after` + categorical channel/sub-type only).
- `test_accounts` remain `100%` untouched.

## 10. Pilot Cohort Size & Composition

From [`training_metrics.json`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/temporal_transformer_v0/training_metrics.json) (`dataset_sha256: 9c557109595473a9d54f6ce3b83546ab0e208380058df68598802dd756f7d913`):
- **Total Pilot Accounts:** `96` (`64` train / `32` val)
- **Chunk Coverage:** `1,563` total overlapping chunks (`max_seq_len=256`, `stride=192`); maximum chunks for a single account: `79`
- **Archetype Stress Coverage:**
  - `accounts_lt_256_events`: `6`
  - `accounts_gt_256_events`: `90`
  - `accounts_gt_1024_events`: `74`
  - `accounts_with_neg_postings`: `89`
  - `accounts_left_censored`: `21`
  - `accounts_missing_partition_enrichment_flag`: `35`

## 11. GPU / CPU Memory, Compute Timing & Disk Usage Measurements

Observed directly from [`run_phase2b_pilot.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/scripts/run_phase2b_pilot.py) execution on `NVIDIA GeForce RTX 3050 Laptop GPU` (4,096 MiB VRAM):
- **Data Load Time (`build_account_sequences_from_source` over 96 accounts + enrichment):** `171.789 s`
- **Epoch Duration Range (5 epochs completed on GPU):** `6.956 s` – `10.404 s` per epoch
- **Peak GPU VRAM Allocated:** **`708.64 MiB`** (`17.3%` of 4,096 MiB)
- **Peak GPU VRAM Reserved:** **`736.00 MiB`** (`18.0%` of 4,096 MiB)
- **Peak CPU Python Traced Heap (`tracemalloc`):** **`395.27 MiB`**
- **Artifact Disk Usage (`output/temporal_transformer_v0/`):** **`2,439,831` bytes (~`2.33 MiB`)** across `checkpoint_best.pt` (`2,420,752` B), `val_predictions.parquet` (`7,573` B), `preprocessor_fold_1.json` (`5,809` B), `training_metrics.json` (`4,184` B), `model_config.json` (`1,150` B), and `fold_manifest_summary.json` (`363` B).

## 12. Pilot Training Curves

- Training used `AdamW(lr=3e-4, weight_decay=1e-2)`, `CosineAnnealingLR`, `pos_weight=3.0`, `patience=4`, `amp=bfloat16`.
- Training loss fell monotonically across all epochs (`1.070636` -> `0.997809`), verifying clean end-to-end gradient flow through chunk Transformer layers and hierarchical MIL pooling on GPU. Early stopping selected **`best_epoch = 1`** (`best_val_ap = 0.455435`) and terminated cleanly after Epoch `5` (`early_stopped = true`) as validation loss rose (`1.038897` -> `1.087154`) due to small pilot sample size (`64` training accounts for `596K` parameters).

| Epoch | LR | Train Loss | Val Loss | Val AP | Val ROC-AUC | Val Prec@0.50 | Val Rec@0.50 | Duration (s) | Peak VRAM Alloc (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.000290 | 1.070636 | 1.038897 | **0.455435** | **0.520833** | 0.000000 | 0.000000 | 10.404 | 562.32 |
| 2 | 0.000260 | 1.035565 | 1.049385 | 0.317465 | 0.359375 | 0.000000 | 0.000000 | 7.363 | 562.32 |
| 3 | 0.000217 | 1.010345 | 1.062149 | 0.306230 | 0.302083 | 0.200000 | 0.750000 | 7.229 | 708.64 |
| 4 | 0.000165 | 1.004386 | 1.080509 | 0.307470 | 0.307292 | 0.206897 | 0.750000 | 6.956 | 708.64 |
| 5 | 0.000113 | 0.997809 | 1.087154 | 0.306482 | 0.302083 | 1.000000 | 0.125000 | 7.553 | 708.64 |

## 13. Independent Baseline Comparisons on Identical Validation Accounts

All three models below are evaluated on the exact same `32` fold-1 validation accounts (`8` positives, `24` negatives; random AP baseline = `0.2500`):

| Model | Training Scope | Val AP | Val ROC-AUC | Prec@0.50 | Rec@0.50 |
|---|---|---:|---:|---:|---:|
| **`TemporalStatisticalBaseline`** (`27` pre-cutoff stats + Logistic Regression) | Pilot fold-1 train (`64` accts) | **0.625468** | **0.666667** | 0.500000 | 0.625000 |
| **`HierarchicalTemporalTransformer`** (`v0` Pilot) | Pilot fold-1 train (`64` accts) | 0.455435 | 0.520833 | 0.000000 | 0.000000 |
| *Frozen `v7_GBDT_Ensemble` Reference* (internal CV OOF) | Full `96,091` train accts (`5`-fold CV) | *1.000000* | *1.000000* | *1.000000* | *1.000000* |

**Engineering Interpretation:** On a `64`-account training pilot (`16` positives), the `27`-feature linear `TemporalStatisticalBaseline` outperforms the `596K`-parameter deep Transformer (`0.625` vs `0.455` AP), which begins memorizing training trajectories after Epoch `1`. Also, Epoch `1` Transformer `score_sigmoid` values stayed in `[0.4479, 0.4923]`, explaining why threshold `0.50` yielded `0.0` precision/recall despite positive ranking lift (`0.455` AP vs `0.250` prevalence). This confirms that the Transformer architecture requires larger training sample scale (or stronger inductive bias / regularizer tuning) before competing on rank metrics, and validates our decision to test a small pilot first before committing full compute.

## 14. Calibration & Disclaimer Statement

- `HierarchicalTemporalTransformer` outputs raw logits (`transformer_logit`). `transformer_score_sigmoid` in [`val_predictions.parquet`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/temporal_transformer_v0/val_predictions.parquet) is explicitly tagged: `"Research sequence score only; not a calibrated probability or automated decision."`
- No threshold tuning, probability calibration (isotonic/Platt), or production GBDT substitution was performed.
- No claims of external generalization or untouched holdout performance are made; all metrics reflect internal `train_labels` customer-grouped fold `1`.

## 15. Checkpoint Determinism & Reload Verification

- **Checkpoint File:** [`output/temporal_transformer_v0/checkpoint_best.pt`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/temporal_transformer_v0/checkpoint_best.pt) (`2,420,752` bytes) stores model weights plus `schema_version`, `model_config`, `trainer_config`, `manifest_sha256`, `preprocessor_sha256`, `code_fingerprint` (`5105993e...`), and `runtime` provenance.
- **Pilot Reload Check (CUDA):** **`checkpoint_reload_max_abs_logit_diff = 0.0`** across all `32` validation accounts.
- **Unit Test CPU/GPU Parity Check (`test_phase2b_temporal_transformer.py`):** CPU repeat determinism `< 1e-6`, CPU-vs-CUDA logit delta `< 1e-4`.

## 16. Complete Test & Verification Summary

Every command below was executed cleanly **after** the final code edit:

| Check | Scope & Command | Result |
|---|---|---|
| **Protected Artifacts & Governance** | `& "...python.exe" scripts/phase1c_eval_diagnostics.py --skip-data` | **`PASS`** (`11/11` SHA-256 matched, zero GBDT rescoring, zero PII) |
| **Phase 2A + 2B PyTorch/CUDA Suite** | `.\.venv-phase2b\Scripts\python.exe -m pytest tests/test_phase2a_temporal_pipeline.py tests/test_phase2b_temporal_transformer.py -v --tb=short` | **`13 passed`** in `81.91s` (`10` Phase 2A including batched loader parity + `3` Phase 2B model/MIL/leakage/GPU parity) |
| **Base Backend Full Test Suite** | `& "...python.exe" -m pytest --ignore=tests/test_phase2b_temporal_transformer.py -q --tb=short` (base Python excludes PyTorch per Stage A) | **`314 passed`** in `308.78s` (`0` failures) |
| **Frontend Regression Suite & Build** | `cd frontend && npx vitest run && npm run build` | **`7 test files passed (61/61 tests)`**; `tsc -b && vite build` **`0 errors`** |
| **Controlled GPU Pilot Run** | `.\.venv-phase2b\Scripts\python.exe scripts/run_phase2b_pilot.py --output-dir output/temporal_transformer_v0 --epochs 8 --micro-batch-accounts 2 --grad-accum-steps 4` | **Exited `0`**, generated all 6 artifacts in `output/temporal_transformer_v0/` |

## 17. Files Created / Modified Inventory

- **Created (Source & Tests & Scripts):**
  - [`src/ml/temporal/transformer_model.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/ml/temporal/transformer_model.py)
  - [`src/ml/temporal/temporal_baseline.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/ml/temporal/temporal_baseline.py)
  - [`src/ml/temporal/temporal_trainer.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/ml/temporal/temporal_trainer.py)
  - [`scripts/run_phase2b_pilot.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/scripts/run_phase2b_pilot.py)
  - [`tests/conftest.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/tests/conftest.py)
  - [`tests/test_phase2b_temporal_transformer.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/tests/test_phase2b_temporal_transformer.py)
  - [`docs/phase2b_report.md`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/docs/phase2b_report.md)
- **Modified (With External Backups in Artifact Scratch Folder):**
  - [`src/ml/motifs/transaction_semantics.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/ml/motifs/transaction_semantics.py) — Pandas 2.x mixed ISO timestamp parsing
  - [`src/ml/temporal/sequence_builder.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/ml/temporal/sequence_builder.py) — empty-account enrichment schema parity, `bisect_left` additional-file pruning, batched `load_batch_account_event_frames`
  - [`src/ml/temporal/sequence_dataset.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/ml/temporal/sequence_dataset.py) — batched loader integration
  - [`tests/test_phase2a_temporal_pipeline.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/tests/test_phase2a_temporal_pipeline.py) — added `test_batched_multi_account_loader_matches_single_account`
- **Generated Research Outputs (Standalone):**
  - `output/temporal_transformer_v0/` (`checkpoint_best.pt`, `preprocessor_fold_1.json`, `model_config.json`, `fold_manifest_summary.json`, `val_predictions.parquet`, `training_metrics.json`)
  - Isolated environment: `.venv-phase2b/`

## 18. Known Limitations

1. **Small Pilot Generalization Capacity:** The `64`-account training split is intentionally sized as a hardware/pipeline pilot rather than a competitive model-training run; Transformer overfitting appears after Epoch `1`, whereas linear statistical baselines require far fewer samples.
2. **Threshold `0.50` Metrics Uncalibrated:** Raw research probabilities (`0.448–0.492` at Epoch `1`) reflect weighted BCE logit margins rather than calibrated risks; rank metrics (`AP`, `ROC-AUC`) must be evaluated instead of fixed `0.50` binary cuts until post-training validation calibration is researched separately.
3. **Full-Corpus Pre-Computation & Disk Budget:** At `~172 s` per `96` accounts for streaming transaction/enrichment loading + preprocessing, scaling to `96,091` train accounts requires pre-materializing sharded chunk tensors or a `5–10x` larger development sample cleanly bounded by disk space (`10s` of GB if stored uncompressed across all accounts).
4. **Graph & Fusion Excluded:** Cross-account neighborhood structure (`HeteroGraphSAGE`) and `v7_GBDT_Ensemble` late/cross-modal fusion are deliberately deferred and remain unimplemented here.

## 19. Explicit Recommendation for Scaling Up Safely Beyond the Controlled Pilot

1. **Incremental Sample Scaling Before 5-Fold OOF:** Run a `1,000`-to-`5,000`-account customer-grouped ablation on fold `1` first (using `micro_batch_accounts=2`, `grad_accum_steps=8..16`, and higher `dropout=0.25` / `weight_decay=5e-2`) to test whether Transformer `val_ap` surpasses `TemporalStatisticalBaseline` (`0.625`) once training positives exceed `150–500` accounts.
2. **Pre-Cached Fold-Sharded Binary Chunk Store:** Stream-write preprocessed `(float16/int16)` chunks per fold once to local scratch/cache shards (`~10x` smaller I/O per epoch) before attempting `5`-fold training, keeping `train_loss` vs `val_ap` logged alongside chunk/token attention sparsity checks.
3. **Keep `v7_GBDT_Ensemble` Frozen:** Preserve strict separation of concerns (`v7_GBDT_Ensemble` remains the sole authoritative benchmark until reproducible multi-fold sequence validation exceeds baseline criteria under governance review).

---
**PHASE 2B COMPLETE**
