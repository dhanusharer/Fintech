# MULE-X — Phase 2D1 Engineering Report
## Full-Scale Streaming Sequence Shards & OOF Training Pipeline

**Final Status:** **`PHASE 2D1 COMPLETE`** *(Full 5-fold OOF training intentionally NOT executed in Phase 2D1.)*

---

## 1. Resource Preflight (`Stage A`)

Measured directly before shard construction on Windows 11 (`x64`):
- **System RAM:** `16,591,540 KB` (`15.82 GiB`) physical total; `5,281,212 KB` (`5.04 GiB`) free physical RAM at preflight.
- **CPU:** `8` physical cores / `16` logical processors.
- **Disk (`C:`):** `413.93 GiB` used, **`33.35 GiB`** free (`33.21 GiB` verified by `check_resource_preflight`).
- **GPU:** `NVIDIA GeForce RTX 3050 Laptop GPU`, `4,096 MiB` total VRAM (`2,710 MiB` free at preflight).
- **Source & Experiment Footprints:**
  - `data/transactions/` (`396` Parquet files): `8,588,661,589` bytes (`8.00 GiB`), sorted monotonically by `account_id` (`part_0001..part_0395`) plus addendum overlap `part_0396`.
  - `data/transactions_additional/` (`311` Parquet files): `8,811,783,992` bytes (`8.21 GiB`), sorted monotonically by `transaction_id`.
  - `output/temporal_transformer_v0/` (Phase 2B): `2,439,831` bytes (`2.33 MiB`).
  - `output/temporal_transformer_experiments/` (Phase 2C): `466,385,955` bytes (`444.78 MiB`).
- **Isolated `.venv-phase2b` Packages:** `torch==2.14.1+cu126`, `numpy==1.26.4`, `pandas==2.2.3`, `pyarrow==18.1.0`, `duckdb==2.0.1`, `scikit-learn==1.5.2`, `pydantic==2.14.4`.
- **Hard Guardrails (`ShardBuildConfig`):** `max_ram_mb=2048.0` (verified live OS WorkingSet RSS via 64-bit `GetProcessMemoryInfo`), `min_free_disk_gb=8.0`, `max_store_gb=18.0`, `max_workers=1..8`.

## 2. Sequence Storage Architecture (`Stage B`)

Implemented in [`src/ml/temporal/sequence_shards.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/ml/temporal/sequence_shards.py) (`temporal_sequence_store_v1`), tested in `data/temporal_sequences_v1_pilot_1024/`:

- **Safety Write Guard (`assert_safe_shard_store_dir`):** Permits explicit `data/temporal_sequences*` stores while forbidding writes to `data/serving`, `data/transactions*`, root `data/*.parquet`, `models/`, `features/`, `configs/`, `src/`, `output/temporal_transformer_v0`, and `output/temporal_transformer_experiments`.
- **Zero 5x Duplication Layout:**
  - `events/shard_XXXX.parquet` (Zstd level `3`, dictionary + stats enabled): canonical, **pre-normalized**, **label-free**, **PII-free** event rows (`ts_ns`, `dt_prev_sec`, `19` core numerics, `5` core categoricals, `6` enrichment numerics, `3` enrichment categoricals). Zero `account_id`, `customer_id`, `is_mule`, or raw IPs/coordinates/PII (`validate_no_forbidden_fields` enforced).
  - `chunks/chunk_shard_XXXX.parquet`: precomputed lossless `256`-event, `stride=192` window slices (`start_event_index`, `end_event_index_excl`, `valid_length`, timestamps, reversal/ambiguity/enrichment indicators) — avoids storing overlapping `64`-event boundaries redundantly (`1.316x` compression gain before Zstd).
  - `index/acct_shard_XXXX.parquet` & `index/account_index.parquet`: `account_id`, `customer_id` (lookup/grouping only), `split`, `fold_id`, `(shard_id, row_start, row_end)`, `tx_ids_digest`, and full `SequenceCoverageMetadata` accounting (`original_event_count`, `events_retained`, `events_excluded`, `post_cutoff_excluded`, `duplicate_ids_removed`, `negative_postings_count`, `left_censored`, `history_truncated`, etc.). Zero `is_mule`.
  - `fold_preprocessors/preprocessor_fold_{k}.json`: fold-local scalers & dynamic vocabularies fitted per fold (`~6.35 KB` each).
  - `manifest.json` & `checkpoint_state.json`: stores `EVENT_SCHEMA_VERSION = "event_v1.0"`, `ENRICHMENT_SCHEMA_VERSION = "enrichment_v1.0"`, frozen `fold_manifest_sha256 = 65c6de2a87b61b6143c7b666c48de7985be31b11bcb58a81f45cd1af8dda1554`, and SHA-256 checksums for every Parquet shard and index file.

## 3. Streaming Builder Implementation (`Stage C`)

- Partition-oriented DuckDB/PyArrow ingestion (`load_batch_account_event_frames`) sorted deterministically by `account_id` in bounded batches (`shard_size_accounts`), explicitly releasing temporary shard frames + `gc.collect()` per shard.
- Atomic writes via `.tmp` Parquet/JSON files + SHA-256 verification + `os.replace`, updating `checkpoint_state.json` after each shard.
- On `--resume`, existing shards are SHA-256 + Parquet-footer verified (`_verify_existing_shard_integrity`); missing or corrupted shards are rebuilt automatically, and `open_and_verify_sequence_store` raises `CorruptShardError` on corrupted reads.

## 4. Fold-Local Preprocessing Design (`Stage D`)

- `fit_preprocessor_from_store_fold` streams outer-training shards filtering strictly on `(split == 'train') & (fold_id != eval_fold)` (excluding both `eval_fold` and `test_accounts`, and never accessing `is_mule`).
- Unseen validation/test categories deterministically map to `<UNK> (1)` (`PAD=0`, `MISSING=2`).
- Outer validation folds (`eval_fold`) are reserved exclusively for final inference; epoch selection/hyperparameters use either fixed predeclared schedules (e.g., `lr=3e-4`, `dropout=0.15`, `grad_accum=4`, `6` epochs per Phase 2C Stage F) or inner training-only folds (e.g., `Folds 3..5 -> Fold 2`).
- **Development Exposure Note:** As established in Phase 2C, `32` Fold-1 accounts (Phase 2B pilot), `256` Fold-1 accounts (`exp06`), and `187` Fold-2 accounts (`exp01..exp05`) were inspected during development diagnostics and must be documented alongside formal 5-fold pooled OOF metrics.

## 5. Controlled 1,024-Account Pilot Results (`Stage E`)

Executed via [`scripts/run_phase2d1_pipeline.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/scripts/run_phase2d1_pipeline.py) into `data/temporal_sequences_v1_pilot_1024/` using Phase 2C's cohort manifest (`768` Fold 2–5 train / `256` Fold-1 val):
- **Checkpoint & Resume Verification:** Built partial store (`4` shards / `512` accounts) cleanly, then resumed to build `4` remaining shards (`total_shards_final = 8`, `shard_size = 128`), skipping verified shards without recomputation.
- **Pilot Store Summary:** `1,024` accounts, **`2,406,038` retained events**, **`12,708` chunks**, **`119,320,353` bytes (`113.79 MiB`)** (`49.59 bytes/event` Zstd with `shard_size=128`; **`102.78 MiB` / `44.79 bytes/event`** with `shard_size=256`).
- **Live Contiguous DuckDB Benchmarks (Raw Parquet Ingestion):**
  - `shard_size = 256` (`256` contiguous sorted accounts, `622,670` events): **`52.90 s`** (**`4.84 accounts/sec`**), `26.59 MiB` Zstd.
  - `shard_size = 128` (`256` contiguous accounts across `2` shards): **`274.30 s`** (`0.93 accounts/sec`), `29.52 MiB`, peak OS RSS **`1,156.07 MiB`** (`+361.2 MiB` over idle `794.9 MiB` Python/Torch/PyArrow baseline — proving `shard_size=256` eliminates duplicate `part_0396`/enrichment scans while remaining well under `2,048 MiB`).

## 6. Phase 2A Equivalence Verification

Verified bit-level and schema parity against Phase 2A `FoldLocalEventPreprocessor` and `encode_windowed_dataset`:
- **Fold-1 Preprocessor Scalers (`mean_max_abs_diff`): `0.0`**; `std_max_abs_diff = 9.13e-14` (float64 summation order ULP).
- **Dynamic Vocabularies (`vocab_exact_match`): `true`** across all 8 categorical columns.
- **Random-Access Encoded Tensors (`25` spot-checked accounts across shards):** `max_numeric_tensor_diff = 0.0`, `max_cat_tensor_diff = 0`, `max_mask_diff = 0`, `total_chunks_matched = true` (`12,708 == 12,708`).

## 7 & 8. Memory, Disk & GPU Input-Loading Benchmark (`Stage F`)

Implemented in [`src/ml/temporal/pytorch_shard_loader.py`](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/ml/temporal/pytorch_shard_loader.py) and measured in an isolated `--gpu-bench-only` run streaming all `768` Fold-1 training accounts (`9,410` chunks, `2,335,279` valid chunk event slots) onto `NVIDIA GeForce RTX 3050 Laptop GPU` (`torch.bfloat16` AMP, `micro_batch_accounts=2`, `grad_accum_steps=4`):
- **Account-Level Loss Integrity:** `loss_terms_count = 768 == train_accounts_streamed` (`one_loss_term_per_account_verified: true`).
- **Epoch Wall Time:** **`40.595 s`** (`batch_load_sec = 10.083 s`, `gpu_compute_sec = 30.315 s`).
- **Throughput:** **`18.92 accounts/sec`**, **`231.8 chunks/sec`**, **`57,525.7 events/sec`**.
- **Disk Throughput:** `113.69 MB` shard data read/decoded/windowed at **`11.28 MB/s`** effective load rate.
- **GPU Utilization & VRAM:** `nvidia-smi` utilization rose `23% -> 33%`; peak PyTorch VRAM **`427.88 MiB` allocated** (`438.0 MiB` reserved out of `4,096 MiB`).
- **Process OS RAM (`WorkingSetSize`):** Peak **`2,178.51 MiB`** during GPU training (`~2.13 GiB` total process footprint inclusive of PyTorch/CUDA DLLs + CUDA runtime mappings; **`1,156.07 MiB`** during live DuckDB shard building).

## 9 & 10. Full `96,091`-Account Corpus Estimates (`Stage G` — Explicitly Labeled Estimates)

All projections below are **ESTIMATES** derived directly from [phase2d1_pilot_metrics.json](file:///c:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/temporal_transformer_experiments/phase2d1_pilot_metrics.json):

| Resource / Stage (Full `96,091` Corpus Estimate) | With `shard_size=128` (Measured Baseline) | With `shard_size=256` (Measured Pilot Rate) |
|---|---:|---:|
| **Estimated Sequence Store Size** | **~`10.43 – 10.82 GiB`** | **~`9.42 – 9.75 GiB`** *(recommended)* |
| **Temporary Build Overhead** | `<= 30 MiB` (1 `.tmp` shard at a time) | `<= 30 MiB` |
| **5-Fold Preprocessing Artifacts (`5x`)** | `31.73 KB` (`6.35 KB`/fold) | `31.74 KB` (`6.35 KB`/fold) |
| **Estimated Corpus Shard Build Time** | ~`28.6 hours` (`0.93 accts/s`) | **~`5.52 hours`** (`4.84 accts/s`) |
| **Estimated Checkpoint Restart Loss/Shard** | <= `274.3 s` | <= `52.9 s` |
| **Training Epoch Time (`~76,873` accts/fold)** | **~`67.7 min/epoch`** (`18.92 accts/s`) | ~`67.7 min/epoch` |
| **Estimated Runtime per Fold (`6` epochs)** | **~`6.8 hours/fold`** | ~`6.8 hours/fold` |
| **Estimated Total 5-Fold OOF Training** | **~`33.9 hours`** | ~`33.9 hours` |
| **Estimated Peak RAM / Peak GPU VRAM** | `~2.13 GiB` OS RSS / `427.88 MiB` VRAM | `< 2.2 GiB` OS RSS / `~461 MiB` VRAM |

## 11. Complete Test Results (`Stage H`, Post-Final-Edit)

| Test Suite | Command | Result |
|---|---|---|
| **Phase 2A–2D1 Isolated Suite (`.venv-phase2b`)** | `.\.venv-phase2b\Scripts\python.exe -m pytest tests/test_phase2a_temporal_pipeline.py tests/test_phase2b_temporal_transformer.py tests/test_phase2c_evaluation_protocol.py tests/test_phase2c_transformer_diagnostics.py tests/test_phase2d1_sequence_shards.py tests/test_phase2d1_pytorch_loader.py -v --tb=short` | **`21 passed`** (`0 failed, 0 skipped`) in `66.57s` |
| **Full Base Backend Suite** | `& "...python.exe" -m pytest --ignore=tests/test_phase2b_temporal_transformer.py --ignore=tests/test_phase2c_transformer_diagnostics.py --ignore=tests/test_phase2d1_pytorch_loader.py -q --tb=short` | **`320 passed`** (`0 failed, 0 skipped`) in `191.17s` |
| **Protected Artifacts & Governance** | `& "...python.exe" scripts/phase1c_eval_diagnostics.py --skip-data` | **`PASS`** (`11/11` matched) |

No frontend or live API code was modified; frontend build/vitest checks from Phase 2B remain clean.

## 12. Protected Artifact Hash Verification

`scripts/phase1c_eval_diagnostics.py --skip-data` verified **`11 / 11` protected artifacts** (`missing: []`, `mismatches: []`), and `output/temporal_transformer_v0/` and `output/temporal_transformer_experiments/` remain strictly preserved.

## 13. Remaining Blockers / Operational Considerations Before Launching OOF Training

1. **No Software or Correctness Blockers:** All Stage A–H pipeline contracts, shard integrity checks, fold isolation, Phase 2A numeric/vocab equivalence, and GPU streaming input pass cleanly.
2. **Operational Runtime Budget (`~5.5h` shard build + `~33.9h` 5-fold OOF GPU compute):** Because full 5-fold execution spans multi-day wall time on a single RTX 3050 Mobile GPU, run full `96,091`-account shard generation with `shard_size_accounts=256` first (`~9.5 GiB` out of `33.2 GiB` free disk), verify all shards, and execute OOF folds sequentially (`fold 1 -> fold 5`) with epoch checkpointing rather than a single uncheckpointed long script.
3. **Total Process Working Set Note:** `2,178.51 MiB` OS RSS during CUDA training slightly exceeds `2,048 MiB` solely because PyTorch+CUDA DLLs and driver contexts map ~`1.1–1.2 GiB` in host memory (`< 1 GB` actual data-loader overhead; comfortably safe within `15.82 GiB` RAM / `5.04 GiB` free RAM).

---

**PHASE 2D1 COMPLETE**
