# MULE-X — PHASE 2A FINAL ENGINEERING REPORT
## Temporal Sequence Intelligence: Data Foundation, Event Encoding & Fold-Safe Sequence Pipeline

**Status:** **PHASE 2A COMPLETE**  
**Date:** `2026-11-28`  
**Phase Scope:** Stages A–K (Environment Discovery, Transaction Audit, Event Schema, Temporal Encoding, Sequence Distribution & Windowing Policy, Fold Manifest, Fold-Local Preprocessing, `src/ml/temporal/` Implementation, Synthetic Tests, Controlled Pilot, and Phase 2B Architecture Proposal)  
**Observation Cutoff:** `2025-06-30T23:59:59Z` (Dataset History Start: `2020-07-01T00:00:00Z`)

> **Phase 2A Governance & Scope Boundary:**  
> - **Data engineering & validation ONLY:** Zero Transformer, HeteroGraphSAGE, or Fusion models were trained.  
> - **Frozen artifacts preserved:** All `11` protected baseline artifacts (`models/*`, `features/all_features_v4.parquet`, `data/serving/*`) plus `configs/motif_rules_v1.yaml` remain byte-identical (`11/11` SHA-256 verified).  
> - **No global installs / no legacy retraining:** PyTorch was NOT installed; `pipeline.py`, `train_model.py`, and `build_serving_data.py` were NOT executed.  
> - **No full-corpus sequence materialization:** Only read-only statistical audits and a controlled `16`-account pilot outputting to an external scratch directory ran over real transaction partitions.

---

## 1. Environment and GPU Discovery (Stage A)

| Component | Measured / Installed State | Constraints & Compatibility Notes |
|---|---|---|
| **OS & Architecture** | Microsoft Windows 11 Home (`10.0.26200`), `AMD64` | Local dev workstation (WDDM display driver shares GPU VRAM with desktop/browser) |
| **Python Interpreter** | `Python 3.11.9` (`C:\Users\DHANUSH A G\AppData\Local\Programs\Python\Python311\python.exe`) | Compatible with PyTorch `2.x` (`cu121`/`cu124`) |
| **CPU** | `AMD Ryzen 7 7435HS` (`8` physical cores, `16` logical processors) | Good for DuckDB out-of-core Parquet streaming |
| **GPU & CUDA** | **NVIDIA GeForce RTX 3050** (`4,096 MiB` VRAM, Driver `566.07`, NVIDIA-SMI CUDA `12.7`; `918 MiB` in desktop use at discovery) | `nvcc`: `NOT_FOUND` (no local CUDA compiler); **`4 GB` VRAM cap** dictates `fp16`/`bf16` AMP, chunked attention (`L=256`), and micro-batching |
| **System RAM** | `16,989,736,960 B` (`15.82 GiB` total; `5,092,612 KB` ≈ `4.86 GiB` free at check) | Full-corpus in-memory Pandas/tensor loading is impossible; must stream by chunked shards |
| **Disk Space (`C:`)** | `406.35 GB` used / **`40.93 GB` free** | Critical storage constraint: full-corpus uncompressed dense `float32` tensors across `~2.44M` overlapping chunks would require `>100 GB` and exceed free disk |
| **PyTorch / PyG** | `torch: NOT_INSTALLED`, `torchvision: NOT_INSTALLED`, `torchaudio: NOT_INSTALLED`, `torch_geometric: NOT_INSTALLED` | Intentionally left uninstalled during Phase 2A |
| **Installed Core Stack** | `numpy==1.23.5`, `pandas==1.5.3`, `scipy==1.10.1`, `scikit-learn==1.1.3`, `duckdb==2.0.1`, `pyarrow==16.0.0`, `lightgbm==4.3.0`, `xgboost==1.7.6`, `catboost==1.2.5`, `pydantic==2.13.5`, `fastapi==0.141.1`, `pyyaml==6.0.4`, `pytest==9.0.2` | PyTorch `2.4.x` / `2.5.x` wheels bundle NumPy `2.x` dependencies in some builds; must pin `numpy<2` or isolate in a dedicated venv |

**Recommended Isolated Environment for Phase 2B:**  
Create an isolated virtual environment (`.venv-phase2b` on a drive with `>= 60 GB` headroom or pruned shard cache) using Python `3.11.9` with:
- `torch==2.5.1+cu124` (compatible with Driver `566.07` / CUDA `12.7` backward compatibility, requires no local `nvcc` for pure PyTorch Transformer ops),
- `"numpy<2,>=1.26"` (or `1.23.5` if sharing serialized pickled artifacts), `duckdb==2.0.1`, `pyarrow==16.0.0`, `scikit-learn>=1.3` (optional faster `StratifiedGroupKFold` only if canonical split manifest Parquet is reused verbatim from `build_canonical_fold_manifest()`).

---

## 2. Transaction Source Audit (Stage B)

### 2.1 Non-Transaction Reference Tables (`160,153` Accounts)

| Table | Rows | Columns | Verified Key Null Rates & Governance Notes |
|---|---:|---:|---|
| `data/accounts.parquet` | `160,153` | `22` | `0.000%` null PK/status/opening date; `branch_pin` `9.681%`, `avg_balance` & `monthly_avg_balance` `5.912%`, `last_mobile_update_date` `84.868%`, `freeze_date` `92.644%`, `unfreeze_date` `97.686%` (**freeze cols prohibited from sequence features**) |
| `data/accounts-additional.parquet` | `160,153` | `2` | `account_id`, `scheme_code` (`0.000%` nulls) |
| `data/customer_account_linkage.parquet` | `160,153` | `2` | `customer_id`, `account_id` (`0.000%` nulls; `159,416` unique `customer_id`s) |
| `data/train_labels.parquet` | `96,091` | `5` | `account_id`, `is_mule` (`0.000%` nulls; `2,683` positives = `2.792%`); `mule_flag_date` & `flagged_by_branch` `97.208%` null, `alert_reason` `97.463%` null |
| `data/test_accounts.parquet` | `64,062` | `1` | `account_id` only (`0.000%` nulls; unlabelled inference cohort) |
| `data/serving/account_dimension.parquet` | `160,153` | `35` | Serving join table carrying masked PII display columns (only `account_opening_date` projected for left-censoring checks) |

### 2.2 Primary Transactions vs. `transactions_additional` Structural Discovery

- **Primary Transactions (`data/transactions/batch-*/*.parquet`):** **`396` files**, **`397,875,323` rows**, `8` columns (`transaction_id`, `account_id`, `transaction_timestamp`, `mcc_code`, `channel`, `amount`, `txn_type`, `counterparty_id`). Ordered by `account_id` across `part_0001..part_0395` plus overlapping `batch-4/part_0396.parquet` (`670,496` rows).
  - Sampled audit across `part_0001`, `part_0150`, `part_0250`, `part_0396` (`3,670,496` rows): `0` nulls in all `8` columns; `txn_type` strictly `D` (`1,960,193`) and `C` (`1,710,303`); **`35` distinct channels** (`UPC`, `UPD`, `IPM`, `NTD`, `END`, `P2A`, `FTD`, `STD`, ...); **`65` distinct `mcc_code` values**; `15,630` negative amounts (`0` zero amounts); `40,976` `BANK_INTEREST` system postings; `38,686` `ACCT_*` counterparties; `3,590,834` `CP_*` counterparties; `356` post-cutoff rows (`2025-07-01..2025-07-12T18:00:00Z`) all residing in `part_0396`.
  - Full-corpus pre-cutoff checks confirm **`397,874,967` pre-cutoff rows**, **`356` post-cutoff rows**, **`1,960,227` negative postings (`0.4927%`)**, and **`28,227 / 160,153` (`17.63%`) left-censored accounts** (`account_opening_date < 2020-07-01`, including `17,012 / 96,091` train accounts).
- **Critical Stage B Discovery on `transactions_additional` (`311` files):**  
  Inspecting Parquet footers across all `311` files in `data/transactions_additional/batch-*/*.parquet` revealed **`397,875,323` total rows** spanning `TXN_0000000000` (`batch-1/part_0001.parquet`) through `TXN_0397875322` (`batch-4/part_0310b.parquet`), with **`311 / 311` (`100%`) complete `transaction_id` min/max statistics** (readable in `0.13s`). The earlier Phase 0/Phase 1 assumption that `batch-4/part_0311..part_0396` lacked enrichment resulted from matching by **partition filename** (`part_N`), whereas `transactions_additional` shards ~1.28M rows per file sorted by `transaction_id` rather than aligning 1:1 with the ~1.0M-row `account_id`-sorted primary partitions (`e.g.`, `ACCT_076151` in `batch-2/part_0150` has `TXN_0150568944..TXN_0150583968`, whereas `transactions_additional/batch-2/part_0150` holds `TXN_0191694976..TXN_0193080260`). Upgrading `sequence_builder.py` to prune `transactions_additional` by `transaction_id` footer bounds recovered **`100%` (`81,968 / 81,968`)** enrichment alignment in the pilot.
- **Sampled `transactions_additional` Null Rates (`5,060,294` rows across `part_0001`, `part_0150`, `part_0250`, `part_0310a`):**
  - `0.00%` null: `transaction_id`, `mnemonic_code`, `balance_after_transaction`, `part_transaction_type` (`CI`, `BI`, `IP`, `IC`), `transaction_sub_type` (`normal`, `cash`, `loan`).
  - Sparse / partial enrichment fields: `ip_address` **`65.45%` null**, `latitude` & `longitude` **`69.59%` null**, `atm_deposit_channel_code` **`99.73%` null** (`CDM`, `CRM` when present).

---

## 3. Canonical Event Schema (Stage C)

Implemented in `src/ml/temporal/event_schema.py` (`EVENT_SCHEMA_VERSION = "event_v1.0"`, `ENRICHMENT_SCHEMA_VERSION = "enrichment_v1.0"`).

- **Decoupled Two-Block Architecture:** Primary sequence events depend strictly on the `8` ubiquitous primary columns; optional enrichment features reside in a decoupled block that defaults cleanly to `0.0` / `<MISSING>` with `enrichment_row_available = 0.0` if enrichment files are absent or disabled.
- **Core Numeric & Indicator Tensor (`19` dims, `float32`) + Optional Fourier (`16` dims) = `35` dims (or `41` with enrichment):**
  - *Fold-Locally Scaled Continuous (`7`):* `log1p_abs_amount`, `signed_log1p_amount`, `delta_t_log1p_sec`, `delta_t_hours_clipped`, `delta_since_last_inflow_log1p`, `delta_since_last_outflow_log1p`, `elapsed_since_window_start_log1p`.
  - *Bounded Cyclic & Semantic Indicators (`12`, unscaled):* `is_first_event`, `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `is_weekend`, `has_prior_inflow`, `has_prior_outflow`, `is_negative_posting`, `is_zero_or_invalid_amount`, `counterparty_available`, `is_system_counterparty`.
- **Core Categorical ID Tensor (`5` dims, `int32`; `<PAD>=0`, `<UNK>=1`, `<MISSING>=2`):**
  - `flow_class` (closed Phase 1 `NegativePostingClass` enum: `POSITIVE_INFLOW=2`, `POSITIVE_OUTFLOW=3`, `NEGATIVE_REVERSAL_OR_ADJUSTMENT=4`, `AMBIGUOUS_DIRECTION=5`, `ZERO_OR_INVALID=6`), `txn_type` (`C`, `D`, `<UNK>=1`), `channel` (fold-local vocab), `mcc_code` (fold-local vocab), `counterparty_type` (`MISSING=2`, `INTERNAL_ACCOUNT=3`, `EXTERNAL_COUNTERPARTY=4`, `SYSTEM=5`, `OTHER=6`).
- **Optional Enrichment Block (`6` numeric/availability cols + `3` categorical cols):**
  - `signed_log1p_balance_after` (scaled fold-locally only over `balance_available==1`), `enrichment_row_available`, `balance_available`, `geo_available`, `ip_available`, `atm_deposit_available`, plus `part_transaction_type`, `transaction_sub_type`, `atm_deposit_channel_code`.
- **Explicit Exclusion Guard (`FORBIDDEN_EVENT_MODEL_FIELDS`):** Programmatically blocks `is_mule`, `mule_flag_date`, `alert_reason`, `flagged_by_branch`, `freeze_date`, `unfreeze_date`, `account_status`, `account_id`, `customer_id`, raw PII (`name`, `phone_number`, `address`, `date_of_birth`, `pan_available`, `aadhaar_available`), and raw `latitude`, `longitude`, `ip_address` from ever entering model tensors.

---

## 4. Temporal Encoding Design (Stage D)

Implemented in `src/ml/temporal/time_encoding.py`:
1. **Normalized UTC Timestamps & Tie-Breaking:** Events are parsed in UTC and deterministically sorted by `(ts_utc, transaction_id)` ascending; `dt_prev_sec = 0.0` at simultaneous timestamps is explicitly separated from index `0` via `is_first_event`.
2. **Inter-Event Elapsed Measures:** `delta_t_log1p_sec = log1p(dt_prev_sec)` and `delta_t_hours_clipped = min(dt_prev_sec / 3600, 2160.0)` (capped at the `90`-day dormancy policy horizon).
3. **Cyclic Calendar Features:** Continuous UTC `hour_of_day` mapped onto `(sin, cos)` over `24h`; `day_of_week` mapped onto `(sin, cos)` over `7d`, plus `is_weekend`.
4. **Semantically Supported Cross-Direction Timers:** `delta_since_last_inflow_log1p` and `delta_since_last_outflow_log1p` (paired with `has_prior_inflow` and `has_prior_outflow`) are advanced **only** by verified `POSITIVE_INFLOW` and `POSITIVE_OUTFLOW` events; negative postings (`amount < 0`) and unknown `txn_type` rows never corrupt directional timers.
5. **Multi-Scale Log-Fourier Basis & Phase 2B Time2Vec:** `compute_log_fourier_time_basis` computes `16`-dim `sin/cos` projections over `8` log-spaced periods `[1m, 10m, 1h, 6h, 24h, 7d, 30d, 180d]`. `describe_phase2b_time2vec_spec` specifies the learnable Phase 2B `Time2Vec(dt) = [w_0 * log1p(dt) + b_0, sin(w_k * dt + phi_k)]` layer (`17` dims, zero-masked on padded tokens).

---

## 5. Full-Corpus Sequence-Length & Duration Distribution (Stage E)

Measured via full-396-file out-of-core DuckDB scan (`55.31s`) enforcing `ts_utc <= 2025-06-30T23:59:59Z`:

| Cohort | Accounts | Total Pre-Cutoff Txns | Min | P25 | Median | Mean | P75 | P90 | P95 | P99 | Max | > 256 Txns | > 512 Txns | > 1,024 Txns | > 2,048 Txns | Median Span (d) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All Accounts (`ALL_160153`)** | `160,153` | `397,874,967` | `5` | `1,195` | `1,953` | `2,484.34` | `3,160.0` | `4,860.8` | `6,268.4` | `10,099.0` | `15,148` | `155,843` (`97.31%`) | `151,859` (`94.82%`) | `129,599` (`80.92%`) | `75,829` (`47.35%`) | `811.7` |
| **Labelled Train (`TRAIN_96091`)** | `96,091` | `237,808,380` | `5` | `1,189` | `1,945` | `2,474.82` | `3,144.5` | `4,848.0` | `6,246.0` | `10,084.5` | `15,148` | **`93,388` (`97.19%`)** | **`91,002` (`94.70%`)** | **`77,585` (`80.74%`)** | `45,257` (`47.10%`) | `812.1` *(min `1.2`, max `1,825.0`)* |
| **Train Mule (`is_mule=1`)** | `2,683` | `5,243,926` | `5` | `774` | `1,553` | `1,954.50` | `2,598.0` | `4,106.0` | `5,271.8` | `8,871.1` | `15,064` | `2,340` (`87.22%`) | `2,192` (`81.70%`) | `1,806` (`67.31%`) | `966` (`36.00%`) | `768.0` *(min `1.2`, max `1,824.9`)* |
| **Train Legit (`is_mule=0`)** | `93,408` | `232,564,454` | `5` | `1,201` | `1,955` | `2,489.77` | `3,161.0` | `4,867.0` | `6,267.6` | `10,107.8` | `15,148` | `91,048` (`97.47%`) | `88,810` (`95.08%`) | `75,779` (`81.13%`) | `44,291` (`47.42%`) | `813.1` |
| **Unlabelled Test (`TEST_64062`)** | `64,062` | `160,066,587` | `5` | `1,201` | `1,966` | `2,498.62` | `3,182.0` | `4,877.0` | `6,297.0` | `10,132.4` | `15,079` | `62,455` (`97.49%`) | `60,857` (`95.00%`) | `52,014` (`81.19%`) | `30,572` (`47.72%`) | `810.8` |

---

## 6. Windowing Policy Recommendation (Stage E)

Because **`97.19%`** of labelled accounts exceed `256` transactions and **`80.74%`** exceed `1,024` (with mules systematically shorter on average at median `1,553` vs. `1,955` for legit), naively slicing the last `256` events discards >85% of median history and introduces severe length-truncation bias. Conversely, full `L=15,148` self-attention exceeds the `RTX 3050` `4 GB` VRAM envelope.

| Strategy | History Coverage | VRAM Feasibility (`4 GB`) | Investigative / Temporal IoU Alignment | Recommendation |
|---|---|---|---|---|
| 1. `RECENT_FIXED_WINDOW` (`L=256`) | Discards `>85%` of median history; silent historical loss | High | Loses early takeover/dormancy shifts | Reject as primary (explicitly flagged if used) |
| 2. `NON_OVERLAPPING_CHUNKS` (`L=256, S=256`) | `100%` events retained | High | Splits rapid bursts at arbitrary 256 boundaries | Secondary ablation |
| **3. `FULL_OVERLAPPING_CHUNKS` (`L=256, S=192`) + Hierarchical MIL Pooling** | **`100%` events retained (`64`-event overlap)** | **High (`L=256` fits easily in `4 GB`)** | **Chunk `[start_ts, end_ts]` scores localize suspicious windows for Temporal IoU** | **RECOMMENDED DEFAULT** |
| 4. `TIME_BOUNDED_CHUNKS` (`90d` caps) | `100%` events retained | Variable (high-activity bursts overflow `256`) | Clean calendar windows | Implemented for motif alignment checks |

Every account preserves `original_event_count`, `events_retained`, `events_excluded`, `num_chunks`, `historical_coverage_ratio`, and `history_truncated` inside `SequenceCoverageMetadata`, and all chunks inherit identical customer-level `fold_id`.

---

## 7. Fold Manifest and Leakage Checks (Stage F)

No serialized fold-assignment table existed in `models/`, `output/`, `audit/`, or `data/`. `src/ml/temporal/fold_manifest.py` therefore reconstructs and verifies the exact split from `scripts/retrain_leakage_free_ensemble.py`:
- **Configuration:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `customer_id` on `train_labels.parquet` inner-joined to `customer_account_linkage.parquet` and `features/all_features_v4.parquet` (`exact order == True`).
- **Canonical Fold Counts (Reproduced Bitwise):**
  - Fold `1`: `val=19,228` (`pos=519`, `2.6992%`), `train=76,863` (`pos=2,164`), **`0` shared `customer_id`s**
  - Fold `2`: `val=19,212` (`pos=544`, `2.8316%`), `train=76,879` (`pos=2,139`), **`0` shared `customer_id`s**
  - Fold `3`: `val=19,212` (`pos=518`, `2.6962%`), `train=76,879` (`pos=2,165`), **`0` shared `customer_id`s**
  - Fold `4`: `val=19,215` (`pos=524`, `2.7270%`), `train=76,876` (`pos=2,159`), **`0` shared `customer_id`s**
  - Fold `5`: `val=19,224` (`pos=578`, `3.0067%`), `train=76,867` (`pos=2,105`), **`0` shared `customer_id`s**
- **Cross-Split Bridge Flagging:** All `64,062` test accounts carry `split="test"`, `fold_id=None`, and `has_cross_split_customer_bridge=True` for the `343` `customer_id`s shared between `train_labels` and `test_accounts`.
- **Canonical Manifest Digest:** `manifest_sha256 = "65c6de2a87b61b6143c7b666c48de7985be31b11bcb58a81f45cd1af8dda1554"`.

---

## 8. Fold-Local Preprocessing Methodology (Stage G)

Implemented in `FoldLocalEventPreprocessor` (`src/ml/temporal/event_encoder.py`):
- **Training-Only Fitting:** Given held-out validation fold `k`, `fit(...)` computes `float64` Welford/moment means and standard deviations exclusively on training-fold accounts (`fold_id != k`) for the `7` core unbounded continuous features (plus `signed_log1p_balance_after` computed strictly over `balance_available==1` rows), with `std` floored at `1e-6 -> 1.0` and `clip_z = 10.0`. Cyclic and binary indicators remain untouched.
- **Unknown-Safe Categorical Encoding:** Closed enums (`flow_class`, `txn_type`, `counterparty_type`) use frozen IDs; dynamic vocabularies (`channel`, `mcc_code`, `part_transaction_type`, `transaction_sub_type`, `atm_deposit_channel_code`) are built from sorted training-fold categories with `0=<PAD>`, `1=<UNK>`, `2=<MISSING>`. Any validation/test unseen token maps to `<UNK>=1`.
- **Reproducible Serialization:** `to_dict()` / `from_dict()` / `save_json()` record `fold_id`, `n_train_accounts`, `n_train_events`, exact `means`/`stds`, `vocabs`, and deterministic `artifact_sha256`.

---

## 9. Implemented Modules (Stage H)

All modules created under `src/ml/temporal/` (zero PyTorch imports):
1. `src/ml/temporal/__init__.py` — package public exports.
2. `src/ml/temporal/event_schema.py` — `EventFeatureSpec`, `SequenceCoverageMetadata`, `AccountSequenceChunkRef`, closed semantic vocabularies, and `FORBIDDEN_EVENT_MODEL_FIELDS`.
3. `src/ml/temporal/time_encoding.py` — UTC elapsed deltas, cyclic features, semantically guarded cross-direction inflow/outflow timers, `compute_log_fourier_time_basis`, and Phase 2B `Time2Vec` specification.
4. `src/ml/temporal/sequence_windowing.py` — `WindowingStrategy` (`FULL_OVERLAPPING_CHUNKS`, `NON_OVERLAPPING_CHUNKS`, `RECENT_FIXED_WINDOW`, `TIME_BOUNDED_CHUNKS`), attention/padding masks, chunk estimation, and non-silent truncation reporting.
5. `src/ml/temporal/fold_manifest.py` — `StratifiedGroupKFold` canonical reproduction, `verify_fold_manifest`, chunk fold attachment, and PII-free Parquet/JSON export.
6. `src/ml/temporal/sequence_builder.py` — streaming partition loader reusing `src/ml/motifs/transaction_semantics.py` plus `transaction_id` footer-pruned `transactions_additional` lookup (`_ENRICHMENT_FOOTER_CACHE`).
7. `src/ml/temporal/event_encoder.py` — `FoldLocalEventPreprocessor` (fold-local numeric scaler + unknown-safe vocabularies + SHA-256 serialization).
8. `src/ml/temporal/sequence_validation.py` — strict runtime invariant checkers (chronology, cutoff, negative-posting separation, unknown `txn_type`, mask parity, no event gap, customer fold isolation).
9. `src/ml/temporal/sequence_dataset.py` — `EncodedSequenceBatch`, `build_account_sequences_from_source`, `encode_windowed_dataset`, `save_pilot_artifacts`, and `assert_safe_output_dir` protected-path guardrails.

---

## 10. Synthetic & Pipeline Unit Test Results (Stage I)

Executed `pytest tests/test_phase2a_temporal_pipeline.py -v`: **`9 / 9` passed (`63.18s`)**, covering:
- Schema dimensions & `FORBIDDEN_EVENT_MODEL_FIELDS` rejection (`test_event_schema_and_forbidden_fields`),
- Chronological sort, identical-timestamp `(ts_utc, transaction_id)` tie-breaking, UTC cutoff enforcement, deduplication, and negative-posting timer isolation (`test_chronology_tie_break_cutoff_and_negative_posting_isolation`),
- Unknown `txn_type` -> `AMBIGUOUS_DIRECTION`, missing/system counterparties, and partial enrichment without raw IP/lat/lon exposure (`test_unknown_txn_type_missing_counterparty_and_missing_enrichment`),
- Empty accounts, `FULL_OVERLAPPING_CHUNKS` lossless event coverage, explicit `RECENT_FIXED_WINDOW` truncation metadata, and `TIME_BOUNDED_CHUNKS` (`test_windowing_strategies_empty_and_no_silent_truncation`),
- Multi-account customer fold alignment, fold-local scaler/vocab fit (`UNK_ID=1` on unseen validation/test tokens), padding mask & `PAD_ID=0` checks, JSON round-trip SHA-256 parity, repeated-execution determinism, and protected-path guard (`test_fold_manifest_fold_local_preprocessing_and_determinism`),
- Input partition ordering independence (`test_partition_order_independence_on_parquet_parts`),
- Exact `StratifiedGroupKFold` reproduction across `160,153` accounts (`test_canonical_fold_manifest_reproduces_gbdt_split`),
- Multi-scale log-Fourier shape & `[-1, 1]` bounds (`test_log_fourier_basis_shape_and_bounds`),
- Cross-partition `transactions_additional` footer-pruned resolution across mismatched partition/batch names (`test_enrichment_resolves_across_mismatched_partition_names`).

---

## 11. Controlled Real-Account Pilot Results (Stage J)

Executed `scripts/run_phase2a_pilot.py` over **16 real accounts** spanning low (`5`), near-median (`1,787` / `2,066`), high (`4,038` / `5,845`), very high (`14,547`–`15,148`), multi-partition + `part_0396`, post-cutoff (`39` rows), negative-posting (`407` rows), left-censored (`4` accounts), a real 2-account customer pair (`ACCT_001282` + `ACCT_001283`, both in `fold=4`), and unlabelled test accounts, writing solely to external scratch output:

| Aggregate Pilot Metric | Measured Value |
|---|---:|
| Pilot Accounts | `16` (`5` folds represented + test split) |
| Rows Scanned / Distinct Partitions Examined | `82,007` rows / `15` partitions |
| Events Retained / Post-Cutoff Excluded / Negative Isolated | `81,968` retained / `39` excluded / `407` isolated |
| `transactions_additional` Rows Matched | **`81,968 / 81,968` (`100.0%`)** via `transaction_id` footer pruning |
| Output Chunks (`sequence_count`, `L=256`, `S=192`) | **`431` chunks** (`numeric_tensor`: `(431, 256, 41)`, `categorical_tensor`: `(431, 256, 8)`) |
| Peak Python Heap (`tracemalloc`) | `106.68 MB` |
| Processing Time | `manifest: 43.982s` + `build: 49.285s` + `encode: 7.929s` (`59.195s` build+encode total) |
| Disk Usage (`npz` + chunk/fold Parquets + JSON) | `7,429,709` bytes (`~7.09 MB`) |
| Validation Failures / Fold Isolation Violations | **`0` / `0`** |
| Determinism Digests | `dataset_sha256: 8174782af835...`, `preprocessor_sha256: fbaf1b8dff2e...` |

---

## 12. Proposed Temporal Transformer Architecture for Phase 2B (Stage K)

*Proposal only — not trained or evaluated in Phase 2A.*

### 12.1 Model & Optimization Specification (Calibrated for `RTX 3050` `4 GB` VRAM)
- **Per-Event Input Projection:**
  - `numeric_dim = 41` (or `25` core + optional `6` enrichment + `Time2Vec` `17` dims replacing fixed Fourier).
  - `categorical_dim = 8` learned embeddings (e.g., `flow_class`: `8d`, `txn_type`: `4d`, `counterparty_type`: `8d`, `channel`: `16d`, `mcc_code`: `16d`, optional enrichment embeddings `4d–8d` each) concatenated with projected continuous + `Time2Vec` vector -> `LayerNorm` + Linear -> **`d_model = 128`**.
- **Chunk Encoder Backbone (Intra-Chunk):**
  - `n_layers = 3` (pre-LN TransformerEncoder layers), **`n_heads = 4`** (`head_dim = 32`), **`d_ff = 256`**, `dropout = 0.15`, GELU activation, `max_seq_len = 256`.
  - **Masking:** `src_key_padding_mask = ~attention_mask` so padded steps receive `-inf` attention weights and zero contribution to attention pooling.
- **Hierarchical Account Pooling & Temporal Localization Head:**
  - Gated attention pooling over valid tokens inside each chunk `k` produces chunk vector $z_k \in \mathbb{R}^{128}$ (plus auxiliary chunk-level mule score $\hat{p}_k$ aligned to `[chunk_start_ts, chunk_end_ts]` for investigative temporal IoU), followed by cross-chunk gated attention pooling across the account's `K` chunks (`max ~79` chunks for `15,148` txns) -> account logit $\hat{y}$.
- **Training Recipe & Imbalance Controls:**
  - **Optimizer & Schedule:** `AdamW(lr=3e-4, weight_decay=1e-2)`, linear warmup (`5%`) + cosine decay.
  - **Precision & Batching:** `torch.amp.autocast('cuda', dtype=torch.bfloat16/float16)` + gradient accumulation: micro-batch **`4`–`8` accounts (`~40–80` chunks/step)** accumulating to effective batch `32` accounts (`256`–`640` chunks).
  - **Imbalance & Early Stopping:** Fold-local positive class weight (`pos_weight = min(n_neg/n_pos, 10.0)` matching GBDT's `10.0` cap, or `BCE` + focal loss ablation), early stopping on held-out fold **`average_precision_score`** (patience `5` epochs) strictly inside the canonical `5`-fold `StratifiedGroupKFold`.
- **Resource Budget Estimate (`RTX 3050` `4 GB`):** Model params `~650K` (`~2.6 MB` fp32); `batch=64` chunks at `L=256, d=128, 3 layers` activations/gradients `~180–350 MB` (`< 1.2 GB` peak VRAM including CUDA context, safely below the `~3.1 GB` free headroom on `4 GB` VRAM); host RAM `< 2.5 GB` via out-of-core shard streaming.

### 12.2 Architectural Trade-Off Comparison (Hypothesis for Phase 2B Validation)

| Dimension | Simple Temporal Statistical Baseline (e.g. windowed counts/velocities + Logistic/LGB) | Frozen `v7_GBDT_Ensemble` (`128` Tabular Features) | Proposed Hierarchical Temporal Transformer (Phase 2B) |
|---|---|---|---|
| **Input Representation** | Hand-crafted window aggregates | `128` engineered account/network/balance features (`AP=0.74630`, `AUC=0.95078`) | Chronological raw event sequences (`L=256`, `stride=192`) + Time2Vec |
| **Strengths** | Fast (`<5s`), transparent, low compute | Strong tabular discrimination, calibrated (`ECE=0.00531`), captures branch/customer ratios | Models sequential order, burst cadence, rapid reversal/inflow transitions, and chunk-level temporal localization without hand-coded thresholds |
| **Weaknesses / Risks** | Misses fine event ordering | Static lifetime compression; `21` `ARTIFACT_ONLY` + `4` `UNKNOWN_PROVENANCE` features | Higher compute (`4 GB` VRAM batch cap); unverified predictive lift until Level 4 nested CV |

---

## 13. Remaining Data & Compute Limitations

1. **Disk Headroom (`40.93 GB` free on `C:`):** Storing dense uncompressed `float32` tensors for all `~2.44M` overlapping chunks (`~2.44M × 256 × 41 × 4 B ≈ 102 GB` uncompressed) exceeds free disk! Phase 2B full-corpus training must either stream compact **event-level** Parquet shards (chunking/padding on the fly in DataLoader `collate_fn`, requiring only `~12–18 GB` compressed for `397.87M` events) or materialize only one split/batch at a time.
2. **GPU VRAM & `nvcc` Absence (`4 GB` RTX 3050):** No CUDA compiler limits custom C++/CUDA kernels (`torch_geometric` sparse ops must use prebuilt wheels or pure PyTorch index_add), and `4 GB` VRAM mandates `L=256` hierarchical chunking instead of full-account attention.
3. **`StratifiedGroupKFold` Latency in `sklearn==1.1.3`:** Constructing all 5 folds over `95,820` customer groups takes `~40–44s` per invocation; Phase 2B should persist the deterministic `FoldManifest` once to an external cache and verify `manifest_sha256`.
4. **Scientific & Label Boundaries:** Zero genuinely untouched holdout exists (`96,091` train exposed during v1–v7; `64,062` test unlabelled; `343` shared `customer_id`s bridging train/test; `17` mixed-label multi-account train customers; `754` post-cutoff `mule_flag_date` flags).
5. **Observation Boundaries:** `17.63%` (`28,227`) accounts are left-censored prior to `2020-07-01`; `transactions_additional` has `65.45%` null `ip_address`, `69.59%` null `lat/lon`, and `99.73%` null `atm_deposit_channel_code`; raw IP/geo values are excluded from features.

---

## 14. Full Backend Test Results

- **`pytest` Full Suite (after all Phase 2A edits):** **`313 / 313` passed** (`304` Phase 0.5–1C unit + E2E baseline + `9` new Phase 2A tests in `tests/test_phase2a_temporal_pipeline.py`), zero regressions.
- **Phase 1C Diagnostics CLI (`scripts/phase1c_eval_diagnostics.py --skip-data`):** **`PASS` (`exit 0`)**, `verified_count: 11/11`, `pii_exposed: false`.

---

## 15. Protected Artifact SHA-256 Verification (`11 / 11`)

Verified via `scripts/phase1c_eval_diagnostics.py --skip-data` post-Phase-2A edits:

| Protected Artifact | Verified SHA-256 Digest | Status |
|---|---|---:|
| `models/lgb_models.pkl` | `429b1435096d13c26290887e5e0dd85cdddd18f3d7ceb1fe3b183e199853d9d7` | **PASS** |
| `models/xgb_models.pkl` | `fd8b94e7863047b3d178655e4a97cd08fb6d3de45413774378f5f806efbabfdf` | **PASS** |
| `models/cb_models.pkl` | `46f00241ac150ce241f765f5525e432c2bba8e48bce2b256c73be793146f2c0a` | **PASS** |
| `models/feature_cols.pkl` | `27df7fea6a683207ab1761dc8f5cdcc6ddfe8bbfc92f902088828dd37eb7a7ad` | **PASS** |
| `models/ensemble_weights.pkl` | `95d9696228e73fa627800356e402c4ca55dbf1a94cbccf6b6ebf32ebfa2e6eb0` | **PASS** |
| `models/best_threshold.pkl` | `eb8a9aef66bf386390319a2e158516fb14cfc0a32192a0cdc96a452e0b27d756` | **PASS** |
| `models/score_transform.pkl` | `9441f2a419b3167e0d940bf01befb1238fbed6df086902c505a29a307e13c74b` | **PASS** |
| `models/model_registry.json` | `27d48fcccb5ce49f9b64f1474605fae3d8092a3605b7fa88a0240346163972c0` | **PASS** |
| `data/serving/account_dimension.parquet` | `3600027400b2791a84041ecf681d3b5a5fb8327e65d8be43d5e25bd2f751a419` | **PASS** |
| `data/serving/account_predictions.parquet` | `fbc279167ebd32251e54272e57e0af543357a4a9f1d1244294bd92e6e4d7b61b` | **PASS** |
| `features/all_features_v4.parquet` | `4a4e9c9239cb64cd2c4505c6db375928a60c4b716b181a2762e91fe7734a0149` | **PASS** |

---

## 16. Exact Files Created and Changed

**Created in Repository (`Phase 2A`):**
- `src/ml/temporal/__init__.py`
- `src/ml/temporal/event_schema.py`
- `src/ml/temporal/time_encoding.py`
- `src/ml/temporal/sequence_windowing.py`
- `src/ml/temporal/fold_manifest.py`
- `src/ml/temporal/sequence_builder.py`
- `src/ml/temporal/event_encoder.py`
- `src/ml/temporal/sequence_validation.py`
- `src/ml/temporal/sequence_dataset.py`
- `tests/test_phase2a_temporal_pipeline.py`
- `scripts/run_phase2a_pilot.py`
- `docs/phase2a_report.md`

**External Scratch Artifacts (Outside Repo):**
- `phase2a_discovery.py`, `check_add_match.py`, and `phase2a_pilot/` (`sequence_tensors.npz`, `chunk_manifest.parquet`, `coverage_report.json`, `preprocessor_fold_1.json`, `pilot_fold_manifest.parquet`, `pilot_summary.json`).

**Modified Pre-Existing Files:** None in `Phase 2A` (all Phase 0.5–1C files preserved untouched).

---

**PHASE 2A COMPLETE**
