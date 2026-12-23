# Phase 1C Out-of-Core Batch Scoring Architecture & Controlled Dry-Run Benchmark

> **Scope & Claim Boundary**
>
> - **Executed:** Hardened out-of-core batch engine (`src/ml/motifs/batch_runner.py`), isolated dry-run CLI (`scripts/run_motif_batch_dry_run.py`), synthetic unit/integration test suite (`tests/test_phase1c_batch_runner.py`), and a **controlled 25-account stratified dry-run** outputting exclusively to an isolated external scratch directory (`phase1c_dry_run/`).
> - **NOT Executed:** Full-corpus `160,153`-account batch scoring was **intentionally NOT executed**. Full-corpus memory and disk figures in Section 11 are engineering capacity budgets derived from the `396`-partition footer catalog and measured dry-run worker telemetry, not a full-corpus wall-clock measurement.
> - **Protected Artifacts & Governance:** Zero writes occur inside `data/`, `data/serving/`, `features/`, `models/`, `configs/`, `output/`, or `src/`. All motif and episode thresholds in `configs/motif_rules_v1.yaml` remain frozen, and zero customer PII or `is_mule` labels are projected or persisted.

---

## 1. System Overview & Verified Corpus Parameters

The MULE-X Phase 1C batch scoring architecture computes account-level temporal motif summary features (`MOTIF_FEATURE_VERSION = "motif_v1.0"`) over the verified transaction corpus:

| Corpus / Metadata Component | Measured Scope (Read-Only Footer Audit) | Notes / Projection Rules |
|---|---|---|
| Primary transactions (`data/transactions/batch-*/*.parquet`) | `396` files (`7.999 GB`), `397,875,323` rows, `426` row groups | `395` monotonic `sequential` partitions + `1` `overlapping` tail (`batch-4/part_0396.parquet`) |
| Overlapping tail (`batch-4/part_0396.parquet`) | `670,496` rows (`15.72 MB`), `1` row group (`ACCT_000008..ACCT_200190`) | Pre-sharded in Stage 1 by chunk split keys |
| Enrichment (`data/transactions_additional/batch-*/*.parquet`) | `311` files (`8.207 GB`) | `batch-4/part_0311..part_0396` lack enrichment files; tracked without blocking motif rules |
| Account universe (`data/serving/account_predictions.parquet`) | `160,153` accounts (`ACCT_000000..ACCT_200190`) | Projects strictly `["account_id"]` (zero PII) |
| Opening dates (`data/serving/account_dimension.parquet`) | `160,153` accounts | Projects strictly `["account_id", "account_opening_date"]` (never `masked_name`, `masked_phone`, `masked_address`, `customer_id`, `customer_age`, `gender`, or `is_mule`) |
| Output schema (`MOTIF_FEATURES_ARROW_SCHEMA`) | `21` columns (`account_id`, `motif_feature_version`, `observation_cutoff`, `13` `m_*` columns, `5` operational status/coverage columns) | Exact parity with `TemporalMotifDetector.detect_from_dataframe` + `extract_motif_summary_features` |

---

## 2. Dimension 1 — Reusable Footer Metadata Catalog

`build_or_load_footer_catalog(...)` maintains a persistent `footer_catalog.json` keyed by normalized `(abs_path, size_bytes, mtime_ns)`:

- **Incremental cache reuse:** Unchanged Parquet files reuse cached row counts, row-group `account_id` min/max bounds, and roles with zero `pq.read_metadata` calls; modified or new files are re-inspected, deleted files are dropped, and enrichment availability updates trigger an atomic catalog rewrite.
- **Conservative fallback parity with `transaction_semantics.py`:** `_inspect_parquet_footer` validates `md.num_columns == len(arrow_schema)`, verifies `account_id` is string/binary/string-dictionary (`is_str_like`), checks `md.schema.column(col_idx).name == "account_id"`, and rejects inverted row-group bounds (`lo > hi`). Any file lacking valid statistics falls back to `has_stats=False, partition_role="unindexed"`.
- **Digit-prefix safe enrichment matching:** `_find_enrichment_files` checks exact label matches and split-stem matches while guarding numeric boundaries (`part_1` never matches `part_10`), and `_check_enrichment_from_catalog` trusts the cached `enrichment_available` boolean instead of re-globbing per account.

---

## 3. Dimension 2 — Overlapping-Tail Partition Handling (`part_0396`)

Naive per-partition streaming fails when a partition spans the entire account keyspace (`batch-4/part_0396.parquet` overlaps `ACCT_000008..ACCT_200190`).

1. **Activity-Selection classification (`_classify_catalog_entries`):** Readable indexed partitions are sorted by `(account_id_max, account_id_min, label, abs_path)`. A greedy interval pass builds the non-overlapping `sequential` backbone (`395` partitions where `lo >= prev_max`) and isolates any remaining overlapping or unindexed partitions (`batch-4/part_0396.parquet`, plus any `unindexed` files) into `spill_entries`.
2. **Stage 1 streaming pre-sharding (`_stage1_presherd_spillover`):** Each spillover partition is queried once via DuckDB (`SET TimeZone = 'UTC'`, `account_id IS NOT NULL`, `CAST(transaction_timestamp AS VARCHAR)`, `TRY_CAST(mcc_code AS BIGINT)`), routed by half-open chunk split keys `[split_keys[c], split_keys[c+1])` via `bisect_right`, normalized into `_SPILLOVER_ARROW_SCHEMA` (handling `TIMESTAMPTZ` and nullable `mcc_code`), and written to per-chunk `spillover/chunk_{cid:04d}.parquet` shards with SHA-256 checksums recorded in `plan.json`.
3. **Target filtering & resume integrity:** `_stage1_presherd_spillover` always filters by `target_accounts`, and `_execute_chunk_worker` re-validates `spillover_sha256` (raising `FileNotFoundError` / `ValueError` if missing or tampered) and filters loaded spillover rows to `task.chunk_target_accounts`.

---

## 4. Dimension 3 — Partition-Oriented Single-Pass Streaming

Instead of `160,153 x 396` point lookups, `_plan_chunks` partitions the `sequential` backbone (`seq_all` sorted by `(account_id_min, account_id_max, label)`) into contiguous chunks of `chunk_size_partitions` files:

- Each chunk owns a half-open account range `[lower_incl, upper_excl)`.
- For each assigned sequential partition, `_query_partition_duckdb` reads the required 8 columns once in `ORDER BY account_id, transaction_timestamp, transaction_id` order.
- Left-boundary prefix entries (`seq_pos[e.label] < first_pos` and intersecting `[lower_incl, upper_excl)` with `_entry_intersects_range`) are queried once with predicate pushdown so accounts split across a chunk boundary are complete without re-scanning full partitions.

---

## 5. Dimension 4 — Account-Grouped Processing & Boundary Carryover

Inside `_execute_chunk_worker`:

- **Left-boundary pre-fetch:** Rows from `prefix_entries` within `[lower_incl, upper_excl)` populate `carryover_frames` before streaming `seq_entries`.
- **Intra-chunk carryover:** While streaming each sequential partition, if the trailing account `last_acct` could continue into a later partition in the same chunk (`nxt.account_id_min <= last_acct`), its slice is held in `carryover_frames`; all strictly lower pending accounts (`< s_aid`) are drained and scored immediately in sorted order.
- **Spillover & zero-row completion:** Before scoring any account `aid`, its pre-sharded Stage 1 spillover frame (`spillover_frames.pop(aid, [])`) is concatenated with its sequential slices, duplicate `transaction_id`s and post-cutoff events (`> 2025-06-30T23:59:59Z`) are resolved deterministically by `TemporalMotifDetector.detect_from_dataframe`, and zero-transaction target accounts in `chunk_target_accounts` emit `OK` rows with `m_valid_events=0`.
- **Cutoff parity guard:** `run_batch` validates `BatchConfig.observation_cutoff == detector_meta["observation_cutoff_utc"]` from `configs/motif_rules_v1.yaml` at startup so `OK`, `PARTIAL`, `FAILED`, and `batch_manifest.json` rows never diverge.

---

## 6. Dimension 5 — Bounded Worker Concurrency

`_resolve_execution_mode` supports `sequential`, `thread`, `process`, and `auto`, hard-capping workers to `min(max_workers, min(8, os.cpu_count() or 8))`:

- Parallel process execution uses Windows-safe `multiprocessing.get_context("spawn")` with top-level picklable `_execute_chunk_worker(ChunkTask) -> ChunkResult`.
- Every worker runs its own isolated DuckDB connection (`threads=1`, `duckdb_memory_limit_mb=512`, per-worker `duckdb_tmp/worker_{chunk_id}_{pid}` cleaned in `finally`), eliminating shared mutable state across workers.

---

## 7. Dimension 6 — Deterministic Output Ordering & Schema Contract

- `generated_at_utc` is pinned once in `plan.json` (or passed explicitly via `BatchConfig.generated_at_utc`).
- Workers write per-chunk shards sorted by `account_id`.
- Coordinator merges shards Arrow-natively (`pa.concat_tables(shard_tables).sort_by([("account_id", "ascending")])`), streams `10,000`-row Arrow batches to assert strict uniqueness and ascending `account_id` order, and computes `canonical_rows_sha256` independent of `execution_mode`, `max_workers`, or input row permutation.

---

## 8. Dimension 7 — Checkpoint & Restart Design

- `_compute_config_hash` hashes sorted catalog file tuples `(abs_path, size_bytes, mtime_ns, enrichment_available)`, normalized `additional_dir`, `motif_rules_sha256`, `observation_cutoff`, `target_accounts_sha256`, `opening_dates_sha256`, and `chunk_size_partitions`.
- `plan.json` is written atomically after Stage 1 spillover pre-sharding; `latest_run_id.txt` is written only after `config_hash` validation succeeds (with empty-file guarding).
- After each chunk completes, the coordinator atomically updates `checkpoint.json` with `shard_sha256`, `failures_sha256`, `row_count`, `elapsed_sec`, `peak_python_heap_mb`, and `worker_rss_mb`.
- On `resume=True`, any chunk whose shard or failure log is missing or fails SHA-256 verification is dropped from `completed_chunks` and recomputed; `config_hash` mismatches raise `ValueError` unless `force_restart=True`.

---

## 9. Dimension 8 — Idempotent Output Writing & Protected Path Guardrails

- All JSON, text, and Parquet writes use `_atomic_tmp_path` (`*.tmp.<pid>.<tid>`), `os.fsync` (for text/JSON), and `os.replace` with `finally` cleanup so interrupted writes leave zero `.tmp.*` artifacts.
- `validate_output_dir` and `validate_catalog_path` block writes to `data/`, `data/serving/`, `features/`, `models/`, `configs/`, `output/`, `src/`, and any `settings.*` protected path.
- `scripts/run_motif_batch_dry_run.py` additionally rejects any `--output-dir` inside the repository root and hard-caps dry-run subsets to `[1, 250]` accounts.

---

## 10. Dimension 9 — Failure Isolation

- **Corrupt / unreadable footers:** Classified as `corrupt` during catalog build and logged as `PARTITION_FAILURE` (`chunk_id=-1`) without aborting the batch.
- **Runtime DuckDB read failures:** Caught per partition inside Stage 1 or `_execute_chunk_worker`; logged to `chunk_{cid:04d}_failures.jsonl` and propagated as `PARTIAL` (`coverage_status="PARTIAL"`, `failed_partitions_count >= 1`) on affected accounts while healthy partitions still contribute.
- **Per-account detector exceptions:** Caught in `_score_single_account`; emit an `ACCOUNT_FAILURE` record in `batch_failures.jsonl` and a nullable `FAILED` row (`MOTIF_FEATURES_ARROW_SCHEMA`) without crashing the chunk or neighboring accounts.

---

## 11. Dimension 10 — Memory & Disk Budgeting (`160,153` Accounts / `396` Partitions)

Each DuckDB connection enforces `SET TimeZone = 'UTC'`, `SET threads = 1`, `SET memory_limit = '512MB'`, `SET preserve_insertion_order = false`, and an isolated `temp_directory` removed on completion. Coordinator merge streams Arrow batches without full-corpus `to_pylist()`, and `BatchConfig.enable_tracemalloc` can disable Python allocation tracing overhead at full scale.

### Estimated Full-Corpus Resource Envelope (Engineering Budget — NOT Executed)

| Resource Category | Estimated Budget (`160,153` Accounts / `396` Partitions) | Basis |
|---|---|---|
| Per-worker Python + DuckDB RSS | `~0.8 – 1.0 GB` per worker | `~1.0M` rows/partition (`~20.7 MB` Parquet) -> `~150–300 MB` Pandas frame peak + `~42K`-row `part_0396` chunk slice + `512 MB` DuckDB cap |
| Aggregate worker RSS (`4` workers) | `~3.5 – 4.0 GB` | `4 x (0.8 – 1.0 GB)` bounded `spawn` pool |
| Coordinator memory | `< 150 MB` | `FooterCatalog` (`396` entries `< 1 MB`) + `160,153` opening dates (`~15 MB`) + Arrow-native final merge |
| Persistent disk footprint | `< 50 MB` | `footer_catalog.json` (`< 0.5 MB`) + Stage 1 spillover (`< 20 MB`) + `16` output shards (`~5–10 MB`) + `motif_features.parquet` (`~5–10 MB`) |
| Transient DuckDB spill disk | `0 – 512 MB` per active worker | Cleaned immediately per worker and at coordinator completion |

---

## 12. Controlled Dry-Run Benchmark Results (Measured)

Executed via:
```powershell
C:\Users\DHANUSH A G\AppData\Local\Programs\Python\Python311\python.exe scripts/run_motif_batch_dry_run.py --account-limit 25 --output-dir "C:\Users\DHANUSH A G\.gemini\antigravity\brain\7bfd3bcc-c241-47ab-9993-952068611c44\scratch\phase1c_dry_run"
```
Subset: `25` stratified real accounts across all 8 M1 strata (Phase 1B anchors, sequential boundaries, 2-RG internal splits, multi-partition + `part_0396`, post-cutoff, low-activity `5`-txn accounts, high-activity `>15K`-txn accounts, and `part_0396`-only tail), `chunk_size_partitions = 5` (`5` chunks), `duckdb_memory_limit_mb = 512`, `generated_at_utc = 2026-11-27T00:00:00Z`.

### Catalog Cold vs Warm Scan (`396` Files / `397,875,323` Rows)

| Mode | Wall Time (s) | Cache Hits | Recomputed | Roles |
|---|---:|---:|---:|---|
| Cold footer catalog scan | `0.4434` | `0` | `396` | `395` sequential, `1` overlapping (`batch-4/part_0396.parquet`) |
| Warm footer catalog reload | `0.1565` | `396` | `0` | `395` sequential, `1` overlapping |

### Execution, Determinism & Checkpoint Recovery Runs (`25` Accounts)

| Run Mode | Chunks Skipped / Executed | Wall Time (s) | Throughput (acct/s) | Coord Peak Heap / RSS (MB) | Max Worker Peak Heap / RSS (MB) | Output / Run Disk (bytes) | Status Counts | `canonical_rows_sha256` (prefix) |
|---|---|---:|---:|---|---|---|---|---|
| Sequential (`max_workers=1`) | `[]` / `[0, 1, 2, 3, 4]` | `56.2681` | `0.444` | `23.45` / `189.83` | `23.45` / `192.84` | `10,276` / `163,218` | `OK: 25, PARTIAL: 0, FAILED: 0` | `bb16d7b8d325` |
| Parallel (`process`, `max_workers=2`) | `[]` / `[0, 1, 2, 3, 4]` | `36.9850` | `0.676` | `21.34` / `201.43` | `21.89` / `159.47` | `10,276` / `163,220` | `OK: 25, PARTIAL: 0, FAILED: 0` | `bb16d7b8d325` (`parity=True`) |
| Interrupted + Resumed (`process`, `max_workers=2`) | `[0, 1]` / `[2, 3, 4]` | `19.0492` | `1.312` | `21.34` / `244.71` | `21.78` / `226.36` | `10,276` / `163,315` | `OK: 25, PARTIAL: 0, FAILED: 0` | `bb16d7b8d325` (`parity=True`) |

- **Output Parquet SHA-256:** `aeeadd1dcd7eb980f6c9e611069e2b77f8a452e73fcdae4e8c742e7debbe1dc8` (identical across sequential, parallel, and resumed runs).
- **Canonical Rows SHA-256:** `bb16d7b8d325777e756fe3a4abca6b9cb7423a398e744ae604a1e9610ad93c16` (identical across all 3 runs).
- **PII & Label Audit:** `passed = true` (`0` PII or `is_mule` column/text hits across `motif_features.parquet`, `footer_catalog.json`, `batch_manifest.json`, `plan.json`, `checkpoint.json`, `batch_failures.jsonl`, and `dry_run_benchmark.json`).
