# MULE-X — PHASE 1C FINAL ENGINEERING REPORT
## Temporal Motif Quality Assurance, Scalability & Evaluation Readiness

**Status:** **PHASE 1C COMPLETE**  
**Phase Scope:** Milestones M1–M6 (Requirements R1–R5) + Phase 1C E2E Test Suite (`tests/e2e_phase1c/`)  
**Frozen Catalogue & Grouping:** `configs/motif_rules_v1.yaml` (`version="1.0.0"`, `episode_grouping_rule_version="episode_v1.0"`, `MOTIF_FEATURE_VERSION="motif_v1.0"`)  
**Frozen Serving Model:** `v7_GBDT_Ensemble` (`models/model_registry.json`, `model_registry_v2.2_frozen_claims`, `128` active `v4_128_leakage_free` features)  
**Observation Cutoff:** `2025-06-30T23:59:59Z` (Dataset History Start: `2020-07-01T00:00:00Z`)

> **Executive Summary & Non-Negotiable Claim Boundaries:**  
> Phase 1C hardened the Phase 1A/1B Temporal Motif Intelligence Engine across partition coverage, episode grouping quality, lossless Evidence Ledger traceability, bounded paginated APIs with frontend progressive loading, an out-of-core batch scoring engine verified via a controlled 25-account dry-run, and five-level scientific evaluation readiness.  
> - **Zero model retraining or artifact mutation:** All `11` protected model, feature, registry, and serving artifacts plus `configs/motif_rules_v1.yaml` remain byte-identical (`11/11` SHA-256 verified).  
> - **Zero full-corpus batch scoring executed:** Only the `25`-account stratified dry-run (`scripts/run_motif_batch_dry_run.py`), `33`-account partition equivalence sample, and `50`-account episode audit ran over real Parquet partitions.  
> - **Zero PII or ground-truth label leakage:** No `is_mule` labels or customer PII (`masked_name`, `masked_phone`, `masked_address`, etc.) are exposed in motif, batch, or API outputs.  
> - **No crime-proof claim:** Temporal motifs and episodes are derived behavioural investigation-support indicators only (`CLAIM_BOUNDARY_DISCLAIMER`).

---

## 1. Expanded Partition & Transaction Coverage Results (M1 / R1)

Source: `docs/phase1c_partition_coverage.md`, `scripts/phase1c_partition_validation.py`, `src/ml/motifs/transaction_semantics.py`.

### 1.1 Corpus-Wide Parquet Footer Metadata & Enrichment Audit

Read-only inspection via `pyarrow.parquet.read_metadata` across `data/transactions/batch-*/*.parquet` and `data/transactions_additional/batch-*/*.parquet` completed in **`1.1441s`**:

| Corpus Metadata Metric | Verified Value | Inspection Method |
|---|---:|---|
| Primary Parquet files | **`396`** (`batch-1`: 100, `batch-2`: 100, `batch-3`: 100, `batch-4`: 96) | `glob` + `pq.read_metadata` |
| Total primary rows (footer metadata sum) | **`397,875,323`** | Sum of `md.num_rows` across `396` files |
| Total row groups (RGs) | **`426`** (`366` 1-RG files, `30` 2-RG files, `0` >2-RG files) | `md.num_row_groups` |
| Complete `account_id` min/max statistics | **`396 / 396` (`100%`)** | `rg.column(col_idx).statistics` |
| Sequential ordering (`part_0001..part_0395`) | **`0`** file inversions; **`0`** 2-RG inversions | Footer min/max comparison |
| Adjacent sequential overlaps (`part_0001..part_0395`) | **`384 / 394`** (`next_min == prev_max`); **`10 / 394`** disjoint | Footer min/max comparison |
| Internal 2-RG boundary overlaps | **`30 / 30`** (`rg0.max == rg1.min`) | Per-RG footer min/max |
| Overlapping tail partition (`batch-4/part_0396.parquet`) | **`670,496` rows**, `["ACCT_000008", "ACCT_200190"]`, overlaps **`395 / 395`** sequential files | Footer min/max vs `part_0001..0395` |
| Post-cutoff rows (`> 2025-06-30T23:59:59Z`) | **`0`** in `part_0001..part_0395`; **`356`** across `52` accounts in `part_0396` | Targeted DuckDB aggregate checks |
| `transactions_additional` files | **`311`** (`batch-1..3`: 100 each; `batch-4`: 11 incl. split `part_0310a/b`) | Directory glob + prefix check |
| Primary files missing additional enrichment | **`86`** (`batch-4/part_0311.parquet .. part_0396.parquet`) | `_check_additional_enrichment` |

### 1.2 Stratified 33-Account Coverage Verification & Hardening

`STRATIFIED_MANIFEST` (`scripts/phase1c_partition_validation.py`) spans **8 structural strata** across **33 accounts** without exposing PII:
- **5** Phase 1B baseline anchors (`ACCT_000002`, `ACCT_000015` with false-positive `part_0396` candidate match, `ACCT_119961`, `ACCT_156301`, `ACCT_097111`)
- **5** sequential partition boundary accounts (intra-batch and cross-batch `b1->b2`, `b2->b3`, `b3->b4`, `part_0394/0395`)
- **6** 2-row-group internal boundary accounts (`4` regular 2-RG + `2` 2-RG + `part_0396` spillovers)
- **5** 3-partition multi-sequential + `part_0396` spillover accounts
- **4** post-cutoff accounts (`> 2025-06-30T23:59:59Z`, up to corpus max `2025-07-12T18:00:00`)
- **5** low-activity accounts (`4` real 5-txn minimum accounts across split/regular/`0396`-only + `1` synthetic non-existent `ACCT_999999` returning `0` rows, `CoverageStatus.COMPLETE`)
- **12** high-activity accounts (`> 4,000`–`15,148` rows, incl. `3` dedicated `> 15K` accounts: `ACCT_184488`, `ACCT_131573`, `ACCT_076151`)
- **2** tail-only / sequential-gap accounts (`ACCT_120232` in disjoint gap `part_0236..0237`, `ACCT_200190` above `part_0395` max)

**Stage 2 Totals (`7.8582s` total; `0.6333s` cold first query; `0.0601s–0.3026s` warm):**
- `33` accounts | **`151,093`** raw rows | **`151,017`** valid pre-cutoff rows | **`76`** post-cutoff rows excluded | **`0`** duplicate IDs removed | **`0`** failed partitions | **`0`** unindexed fallbacks | **`33 / 33` `CoverageStatus.COMPLETE`**.

**Hardening Fixes Verified in `src/ml/motifs/transaction_semantics.py`:**
1. Rejected malformed inverted footer statistics (`lo > hi`) by returning `(False, [])` so `find_candidate_partitions_by_footer` conservatively scans the partition.
2. Enforced `con.execute("SET TimeZone = 'UTC'")` immediately on DuckDB session creation for `TIMESTAMPTZ` Parquets.
3. Guarded `normalize_and_classify_transactions` against non-finite amounts (`+inf` / `-inf` -> `ZERO_OR_INVALID`) and uniform `pd.NA` / `pd.NaT` / blank counterparty handling (`None` + `missing_counterparty_count`, never `"<NA>"`).
4. Preserved `RLock`-guarded `_FOOTER_STATS_CACHE`, digit-prefix-safe split enrichment checks, `max_events <= 0` guards, and `CoverageStatus.PARTIAL` fault isolation.

> **Claim Boundary:** Sample-level parity across 33 accounts verifies footer pruning, boundary handling, and fallback behaviour on tested accounts; **it does NOT prove full-corpus row-level transaction coverage across all `160,153` accounts or `397,875,323` rows.**

---

## 2. Full-Scan Equivalence & Fault-Injection Results (M1 / R1)

Source: `docs/phase1c_partition_coverage.md` Sections 3 & 5, `tests/test_phase1c_partition_coverage.py`, `tests/test_temporal_motifs.py`.

- **Independent Full-Partition DuckDB Cross-Check (Stage 3):** Executed batched `read_parquet` across all **`396` primary files** with `SET TimeZone = 'UTC'` (`0.960s` query time; `2.888s` total verification):
  - **`33 / 33` accounts matched (`eq=True`, `mismatches=0`, `unexpected_failures=0`)**.
  - **100% `(transaction_id, ts_utc)` `Counter` multiset equality** across all `151,017` valid pre-cutoff rows, exact `raw_rows` parity (`151,093`), and exact SQL vs. Pandas post-cutoff exclusion parity (`76`).
- **Unpruned Loader Cross-Check (`use_footer_pruning=False`, scanning all `396` files):**
  - `ACCT_000494`: `raw_rows=11,517`, `valid=11,517`, `matches_pruned=True` (`0.394s`).
  - `ACCT_051185`: `raw_rows=1,065`, `valid=1,065`, `matches_pruned=True` (`0.311s`).
- **Automated Fault & Edge-Case Tests (`28 / 28` passed across `test_temporal_motifs.py` [16] + `test_phase1c_partition_coverage.py` [12]):**
  - Verified sequential + 2-RG splits, `part_0396` overlap/false-positive pruning, missing/empty/partial/inverted/integer/struct/dictionary footer fallbacks, 4-thread `_FOOTER_STATS_CACHE` concurrency, apostrophe paths, mixed naive/UTC timestamps, `pd.NA` counterparties, `inf`/`-inf` amounts, fractional ISO cutoffs, corrupt primary row groups with intact footers (`CoverageStatus.PARTIAL` isolation), and corrupt `transactions_additional` files (primary motif detection unaffected).

---

## 3. Episode Grouping Quality Analysis (M2 / R2)

Source: `docs/phase1c_episode_and_traceability.md` Part 1, `src/ml/motifs/motif_detector.py` (`episode_v1.0`), `configs/motif_rules_v1.yaml`.

### 3.1 50-Account 6-Motif Compression Summary

Evaluated read-only across **50 real accounts** (`32` stratified M1 accounts + `18` diverse accounts from `account_dimension.parquet` / `all_features_v4.parquet`; `43` with `>= 1` motif, `7` with `0` motifs; zero PII or `train_labels` access):

| Motif Type | Frozen Max Gap (h) | Motif Count | Episode Count | Singleton Eps (`wc=1`) | Multi-Window Eps (`wc>=2`) | Compression (`M/E`) | Reduction % | Max Windows / Ep | Max Ep Span (h) | Merged (`<=T`) | Split (`>T`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FAN_IN` | 72 | 4,240 | 749 | 356 | 393 | 5.6609x | 82.33% | 256 | 9,746.25 | 3,491 | 719 |
| `FAN_OUT` | 72 | 4,927 | 733 | 392 | 341 | 6.7217x | 85.12% | 384 | 15,262.87 | 4,194 | 703 |
| `RAPID_INFLOW_OUTFLOW` | 72 | 1,860 | 1,161 | 794 | 367 | 1.6021x | 37.58% | 71 | 1,516.04 | 699 | 1,119 |
| `BURST_ACTIVITY` | 72 | 725 | 471 | 392 | 79 | 1.5393x | 35.03% | 48 | 1,660.11 | 254 | 444 |
| `DORMANT_TO_ACTIVE` | 168 | 7 | 7 | 7 | 0 | 1.0000x | 0.00% | 1 | 166.82 | 0 | 1 |
| `REPEATED_AMOUNT_PATTERN` | 168 | 432 | 243 | 169 | 74 | 1.7778x | 43.75% | 21 | 1,628.25 | 189 | 228 |
| **ALL TYPES TOTAL** | — | **12,191** | **3,364** | **2,110** | **1,254** | **3.6240x** | **72.41%** | **384** | **15,262.87** | **8,827** | **3,214** |

- **100% instance preservation:** Every `MotifInstance` is preserved intact (`len(motifs) == sum(ep.window_count for ep in episodes)`, `0` dropped motifs, deterministic `EP-<12-hex>` IDs).

### 3.2 Grouping Phenomena, Representative Examples & Threshold Freeze Rationale

1. **Unbounded Transitive Chaining (`49.20%` of multi-window episodes):** `617 / 1,254` multi-window episodes (`18.34%` of all `3,364` episodes) chain across `>= 3` windows with end-to-start spans exceeding `max_gap_hours`. Extreme example: `ACCT_002609` `FAN_OUT` `EP-DACEB92C2CFE` chains `384` consecutive windows (`4,286` unique txns) across `15,262.87h` (`635.95 days`); `ACCT_000002` `BURST_ACTIVITY` `EP-2F8D7F5145DB` chains `3` bursts (`48.94h` then `23.52h` gaps; first-to-last gap `94.93h > 72h`).
2. **Cross-Amount Merges & Overlap Suppression (`REPEATED_AMOUNT_PATTERN`):** `group_motifs_into_episodes` keys only by `motif_type`, merging distinct INR repeated-amount buckets in **`35 / 74` (`47.30%`)** multi-window episodes (e.g., `ACCT_000494` `EP-E84492B559B4` merges `5,000.0 INR` and `1,000.0 INR` windows across `132.16h`). At detection time, global `_select_non_overlapping` suppressed `408` cross-amount windows out of `1,633` raw candidates.
3. **`DORMANT_TO_ACTIVE` Non-Merge Invariant (`1.0000x`):** The mandatory `>= 90-day` (`2,160h`) inactivity gap structurally prevents any consecutive pair from merging under `168h` (e.g., `ACCT_051185` pair separated by `2,233.93h`).
4. **Threshold Boundary Sensitivity:** Near-boundary pairs include `ACCT_076151` `RAPID_INFLOW_OUTFLOW` merging at `71.8878h`, `ACCT_000494` `FAN_OUT` merging at `71.9797h`, `ACCT_131573` `FAN_OUT` splitting by **5 seconds** at `72.0014h`, and `ACCT_076151` `REPEATED_AMOUNT_PATTERN` splitting by **62 seconds** at `168.0172h` (same `1,000.0 INR` bucket). Across `11,623` `72h` pairs, `1,025` merged in `(48h..72h]` and `578` split in `(72h..96h]` (`19.36%` of `72h` splits).
5. **Why `72h` and `168h` Remain Strictly FROZEN:** Neither threshold lies at a bimodal gap trough (widening `72h -> 96h` immediately worsens chaining on `578` pairs; narrowing `72h -> 48h` fragments `1,025` multi-day bursts), and no untouched labelled holdout exists (`R5`), so retuning heuristics on the exposed `96,091` accounts would cause data leakage.

---

## 4. Evidence Traceability Audit & Lossless Upgrade (M2 / R2)

Source: `docs/phase1c_episode_and_traceability.md` Part 2, `src/services/evidence_ledger.py` (Section `2b`), `frontend/src/components/dossier/EvidenceLedgerView.tsx`.

- **Pre-M2 Truncation & Loss Root Cause:**
  1. `evidence_ledger.py` previously collapsed assertions to **1 assertion per `motif_type`**, dropping multi-episode and multi-instance lineage (`ep_motifs[0]` only), and sliced transaction IDs via `_MAX_TXIDS_PER_ASSERTION = 25` over `ep.supporting_transaction_ids` (which itself is capped upstream at `50` in `configs/motif_rules_v1.yaml`).
  2. That silently dropped **`192 / 280` (`68.6%`)** motif trails on `ACCT_119961` (`370` lost episode txns) and **`901 / 1,119` (`80.5%`)** on `ACCT_000494` (`613` lost episode txns), while under-reporting `total_supporting_transaction_count` as `50` instead of `364` / `943`.
- **M2 Lossless Traceability Graph Upgrade (`src/services/evidence_ledger.py:208-425`):**
  ```text
  MotifInstance (MOTIF-*, window_start..window_end, supporting_transaction_ids)
     └─▶ MotifEpisode (EP-*, supporting_motif_ids, unique_transaction_count)
            └─▶ EvidenceAssertion (MOTIF_INDICATOR_<TYPE>_EP_<EP_ID>, DERIVED_INDICATOR)
                   ├─ value["supporting_motif_ids"]       == ep.supporting_motif_ids
                   ├─ value["motif_instances"]            == [per-instance windows & txns]
                   ├─ value["supporting_transaction_ids"] == uncapped sorted union
                   ├─ value["claim_boundary_disclaimer"]  == CLAIM_BOUNDARY_DISCLAIMER
                   └─ source_refs                         == ["transactions:transaction_id=<tid>", ...]
  ```
  - Calls `motif_service.get_full_account_motifs(account_id)` so paginated API calls (`?motifs_limit=2&episodes_limit=2`) never mutate or truncate Evidence Ledger manifests.
  - Emits one assertion per `MotifEpisode` plus one assertion per orphan `MotifInstance` (`MOTIF_INDICATOR_<TYPE>_MOTIF_<ID>`), with **zero duplicate detection logic**.
  - **10-Account Verification:** **`0` lost transactions** across all `10` audited accounts (`ACCT_156301`: `13/13`, `ACCT_000002`: `126/126`, `ACCT_000015`: `80/80`, `ACCT_119961`: `51/51` recovering all `364` unique txns, `ACCT_045849`: `87/87`, `ACCT_200079`: `1/1`, `ACCT_000494`: `137/137` recovering all `943` unique txns, `ACCT_200190`: `2/2`; `0`-motif accounts `ACCT_097111` and `ACCT_000008`: `0`). Where a single motif window exceeds the frozen `25`-ID instance cap, `supporting_transaction_ids_truncated` is faithfully flagged `True`.
- **Frontend DOM Safeguard (`EvidenceLedgerView.tsx`):** Cards with `> 12` `source_refs` render the first `12` (`DEFAULT_VISIBLE_SOURCE_REFS = 12`) with an expandable `"Show all {totalRefs} source references"` / `"Show fewer"` toggle, keeping manifests and CSV exports 100% lossless without DOM bloat.

---

## 5. API Pagination, Caching, Payload & Latency Results (M3 / R3)

Source: `docs/phase1c_api_pagination_and_latency.md`, `src/api/v1/accounts.py`, `src/services/motif_service.py`, `src/schemas/motifs.py`, `src/schemas/common.py`, `frontend/src/pages/AccountDossierPage.tsx`.

### 5.1 Payload & Latency Benchmark (In-Process FastAPI `TestClient`, 5 Sample Accounts)

| Account ID | Motifs / Eps | Full `/motifs` (`B`) | `/motif-summary` (`B`, vs Full) | `/motifs` `limit=25` (`B`, vs Full) | `/motifs` `limit=25, dedup=true` (`B`) | `/motifs` `limit=10` (`B`) | Cold Motif Cache (`ms`) | Warm `/motif-summary` Median (`ms`) | Warm `/motifs` `limit=25` Median (`ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ACCT_000002` | `134 / 126` | `240,324` | `4,269` (`-98.2%`) | `50,961` (`-78.8%`) | `48,282` (`-79.9%`) | `24,156` (`-89.9%`) | `356.29` *(1st w/ footer: `575.11`)* | `6.97` | `9.26` |
| `ACCT_000015` | `82 / 80` | `151,103` | `4,187` (`-97.2%`) | `50,407` (`-66.6%`) | `47,728` (`-68.4%`) | `23,676` (`-84.3%`) | `299.91` | `5.91` | `7.84` |
| `ACCT_119961` | `280 / 51` | `342,697` | `4,311` (`-98.7%`) | `59,542` (`-82.6%`) | `57,437` (`-83.2%`) | `27,912` (`-91.9%`) | `481.51` | `6.24` | `9.66` |
| `ACCT_156301` | `13 / 13` | `29,649` | `4,176` (`-85.9%`) | `29,649` (`+0.0%`) | `29,049` (`-2.0%`) | `24,298` (`-18.0%`) | `207.83` | `5.86` | `7.24` |
| `ACCT_097111` | `0 / 0` | `5,633` | `3,990` (`-29.2%`) | `5,635` (`+0.0%`) | `5,634` (`+0.0%`) | `5,635` (`+0.0%`) | `178.69` | `5.85` | `9.59` |

- **Bounded Pagination & Lossless Deduplication Contract:**
  - `GET /api/v1/accounts/{account_id}/motifs` enforces `motifs_offset >= 0`, `motifs_limit` in `1..100` (default `25`), `episodes_offset >= 0`, `episodes_limit` in `1..100` (default `25`), optional `motif_type`, and `deduplicate_transaction_refs` (default `false`); invalid parameters return **HTTP `422`**.
  - Reports full totals (`total_motifs`, `total_episodes`, `motifs_by_type`, `episodes_by_type`), filtered totals, and explicit `OffsetPaginationMeta` (`offset`, `limit`, `total`, `returned`, `has_more`, `next_offset`).
  - `deduplicate_transaction_refs=true` omits transaction IDs from `ep.supporting_transaction_ids` **only** when already present on a `paged_motifs` item referenced in `ep.supporting_motif_ids`, yielding `-994 B` to `-9,969 B` additional savings without lookup-array inflation.
- **Thread-Safe Caching & Frontend Progressive Loading:**
  - `MotifService` guards an `OrderedDict` LRU (`max_cache_size=256`) with `threading.RLock()`, executes DuckDB detection outside the lock, and returns deep copies (`model_copy(deep=True)`).
  - `AccountDossierPage.tsx` fetches only `GET /motif-summary` (`~4.2 KB`) on mount for the tab badge, defers `GET /motifs` (`limit=25, deduplicate_transaction_refs=true`) until `activeTab === 'motifs'`, and supports independent `"Load More Motifs"` / `"Load More Episodes"` pagination plus server-side `motif_type` filtering. OpenAPI spec parity (`app.openapi() == openapi.json == frontend/openapi.json`, `18` paths) is verified.

---

## 6. Out-of-Core Batch Scoring Architecture (M4 / R4)

Source: `docs/phase1c_batch_architecture.md`, `src/ml/motifs/batch_runner.py`, `scripts/run_motif_batch_dry_run.py`.

The out-of-core batch runner computes `MOTIF_FEATURE_VERSION = "motif_v1.0"` (`21`-column `MOTIF_FEATURES_ARROW_SCHEMA`) with exact parity to `TemporalMotifDetector.detect_from_dataframe` + `extract_motif_summary_features` across **10 architectural dimensions**:

1. **Reusable Footer Catalog (`footer_catalog.json`):** Keyed by `(abs_path, size_bytes, mtime_ns)` with conservative unindexed fallback on missing/malformed/inverted `account_id` statistics and digit-prefix-safe enrichment lookup.
2. **Overlapping-Tail Pre-Sharding (`part_0396`):** Greedy activity-selection isolates the `395`-file monotonic sequential backbone from `batch-4/part_0396.parquet` (and any unindexed files); Stage 1 streams spillover rows into chunked `spillover/chunk_{cid:04d}.parquet` shards with SHA-256 checksums in `plan.json`.
3. **Partition-Oriented Single-Pass Streaming:** Contiguous chunks of `chunk_size_partitions` own half-open `[lower_incl, upper_excl)` key ranges, querying each assigned partition once (`ORDER BY account_id, transaction_timestamp, transaction_id`) plus left-boundary prefix predicate pushdown.
4. **Account-Grouped Carryover & Cutoff Parity:** Holds trailing boundary accounts in `carryover_frames`, merges Stage 1 spillover frames before scoring, emits `OK` (`m_valid_events=0`) rows for zero-transaction targets, and asserts `BatchConfig.observation_cutoff == detector_meta["observation_cutoff_utc"]`.
5. **Bounded Worker Concurrency:** Supports `sequential`, `thread`, `process` (Windows-safe `spawn`), and `auto`, hard-capped at `min(max_workers, min(8, os.cpu_count() or 8))` with isolated per-worker DuckDB limits (`threads=1`, `memory_limit='512MB'`, per-worker `temp_directory` cleaned in `finally`).
6. **Deterministic Output Ordering & Canonical Hash:** Pinned `generated_at_utc`, Arrow-native `account_id` ascending merge streaming `10,000`-row batches, uniqueness assertion, and mode-independent `canonical_rows_sha256`.
7. **Checkpoint & SHA-256 Restart:** `_compute_config_hash` pins inputs, rules, cutoff, and chunking; `checkpoint.json` validates `shard_sha256` and `failures_sha256` on `resume=True` and recomputes tampered/missing chunks.
8. **Idempotent Atomic Writes & Protected-Path Guardrails:** `*.tmp.<pid>.<tid>` + `os.fsync` + `os.replace`; `validate_output_dir` / `validate_catalog_path` block writes to `data/`, `data/serving/`, `features/`, `models/`, `configs/`, `output/`, `src/`. `scripts/run_motif_batch_dry_run.py` blocks all repo-internal `--output-dir` targets and caps subsets at `[1, 250]`.
9. **Failure Isolation:** Catalog corrupt files emit `PARTITION_FAILURE`; runtime partition errors isolate into `PARTIAL` rows (`coverage_status="PARTIAL"`); per-account exceptions emit `ACCOUNT_FAILURE` + nullable `FAILED` rows without aborting neighboring accounts.
10. **Memory & Disk Capacity Budget (Engineering Estimate — Full Corpus NOT Executed):** For `160,153` accounts / `396` partitions: `~0.8–1.0 GB` RSS per worker (`~3.5–4.0 GB` across `4` `spawn` workers), `< 150 MB` coordinator memory, `< 50 MB` persistent disk, and `0–512 MB` transient DuckDB spill per worker.

---

## 7. Controlled Dry-Run Benchmark Results (M4 / R4)

Source: `docs/phase1c_batch_architecture.md` Section 12.

Executed via `scripts/run_motif_batch_dry_run.py --account-limit 25` to an external scratch directory (`chunk_size_partitions=5`, `5` chunks, `duckdb_memory_limit_mb=512`, `generated_at_utc=2026-11-27T00:00:00Z`) over **25 stratified real accounts** spanning all 8 M1 strata. **Full-corpus `160,153`-account batch scoring was intentionally NOT executed.**

- **Footer Catalog Scan (`396` files / `397,875,323` rows):**
  - Cold scan: **`0.4434s`** (`0` cache hits, `396` recomputed; `395` sequential, `1` overlapping).
  - Warm reload: **`0.1565s`** (`396` cache hits, `0` recomputed).

| Dry-Run Execution Mode (25 Accounts) | Chunks Skipped / Run | Wall Time (s) | Throughput (acct/s) | Coord Peak Heap / RSS (MB) | Max Worker Peak Heap / RSS (MB) | Output / Run Disk (B) | Status Counts | `canonical_rows_sha256` Prefix |
|---|---|---:|---:|---|---|---|---|---|
| Sequential (`max_workers=1`) | `[]` / `[0..4]` | `56.2681` | `0.444` | `23.45` / `189.83` | `23.45` / `192.84` | `10,276` / `163,218` | `OK: 25, PARTIAL: 0, FAILED: 0` | `bb16d7b8d325` |
| Parallel (`process`, `max_workers=2`) | `[]` / `[0..4]` | `36.9850` | `0.676` | `21.34` / `201.43` | `21.89` / `159.47` | `10,276` / `163,220` | `OK: 25, PARTIAL: 0, FAILED: 0` | `bb16d7b8d325` (`parity=True`) |
| Interrupted + Resumed (`max_workers=2`) | `[0, 1]` / `[2..4]` | `19.0492` | `1.312` | `21.34` / `244.71` | `21.78` / `226.36` | `10,276` / `163,315` | `OK: 25, PARTIAL: 0, FAILED: 0` | `bb16d7b8d325` (`parity=True`) |

- **Bitwise Parity:** Output Parquet SHA-256 (`aeeadd1dcd7eb980f6c9e611069e2b77f8a452e73fcdae4e8c742e7debbe1dc8`) and `canonical_rows_sha256` (`bb16d7b8d325777e756fe3a4abca6b9cb7423a398e744ae604a1e9610ad93c16`) matched identically across sequential, parallel, and resumed runs.
- **Zero PII & Label Audit:** `passed = true` (`0` PII or `is_mule` hits across all output Parquet, JSON, manifest, checkpoint, and benchmark artifacts).

---

## 8. Scientific Evaluation Methodology & Governance Boundaries (M5 / R5)

Source: `docs/phase1c_scientific_evaluation.md`, `scripts/phase1c_eval_diagnostics.py`, `models/model_registry.json`.

### 8.1 Strict Separation of Five Evaluation Levels

| Level | Question | Phase 1C Status | Allowed / Prohibited Boundary |
|---|---|---|---|
| **Level 1: Rule Execution Correctness** | Deterministic cutoff, negative isolation, partition fallback, traceability | **VERIFIED** | Proves rule determinism on unit tests + 33/50-account samples; does **NOT** prove predictive power or full-corpus coverage. |
| **Level 2: AML Policy Consistency** | Alignment of `motif_rules_v1.yaml` with `risk_policy.yaml` & typologies | **PARTIAL** | `RAPID_INFLOW_OUTFLOW`, `BURST_ACTIVITY`, `DORMANT_TO_ACTIVE` are `POLICY_ALIGNED`; `FAN_IN`, `FAN_OUT`, `REPEATED_AMOUNT_PATTERN` are `EXPERIMENTAL`; double-blind compliance officer study **PENDING**. |
| **Level 3: Retrospective Association** | Historical association with `train_labels.parquet` (`96,091`) | **NOT EXECUTED** | If executed later, exploratory/descriptive only with zero-holdout disclosure; **NEVER** tune thresholds on `96,091` accounts. |
| **Level 4: Predictive Usefulness (Nested CV)** | Incremental OOF lift over `v4_128_leakage_free` (`AP=0.74630`, `AUC=0.95078`) | **DEFERRED** | Prohibited in Phase 1C; requires nested `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` by `customer_id`, `average_precision_score` vs `0.02792` prevalence baseline, and within-fold calibration/thresholding. |
| **Level 5: Independent External Validation** | Post-`2025-06-30`, Phase 3 `test_accounts`, or external ledger | **UNVERIFIED / PENDING** | Cannot be claimed from internal CV or synthetic graph masking. |

### 8.2 Leakage Controls, Zero-Holdout Disclosure & Structural-vs-ML Boundary

- **Mandatory Zero-Untouched-Holdout Disclosure:** All `96,091` labelled accounts (`2,683` positives, `2.792145%` prevalence; `train_labels.parquet == evaluation/train_labels.parquet`) were exposed during v1–v7 feature/model iteration, while `data/test_accounts.parquet` (`64,062` accounts) is unlabelled. `StratifiedGroupKFold` on `customer_id` is strictly an **internal** validation scheme.
- **Cross-Split & Label-Leakage Accounting:** `data/customer_account_linkage.parquet` spans `160,153` accounts (`159,416` unique customers; `343` `customer_id`s bridge `train_labels` and `test_accounts`, incl. `13` train positives; `17` multi-account train customers carry mixed `{0, 1}` labels). `754` of `2,683` (`28.10%`) `mule_flag_date` entries occur strictly after `2025-06-30`. `19` leaky columns (`4` freeze, `3` branch hotspot, `12` `f_cp2_*`) are verified excluded from `models/feature_cols.pkl` (`128` active). Legacy `output/metrics.json` reconciles with `models/model_registry.json` (`AUC=0.95078`, `best_f1=0.79628` at `0.46`, `n_train=96,091`, `n_features=128`), with `model_registry.json` authoritative for `AP=0.74630`, `ECE=0.00531`, `Brier=0.01002`, and all `19` exclusions.
- **Structural Network Stability vs. ML Model Robustness:** `SensitivityService` (`src/services/sensitivity.py`) sets `ml_model_rescored=False` and `evaluation_scope="STRUCTURAL_NETWORK_ONLY"`, leaving `model_score_invariant=True` (`risk_score_delta=0.0`). The `20%` masking stability cliff (`92.0% -> 0.5%` multi-account; `93.3% -> 0.0%` on `ACCT_156301`) is a deterministic step-function threshold artifact (`abs(degree_delta_pct) <= 15.0` at `sensitivity.py:207`), **not** ML model failure.

---

## 9. Backend, Frontend & Diagnostic Test Results

All suites below were executed and verified in the Phase 1C close-out environment (Python `3.11.9`, Node/Vite/Vitest):

| Verification Suite | Command / Scope | Verified Result | Notes |
|---|---|---:|---|
| **Full Backend + Phase 1C E2E `pytest` Suite** | `python -m pytest` (all `18` test modules) | **`304 / 304` passed** | `93` baseline (Phase 0.5–1B) + `75` Phase 1C unit/integration (`test_phase1c_partition_coverage.py` [12], `test_phase1c_episode_and_traceability.py` [16], `test_phase1c_api_pagination.py` [24], `test_phase1c_batch_runner.py` [9], `test_phase1c_eval_readiness.py` [14]) + `136` Phase 1C E2E (`tests/e2e_phase1c/` Tiers 1–4: `60 + 60 + 10 + 6`) |
| **Scientific Eval & Leakage Diagnostics CLI** | `python scripts/phase1c_eval_diagnostics.py --skip-data` | **`PASS` (`exit 0`)** | `verified_count: 11/11`, zero PII, frozen motif catalog & sensitivity boundary contracts pass |
| **Frontend Unit & UI Tests (`vitest`)** | `npx vitest run` (`frontend/`) | **`61 / 61` passed (`7` files)** | Includes Phase 1C progressive loading, pagination, deduplicated refs (`motifs.test.ts` [29]), and lossless Evidence Ledger toggle (`evidence_ledger_ui.test.ts` [1]) |
| **Frontend TypeScript + Vite Production Build** | `npm run build` (`tsc -b && vite build`) | **`0` errors (`1.91s`)** | `2,873` modules transformed cleanly |

---

## 10. Protected Artifact SHA-256 Comparison (`11 / 11` + Frozen Catalogue)

Verified independently via `certutil -hashfile`, Python `hashlib.sha256`, PowerShell `Get-FileHash`, `scripts/phase1c_eval_diagnostics.py`, and `tests/e2e_phase1c/conftest.py`:

| Artifact Path | Expected Authoritative SHA-256 (`models/model_registry.json` & Baseline) | Verified Disk SHA-256 (Post-Phase-1C) | Match |
|---|---|---|---:|
| `models/lgb_models.pkl` | `429b1435096d13c26290887e5e0dd85cdddd18f3d7ceb1fe3b183e199853d9d7` | `429b1435096d13c26290887e5e0dd85cdddd18f3d7ceb1fe3b183e199853d9d7` | **PASS** |
| `models/xgb_models.pkl` | `fd8b94e7863047b3d178655e4a97cd08fb6d3de45413774378f5f806efbabfdf` | `fd8b94e7863047b3d178655e4a97cd08fb6d3de45413774378f5f806efbabfdf` | **PASS** |
| `models/cb_models.pkl` | `46f00241ac150ce241f765f5525e432c2bba8e48bce2b256c73be793146f2c0a` | `46f00241ac150ce241f765f5525e432c2bba8e48bce2b256c73be793146f2c0a` | **PASS** |
| `models/feature_cols.pkl` | `27df7fea6a683207ab1761dc8f5cdcc6ddfe8bbfc92f902088828dd37eb7a7ad` | `27df7fea6a683207ab1761dc8f5cdcc6ddfe8bbfc92f902088828dd37eb7a7ad` | **PASS** |
| `models/ensemble_weights.pkl` | `95d9696228e73fa627800356e402c4ca55dbf1a94cbccf6b6ebf32ebfa2e6eb0` | `95d9696228e73fa627800356e402c4ca55dbf1a94cbccf6b6ebf32ebfa2e6eb0` | **PASS** |
| `models/best_threshold.pkl` | `eb8a9aef66bf386390319a2e158516fb14cfc0a32192a0cdc96a452e0b27d756` | `eb8a9aef66bf386390319a2e158516fb14cfc0a32192a0cdc96a452e0b27d756` | **PASS** |
| `models/score_transform.pkl` | `9441f2a419b3167e0d940bf01befb1238fbed6df086902c505a29a307e13c74b` | `9441f2a419b3167e0d940bf01befb1238fbed6df086902c505a29a307e13c74b` | **PASS** |
| `models/model_registry.json` | `27d48fcccb5ce49f9b64f1474605fae3d8092a3605b7fa88a0240346163972c0` | `27d48fcccb5ce49f9b64f1474605fae3d8092a3605b7fa88a0240346163972c0` | **PASS** |
| `data/serving/account_dimension.parquet` | `3600027400b2791a84041ecf681d3b5a5fb8327e65d8be43d5e25bd2f751a419` | `3600027400b2791a84041ecf681d3b5a5fb8327e65d8be43d5e25bd2f751a419` | **PASS** |
| `data/serving/account_predictions.parquet` | `fbc279167ebd32251e54272e57e0af543357a4a9f1d1244294bd92e6e4d7b61b` | `fbc279167ebd32251e54272e57e0af543357a4a9f1d1244294bd92e6e4d7b61b` | **PASS** |
| `features/all_features_v4.parquet` | `4a4e9c9239cb64cd2c4505c6db375928a60c4b716b181a2762e91fe7734a0149` | `4a4e9c9239cb64cd2c4505c6db375928a60c4b716b181a2762e91fe7734a0149` | **PASS** |
| `configs/motif_rules_v1.yaml` *(Frozen Catalogue)* | `2ee565a20638b52d8d66188eef6d94d901ac4c3bcd1479aea8f0093250ab2f17` | `2ee565a20638b52d8d66188eef6d94d901ac4c3bcd1479aea8f0093250ab2f17` | **PASS** |

*Close-Out Audit Note:* Three 1–2 hex-character prompt transcription discrepancies relative to true disk digests (`xgb_models.pkl` `d718` vs `d178`; `cb_models.pkl` `e402c` vs `e432c`; `ensemble_weights.pkl` `400c4` vs `402c4`) are explicitly reconciled in `docs/phase1c_scientific_evaluation.md` and `scripts/phase1c_eval_diagnostics.py`. An intermediate close-out edit that had temporarily propagated the `e402c` / `d718` prompt strings into the table and diagnostics dictionary was identified and corrected during final verification so all 11 protected artifacts verify against exact on-disk and `model_registry.json` digests.

---

## 11. Remaining Limitations & Open Risks

1. **Unbounded Transitive Episode Chaining:** `49.20%` (`617 / 1,254`) of multi-window episodes chain across `>= 3` windows (`up to 384 windows / 15,262.87h`) under frozen `episode_v1.0`.
2. **Cross-Amount Episode Merging & Overlap Suppression:** `47.30%` (`35 / 74`) of multi-window `REPEATED_AMOUNT_PATTERN` episodes merge differing INR amount buckets, and global `_select_non_overlapping` suppressed `408` cross-amount candidate windows across the `50`-account cohort.
3. **Near-Boundary Split Sensitivity:** Threshold-adjacent splits (`72.0014h`, `168.0172h`) vs merges (`71.8878h`, `71.9797h`) occur across a smooth gap continuum; thresholds remain frozen pending governance approval and proper nested evaluation.
4. **Upstream Supporting-ID Caps for Single Large Motifs:** Frozen `configs/motif_rules_v1.yaml` caps `MotifInstance.supporting_transaction_ids` at `25` and `MotifEpisode.supporting_transaction_ids` at `50`. When every constituent motif instance has `<= 25` txns, `evidence_ledger.py` recovers 100% of transaction IDs losslessly; any single motif window with `> 25` txns sets `supporting_transaction_ids_truncated = True`.
5. **Sample-Only Execution Scope:** Full-corpus (`160,153` accounts / `397.88M` rows) motif scoring and row-by-row parity checks were not executed; full-corpus resource budgets remain engineering estimates pending an explicit production batch run.
6. **Incomplete Secondary Enrichment Coverage:** `86` primary partitions (`batch-4/part_0311.parquet .. part_0396.parquet`) lack `transactions_additional` enrichment files (flagged safely via `additional_enrichment_available=False`).
7. **Zero Untouched Labelled Holdout & Bridged Customers:** All `96,091` labelled accounts were exposed to v1–v7 engineering, `64,062` `test_accounts` are unlabelled, `343` `customer_id`s bridge train/test (`13` train positives), and `17` multi-account train customers have mixed `{0, 1}` labels.
8. **Legacy Feature Provenance Gaps:** Of the `128` active `v4` features, `21` remain `ARTIFACT_ONLY` and `4` remain `UNKNOWN_PROVENANCE` (`f_bal_near_zero_v2` has `159,415` nulls; `f_dormant_months` has `3,350` nulls zero-filled at inference).
9. **Structural-Only Sensitivity Boundaries & Legacy Script Bugs:** `SensitivityService` does not rescore the GBDT ensemble (`ml_model_rescored=False`), relies on deterministic heuristic buckets (`abs(degree_delta_pct) <= 15.0` driving the 20% cliff), and legacy `scripts/run_multi_account_sensitivity.py` contains the `Reco Stability %` `"ROBUST"` enum mismatch and naive i.i.d. SE underestimation (`5.0x–5.8x`).
10. **Pending External & Future-Phase Validations:** Double-blind AML compliance officer study (`Level 2`), prospective post-`2025-06-30` / cross-institution evaluation (`Level 5`), and future sequence/graph architectures (Temporal Transformer, HeteroGraphSAGE) remain out of scope for Phase 1C.

---

**PHASE 1C COMPLETE**
