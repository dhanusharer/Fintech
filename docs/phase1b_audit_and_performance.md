# MULE-X — Phase 1B: Partition Completeness Audit & Controlled Performance Validation

**Phase:** 1B (Tasks A & I) | **Catalogue:** `configs/motif_rules_v1.yaml` (`v1.0.0`, `episode_v1.0`) | **Observation Cutoff:** `2025-06-30T23:59:59Z`  
**Scope & Guardrails:** Read-only audit over Parquet footer metadata (`396` primary files, `311` additional files) and a controlled 5-account sample (`ACCT_000002`, `ACCT_000015`, `ACCT_119961`, `ACCT_156301`, `ACCT_097111`). No full 396-partition scan across all `160,153` accounts was executed, no frozen models/features/serving tables were altered, and no customer PII is exposed.

---

## 1. Task A — Account-Level Partition Completeness Audit

### 1.1 Corpus Metadata & Footer Structure (`pyarrow.parquet.read_metadata`)

Inspection of all Parquet file footers (without scanning row data) across `data/transactions/batch-*/*.parquet` (`396` files) and `data/transactions_additional/batch-*/*.parquet` (`311` files) establishes:

| Metric | Observed Value | Verification Basis |
| :--- | :---: | :--- |
| Primary transaction files | `396` (`batch-1`: 100, `batch-2`: 100, `batch-3`: 100, `batch-4`: 96) | `glob` + `pyarrow.parquet.read_metadata` |
| Total rows (footer metadata sum) | `397,875,323` | `pq.read_metadata().num_rows` across `396` files |
| Total row groups | `426` (`366` 1-RG files, `30` 2-RG files) | `pq.read_metadata().num_row_groups` |
| Files with complete `account_id` min/max stats | **`396 / 396` (`100%`)** (`0` missing) | `row_group(i).column(acct_idx).statistics` |
| Cold 396-footer metadata scan time | `0.2117s` (raw script) / `0.5389s` (with first DuckDB query) | Measured on local NVMe/Windows |
| `transactions_additional` files | `311` (`batch-1`: 100, `batch-2`: 100, `batch-3`: 100, `batch-4`: 11) | Paired directory inspection |

### 1.2 Partition Ordering & Non-Adjacent Spillover (`batch-4/part_0396.parquet`)

1. **Sequential Partitioning (`part_0001` .. `part_0395`):**
   - Across the first `395` files (`ACCT_000000` .. `ACCT_200094`), `account_id` row-group bounds are strictly non-decreasing: `0` internal row-group inversions across all `30` 2-row-group files, `0` file-level inversions across `394` adjacent file transitions, `384 / 394` exact boundary overlaps (`next_min == prev_max`, e.g., `ACCT_000494` spanning `part_0001` & `part_0002`), and `10 / 394` strictly disjoint transitions (`next_min > prev_max`).
   - Among `part_0001 .. part_0395`, **`0` non-adjacent file overlaps exist**.

2. **Critical Finding — Non-Adjacent Tail Partition (`batch-4/part_0396.parquet`):**
   - `batch-4/part_0396.parquet` (`670,496` rows, `14,392` distinct accounts, timestamps `2020-07-01 00:34:22` to `2025-07-12T18:00:00`, `356` post-cutoff rows) spans **`ACCT_000008` .. `ACCT_200190`**, creating `394` non-adjacent `account_id` range overlaps against earlier batches.
   - **Impact on Completeness:** Accounts across `batch-1`, `batch-2`, `batch-3`, and `batch-4` can have transactions split across both their primary sequential partition and `batch-4/part_0396.parquet`. For example, Phase 1A (`docs/phase1a_motif_pilot_report.md`) evaluated `ACCT_119961` solely on `batch-4/part_0396.parquet` (`41` raw rows, `18` valid, `13`-day span, `2` motifs), missing **`2,818` rows in `batch-3/part_0236.parquet`**. Full footer-pruned loading across all `396` files recovers all `2,859` raw rows (`2,836` valid pre-cutoff, `269`-day span).

### 1.3 `transactions_additional` 85-Partition Deficit Reconciliation

- Primary (`396`) minus Additional (`311`) yields the **`85`-file net gap** documented in `docs/phase1a_transaction_semantics.md`.
- Exact alignment breakdown:
  - `batch-1` (`100/100`), `batch-2` (`100/100`), and `batch-3` (`100/100`) are 100% 1:1 paired.
  - `batch-4` has `96` primary files (`part_0301` .. `part_0396`) versus `11` additional files (`part_0301` .. `part_0309`, plus split files `part_0310a.parquet` [`875,009` rows] and `part_0310b.parquet` [`875,010` rows] corresponding to `part_0310.parquet` [`1,000,000` rows]).
  - Consequently, **`86` primary partitions (`batch-4/part_0311.parquet` .. `part_0396.parquet`) have zero `transactions_additional` coverage**, `87` primary paths lack an exact 1:1 filename match, and `load_account_transactions_with_coverage` in `src/ml/motifs/transaction_semantics.py` handles split `part_0310*.parquet` via glob while explicitly setting `additional_enrichment_available=False` and populating `additional_enrichment_note` whenever an active partition (such as `part_0396`) lacks enrichment. Motif rules depend solely on the `8` primary schema columns, so primary completeness is unaffected.

### 1.4 Controlled 5-Account Completeness & Pruning Verification

Using `load_account_transactions_with_coverage` (cached Parquet footer min/max pruning via `find_candidate_partitions_by_footer` + DuckDB pushdown) compared against:
1. Unpruned 396-file `load_account_transactions_out_of_core(..., use_footer_pruning=False)` for the same 5 single accounts, and
2. Targeted DuckDB spot checks over `10–13` non-matching adjacent and cross-batch partitions per account:

| Account ID | Opening Date (`left_censored`) | Relevant Partitions (`partitions_with_rows`) | Footer Candidates (`partitions_examined`) | Pruned vs Unpruned 396-File Match | Non-Matching Spot Check | Raw Events | Valid Pre-Cutoff | Post-Cutoff Excluded (`> 2025-06-30`) | Cross-File Duplicate IDs | Negative Postings Isolated | Additional Enrichment |
| :--- | :---: | :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `ACCT_000002` | `2019-08-05` (`true`) | `batch-1/part_0001.parquet` (`4,038`) | `1 / 396` (`part_0001`) | Exact (`4,038 == 4,038`) | `0` rows (`10` files) | `4,038` | `4,038` | `0` | `0` | `22` | `true` |
| `ACCT_000015` | `2022-04-04` (`false`) | `batch-1/part_0001.parquet` (`2,733`) | `2 / 396` (`part_0001`, `part_0396` [`0` rows]) | Exact (`2,733 == 2,733`) | `0` rows (`10` files) | `2,733` | `2,733` | `0` | `0` | `11` | `true` |
| `ACCT_119961` | `2024-10-02` (`false`) | `batch-3/part_0236.parquet` (`2,818`), `batch-4/part_0396.parquet` (`41`) | `2 / 396` (`part_0236`, `part_0396`) | Exact (`2,859 == 2,859`) | `0` rows (`13` files) | `2,859` | `2,836` | **`23`** | `0` | `14` | `false` (`part_0396`) |
| `ACCT_156301` | `2022-10-27` (`false`) | `batch-4/part_0308.parquet` (`519`), `batch-4/part_0396.parquet` (`13`) | `2 / 396` (`part_0308`, `part_0396`) | Exact (`532 == 532`) | `0` rows (`13` files) | `532` | `532` | `0` | `0` | `4` | `false` (`part_0396`) |
| `ACCT_097111` | `2023-03-21` (`false`) | `batch-2/part_0191.parquet` (`48`), `batch-4/part_0396.parquet` (`11`) | `2 / 396` (`part_0191`, `part_0396`) | Exact (`59 == 59`) | `0` rows (`13` files) | `59` | `59` | `0` | `0` | `0` | `false` (`part_0396`) |

**Key Audit Verifications:**
- **Zero Missing Transactions:** Pruning `396 -> 1–2` candidate partitions achieves `99.5%–99.7%` partition elimination with `100%` `transaction_id` multiset equivalence (`eq=True`) and `0` rows found in non-matching spot-checked partitions.
- **Boundary & Conservative Fallback Semantics:** `ACCT_000015` demonstrates why `candidate_partitions_matched` (`2`) can exceed `len(partitions_with_rows)` (`1`): `ACCT_000015` falls inside `part_0396`'s `[ACCT_000008, ACCT_200190]` bounds even though `part_0396` has `0` rows for it. Both `partitions_examined` and `partitions_with_rows` are exposed explicitly in `HistoryCoverageReport`.
- **Legacy Reader Contrast & Truncation Guardrail:** `src/data/transactions.py:TransactionReader.get_account_transactions(limit=1000)` silently truncates accounts exceeding `1,000` events (`3 / 5` accounts here), omits the `2025-06-30T23:59:59Z` cutoff, and uses `.abs()` on negative postings. By contrast, `TemporalMotifDetector.detect_for_account` defaults to `max_events=None` (`CoverageStatus.COMPLETE`) and explicitly sets `CoverageStatus.PARTIAL` + `history_truncated=True` when bounded (verified on `ACCT_000002` with `max_events=100` -> `raw=4,038`, `valid=100`, `coverage_status=PARTIAL`).

---

## 2. Task I — Controlled Performance Validation

### 2.1 Measured Performance on the 5-Account Sample

All timings below are measured directly against `TemporalMotifDetector` (`src/ml/motifs/motif_detector.py`), `load_account_transactions_with_coverage` (`src/ml/motifs/transaction_semantics.py`), and the FastAPI response projections (`src/services/motif_service.py`, `src/schemas/motifs.py`). Wall-clock latencies were measured without `tracemalloc` active; peak Python heap allocations were measured in dedicated `tracemalloc` runs.

- **Cold Cache First Query (`ACCT_000002`, includes 396-footer metadata scan):** `0.5389s` wall-clock, `3.36 MB` peak Python heap (`_FOOTER_STATS_CACHE` populated with `396` entries).
- **Performance Defect Caught & Resolved During Audit:** Initial benchmarking measured `6.0412s` on `ACCT_000002` due to per-row `Path.resolve()` calls inside `_normalize_partition_label` over `df["_source_file"].tolist()` (`4,038` Windows `GetFinalPathNameByHandleW` syscalls = `6.3792s` vs `0.0018s` when deduplicated first). After `@motif-core` deduplicated `_source_file` via `.unique()` and switched `_read_account_id_row_group_bounds` / `_normalize_partition_label` to `os.path.abspath()`, warm query latency dropped by **~46x** (`6.04s -> 0.13s`).

| Account ID | Partitions Examined | Raw Rows Scanned | Warm Query Latency (s) | Detection Latency (s) | End-to-End Latency (s) | Peak Heap Query / Detect / E2E (MB) | Motif Instances (by Type) | Grouped Episodes (`episode_v1.0`) | Engine JSON (`B`) | API `/motifs` JSON (`B`) | API `/motif-summary` JSON (`B`) |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :--- | :--- | ---: | ---: | ---: |
| `ACCT_000002` | `1` | `4,038` | `0.1312` | `0.2397` | `0.2857` | `3.03 / 2.10 / 3.61` | **`134`** (`BURST=63, FAN_OUT=30, RAPID=22, FAN_IN=19`) | **`126`** (`BURST=57, FAN_OUT=29, RAPID=21, FAN_IN=19`) | `443,952` | `239,961` | `4,269` |
| `ACCT_000015` | `2` | `2,733` | `0.1412` | `0.1749` | `0.3883` | `2.08 / 1.45 / 2.47` | **`82`** (`BURST=46, FAN_OUT=16, FAN_IN=11, RAPID=9`) | **`80`** (`BURST=45, FAN_OUT=16, FAN_IN=11, RAPID=8`) | `269,488` | `150,748` | `4,187` |
| `ACCT_119961` | `2` | `2,859` | `0.1949` | `0.3708` | `0.5069` | `2.17 / 2.26 / 3.40` | **`280`** (`FAN_OUT=135, FAN_IN=110, RAPID=30, REPEAT=5`) | **`51`** (`RAPID=24, FAN_IN=17, FAN_OUT=5, REPEAT=5`) | `792,372` | `342,338` | `4,311` |
| `ACCT_156301` | `2` | `532` | `0.1847` | `0.0613` | `0.2380` | `0.66 / 0.31 / 0.66` | **`13`** (`RAPID=10, BURST=2, DORMANT=1`) | **`13`** (`RAPID=10, BURST=2, DORMANT=1`) | `48,641` | `29,294` | `4,176` |
| `ACCT_097111` | `2` | `59` | `0.1753` | `0.0220` | `0.1877` | `0.44 / 0.07 / 0.44` | **`0`** (all `NOT_DETECTED`) | **`0`** | `4,842` | `5,286` | `3,990` |

**Measured Observations:**
- **Episode Compression Without Data Loss:** `episode_v1.0` (`72h` gap for `FAN_IN`, `FAN_OUT`, `RAPID_INFLOW_OUTFLOW`, `BURST_ACTIVITY`; `168h` gap for `DORMANT_TO_ACTIVE`, `REPEATED_AMOUNT_PATTERN`) compresses contiguous high-density activity (`ACCT_119961`: `280` windows -> `51` episodes, `135` `FAN_OUT` -> `5` episodes; `ACCT_000002`: `63` `BURST_ACTIVITY` -> `57` episodes) while preserving every underlying `MotifInstance` record untouched.
- **API Payload Efficiency:** `AccountMotifAnalysisResponse` trims repeated per-instance `history_coverage` sub-objects, reducing JSON payload size by `46%–57%` on multi-motif accounts (`792 KB -> 342 KB` on `ACCT_119961`; `444 KB -> 240 KB` on `ACCT_000002`), while `GET /motif-summary` stays constant at `~4.0–4.3 KB`.
- **Rule Status Truthfulness:** `FAN_IN`, `FAN_OUT`, and `REPEATED_AMOUNT_PATTERN` emit `EXPERIMENTAL`; `RAPID_INFLOW_OUTFLOW`, `BURST_ACTIVITY`, and `DORMANT_TO_ACTIVE` emit `POLICY_ALIGNED` (no `validated` label).

### 2.2 Estimated `160,153`-Account Full-Corpus Scaling Design (ESTIMATED — NOT MEASURED)

> **Important Distinction:** All figures in Section 2.2 are **engineering estimates** derived from the single-account measurements above and the `396`-partition layout; no full `160,153`-account run was executed.

| Execution Strategy | Partition I/O Pattern | Estimated Total Time (`160,153` accounts) | Estimated Peak Memory | Assessment |
| :--- | :--- | :--- | :--- | :--- |
| **Unpruned Per-Account Glob** (Phase 1A baseline: `~0.22–0.32s` query + detect) | `160,153 × 396` file opens (`~63.4M` opens) | *~10–25+ hours* single-threaded | `< 10 MB` / worker | **Unsuitable** for batch scoring due to repeated footer/glob overhead |
| **Warm Footer-Pruned Per-Account API/Service** (`~0.19–0.51s` E2E measured) | `160,153 × (1–2)` file opens (`~300K` opens) | *~8.5–22.5 hours* (1 worker) / *~2–6 hours* (4–8 workers) | `< 15 MB` / worker | **Ideal for on-demand interactive API** (`< 0.51s` per account, LRU cached); slow for full batch |
| **Recommended Batch Design: Sequential Partition-Sweep + Spillover Join** | Reads each of `396` files **exactly once** (`397.88M` rows) | *~15–45 minutes* (4–8 workers, **estimated**) | *~250–500 MB* / worker | **Recommended** for offline feature/motif extraction across all `160,153` accounts |

**Recommended Full-Corpus Batch Architecture (Design Only):**
1. **Stage 1 — Pre-index `batch-4/part_0396.parquet` (`670,496` rows, `14,392` accounts):** Read `part_0396` once and partition/hash its rows by `account_id` into an in-memory or temporary DuckDB lookup map (`< 100 MB` uncompressed).
2. **Stage 2 — Single-Pass Sorted Sweep over `part_0001 .. part_0395`:** Because `part_0001 .. part_0395` are sorted by `account_id` with only `1` possible spillover account at each adjacent boundary (`384` boundaries), stream each file once via DuckDB (`ORDER BY account_id, transaction_timestamp`), buffer only a trailing boundary account until the next partition confirms no continuation, merge any matching `part_0396` spillover slice, and run `TemporalMotifDetector.detect_from_dataframe(...)` + `compute_motif_features(...)` once per account.
3. **Stage 3 — Parallelism:** Partition the `395` sequential files into `K` contiguous chunks (e.g., `K=4` or `8` workers), each holding a read-only slice of `part_0396` for its `account_id` range, reducing total corpus reads from `~300,000+` file opens to **`396` sequential reads**.
