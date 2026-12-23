# MULE-X — Phase 1C (R1): Partition & Transaction Coverage Verification

**Milestone:** M1 (`R1`) | **Status:** Verified (`mismatches=0`, `28/28` pytest passed) | **Observation Cutoff:** `2025-06-30T23:59:59Z`  
**Validation Script:** `scripts/phase1c_partition_validation.py` | **Tests:** `tests/test_phase1c_partition_coverage.py`, `tests/test_temporal_motifs.py`  
**Core Loader:** `src/ml/motifs/transaction_semantics.py`

> **CRITICAL SCOPE & CLAIM BOUNDARY:**  
> Sample-level equivalence across the **33 stratified accounts** (`151,093` raw rows; `151,017` valid pre-cutoff rows; `76` post-cutoff rows) verifies Parquet footer pruning, partition boundary handling, `part_0396.parquet` tail overlap, cutoff filtering, and conservative fallback behavior on those tested accounts. **It does NOT establish full-corpus row-level transaction coverage across all `160,153` accounts or all `397,875,323` rows.** Corpus-wide structural counts (`396` primary files, `426` row groups, `384/394` adjacent overlaps, `30` 2-RG splits, `311` additional files) are derived from Parquet footer metadata (`pyarrow.parquet.read_metadata`) and targeted aggregate queries rather than a full 396-file row-by-row scan across every account.

---

## 1. Stage 1 — Corpus-Wide Footer Metadata & Enrichment Audit

Read-only inspection of `pyarrow.parquet.read_metadata` across all primary transaction files (`data/transactions/batch-*/*.parquet`) and paired enrichment directories (`data/transactions_additional/batch-*/*.parquet`) completed in **`1.144s`** (`1.1441s`):

| Metric | Verified Value | Basis |
| :--- | :---: | :--- |
| Primary Parquet files | **`396`** (`batch-1`: 100, `batch-2`: 100, `batch-3`: 100, `batch-4`: 96) | `glob` + `pq.read_metadata` |
| Total rows (footer metadata sum) | **`397,875,323`** | `md.num_rows` across `396` files |
| Total row groups (RGs) | **`426`** (`366` 1-RG files, `30` 2-RG files, `0` >2-RG files) | `md.num_row_groups` |
| Files with complete `account_id` min/max stats | **`396 / 396` (`100%`)** | `rg.column(col_idx).statistics` |
| Sequential ordering (`part_0001..part_0395`) | `0` file-level inversions; `0` internal 2-RG inversions | Footer min/max comparison |
| Sequential adjacent overlaps (`part_0001..part_0395`) | **`384 / 394`** (`next_min == prev_max`), **`10 / 394`** strictly disjoint (`next_min > prev_max`) | Footer min/max comparison |
| Internal 2-RG boundary overlaps | **`30 / 30`** (`rg0.max == rg1.min`) | Per-RG footer min/max |
| Overlapping tail partition (`batch-4/part_0396.parquet`) | **`670,496` rows**, bounds `["ACCT_000008", "ACCT_200190"]`, overlaps **`395 / 395`** sequential partitions (`394` prior to `part_0395` + `part_0395` itself) | Footer min/max vs `part_0001..part_0395` |
| Post-cutoff rows (`> 2025-06-30T23:59:59Z`) | **`0`** in `part_0001..part_0395`; **`356`** across `52` accounts in `part_0396.parquet` | Targeted DuckDB aggregate checks |
| `transactions_additional` files | **`311`** (`batch-1`: 100, `batch-2`: 100, `batch-3`: 100, `batch-4`: 11 incl. split `part_0310a/b`) | Directory glob + prefix check |
| Primary partitions missing enrichment | **`86`** (`batch-4/part_0311.parquet` .. `part_0396.parquet`) | `_check_additional_enrichment` parity |

---

## 2. Stage 2 — 33-Account Stratified Sample & Footer-Pruned Retrieval

`STRATIFIED_MANIFEST` in `scripts/phase1c_partition_validation.py` exercises every structural stratum without exposing customer PII (`account_id`, partition labels, and aggregate counts only):

1. **Phase 1B Baseline Anchors (5):** `ACCT_000002`, `ACCT_000015` (false-positive `part_0396` candidate with `0` rows there), `ACCT_119961`, `ACCT_156301`, `ACCT_097111`.
2. **Sequential Partition Boundaries (5):** `ACCT_000494` (`batch-1` `part_0001`/`part_0002`), `ACCT_051185` (`b1->b2` + `part_0396`), `ACCT_102006` (`b2->b3`), `ACCT_152354` (`b3->b4`), `ACCT_199536` (`batch-4` `part_0394`/`part_0395`).
3. **2-Row-Group Internal Boundaries (6):** `ACCT_002609` (`batch-1/part_0005`), `ACCT_085489` (`batch-2/part_0168`), `ACCT_113043` (`batch-3/part_0222`), `ACCT_200079` (`batch-4/part_0395`), plus 2-RG + `part_0396` spillovers `ACCT_027732` (`part_0054` + `part_0396`) and `ACCT_125281` (`part_0246` + `part_0396`).
4. **3-Partition Multi-Sequential + `part_0396` Spillovers (5):** `ACCT_051185`, `ACCT_050683` (`batch-1`), `ACCT_085987` (`batch-2`), `ACCT_106553` (`batch-3`), `ACCT_169347` (`batch-4`).
5. **Post-Cutoff Activity `> 2025-06-30T23:59:59Z` (4):** `ACCT_119961` (`23`), `ACCT_002328` (`21`), `ACCT_108407` (`16`, reaching corpus max timestamp `2025-07-12T18:00:00`), `ACCT_187811` (`16`) — totaling **`76`** post-cutoff rows excluded.
6. **Low-Activity Corpus Minimum & Synthetic Zero (5):** `ACCT_000410` (`5` split `b1`+`0396`), `ACCT_058480` (`5` split `b2`+`0396`), `ACCT_004635` (`5` regular-only), `ACCT_000760` (`5` `0396`-only), and `ACCT_999999` (`0` synthetic non-existent account: `cand=0`, `raw=0`, `CoverageStatus.COMPLETE`). (Real corpus minimum across `160,153` accounts in `features/all_features_v4.parquet` is `5` transactions; `0` real accounts have `0–4` transactions.)
7. **High-Activity `> 4,000`–`15,148` Transactions (12 total >4K; 3 dedicated >15K):** `ACCT_184488` (`15,148`, corpus max), `ACCT_131573` (`15,115`), `ACCT_076151` (`15,025`, single regular partition), alongside 9 high-activity accounts across the boundary/spillover strata (`4,038`–`15,058`).
8. **Tail-Only & Sequential-Gap Accounts (2):** `ACCT_120232` (`10` rows in `part_0396` only, sitting in the disjoint gap between `part_0236` and `part_0237`) and `ACCT_200190` (`1,308` rows in `part_0396` only, strictly above `part_0395` max `ACCT_200094`).

### Stage 2 Summary & Per-Account Results

- **Total Stage 2 Pruned Time:** **`7.858s`** (`7.8582s`) — cold first query (`ACCT_000002`): `0.6333s`; warm 32 accounts: `0.0601s`–`0.3026s`.
- **Totals:** `33` accounts | `151,093` raw rows | `151,017` valid pre-cutoff rows | `76` post-cutoff rows excluded | `0` duplicate IDs removed | `0` failed partitions | `0` fallback unindexed partitions | `33 / 33` `CoverageStatus.COMPLETE`.

| Account ID | Stratum | Cand | Raw Rows | Valid Rows | Post-Cutoff | Neg Isolated | AddEnr | Status | Eq | Partitions With Rows |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :--- |
| `ACCT_000002` | Phase 1B Anchor (Single Regular, >4K) | 1 | 4,038 | 4,038 | 0 | 22 | `True` | `COMPLETE` | `True` | `batch-1/part_0001` |
| `ACCT_000015` | Phase 1B Anchor (False-Pos `part_0396`) | 2 | 2,733 | 2,733 | 0 | 11 | `True` | `COMPLETE` | `True` | `batch-1/part_0001` |
| `ACCT_119961` | Phase 1B Anchor (`part_0396` + Max Post) | 2 | 2,859 | 2,836 | 23 | 14 | `False` | `COMPLETE` | `True` | `batch-3/part_0236`, `batch-4/part_0396` |
| `ACCT_156301` | Phase 1B Anchor (Batch-4 + `part_0396`) | 2 | 532 | 532 | 0 | 4 | `False` | `COMPLETE` | `True` | `batch-4/part_0308`, `batch-4/part_0396` |
| `ACCT_097111` | Phase 1B Anchor (Low-Motif `part_0396`) | 2 | 59 | 59 | 0 | 0 | `False` | `COMPLETE` | `True` | `batch-2/part_0191`, `batch-4/part_0396` |
| `ACCT_000494` | Seq Boundary (`batch-1` internal, >4K) | 3 | 11,517 | 11,517 | 0 | 65 | `True` | `COMPLETE` | `True` | `batch-1/part_0001`, `batch-1/part_0002` |
| `ACCT_051185` | Seq Cross-Batch (`b1->b2` + `part_0396`) | 3 | 1,065 | 1,065 | 0 | 6 | `False` | `COMPLETE` | `True` | `batch-1/part_0100`, `batch-2/part_0101`, `batch-4/part_0396` |
| `ACCT_102006` | Seq Cross-Batch (`b2->b3`) | 3 | 1,585 | 1,585 | 0 | 7 | `True` | `COMPLETE` | `True` | `batch-2/part_0200`, `batch-3/part_0201` |
| `ACCT_152354` | Seq Cross-Batch (`b3->b4`, >4K) | 3 | 12,304 | 12,304 | 0 | 55 | `True` | `COMPLETE` | `True` | `batch-3/part_0300`, `batch-4/part_0301` |
| `ACCT_199536` | Seq Boundary (`batch-4` late) | 3 | 1,123 | 1,123 | 0 | 6 | `False` | `COMPLETE` | `True` | `batch-4/part_0394`, `batch-4/part_0395` |
| `ACCT_002609` | 2-RG Internal Boundary (`batch-1`) | 2 | 9,929 | 9,929 | 0 | 47 | `True` | `COMPLETE` | `True` | `batch-1/part_0005` |
| `ACCT_085489` | 2-RG Internal Boundary (`batch-2`) | 2 | 2,467 | 2,467 | 0 | 11 | `True` | `COMPLETE` | `True` | `batch-2/part_0168` |
| `ACCT_113043` | 2-RG Internal Boundary (`batch-3`) | 2 | 5,845 | 5,845 | 0 | 26 | `True` | `COMPLETE` | `True` | `batch-3/part_0222` |
| `ACCT_200079` | 2-RG Internal Boundary (`batch-4`) | 2 | 896 | 896 | 0 | 4 | `False` | `COMPLETE` | `True` | `batch-4/part_0395` |
| `ACCT_027732` | 2-RG + `part_0396` (`batch-1`, >4K) | 2 | 15,058 | 15,058 | 0 | 68 | `False` | `COMPLETE` | `True` | `batch-1/part_0054`, `batch-4/part_0396` |
| `ACCT_125281` | 2-RG + `part_0396` (`batch-3`) | 2 | 1,341 | 1,341 | 0 | 5 | `False` | `COMPLETE` | `True` | `batch-3/part_0246`, `batch-4/part_0396` |
| `ACCT_050683` | 3-Part (2 seq + `0396`, `batch-1`) | 3 | 1,069 | 1,069 | 0 | 6 | `False` | `COMPLETE` | `True` | `batch-1/part_0099`, `batch-1/part_0100`, `batch-4/part_0396` |
| `ACCT_085987` | 3-Part (2 seq + `0396`, `batch-2`, >4K) | 3 | 4,108 | 4,108 | 0 | 29 | `False` | `COMPLETE` | `True` | `batch-2/part_0169`, `batch-2/part_0170`, `batch-4/part_0396` |
| `ACCT_106553` | 3-Part (2 seq + `0396`, `batch-3`, >4K) | 3 | 8,143 | 8,143 | 0 | 44 | `False` | `COMPLETE` | `True` | `batch-3/part_0209`, `batch-3/part_0210`, `batch-4/part_0396` |
| `ACCT_169347` | 3-Part (2 seq + `0396`, `batch-4`, >4K) | 3 | 14,547 | 14,547 | 0 | 73 | `False` | `COMPLETE` | `True` | `batch-4/part_0334`, `batch-4/part_0335`, `batch-4/part_0396` |
| `ACCT_002328` | Post-Cutoff (`part_0396`, `batch-1`) | 2 | 1,001 | 980 | 21 | 3 | `False` | `COMPLETE` | `True` | `batch-1/part_0005`, `batch-4/part_0396` |
| `ACCT_108407` | Post-Cutoff (`part_0396`, max ts `07-12`) | 2 | 683 | 667 | 16 | 5 | `False` | `COMPLETE` | `True` | `batch-3/part_0213`, `batch-4/part_0396` |
| `ACCT_187811` | Post-Cutoff (`part_0396`, `batch-4`) | 2 | 1,565 | 1,549 | 16 | 5 | `False` | `COMPLETE` | `True` | `batch-4/part_0372`, `batch-4/part_0396` |
| `ACCT_000410` | Low Activity (5 txns split `b1` + `0396`) | 2 | 5 | 5 | 0 | 0 | `False` | `COMPLETE` | `True` | `batch-1/part_0001`, `batch-4/part_0396` |
| `ACCT_058480` | Low Activity (5 txns split `b2` + `0396`) | 2 | 5 | 5 | 0 | 0 | `False` | `COMPLETE` | `True` | `batch-2/part_0115`, `batch-4/part_0396` |
| `ACCT_004635` | Low Activity (5 txns regular-only) | 2 | 5 | 5 | 0 | 0 | `True` | `COMPLETE` | `True` | `batch-1/part_0009` |
| `ACCT_000760` | Low Activity (5 txns `0396`-only) | 2 | 5 | 5 | 0 | 0 | `False` | `COMPLETE` | `True` | `batch-4/part_0396` |
| `ACCT_999999` | Synthetic 0-Txn (Non-Existent Check) | 0 | 0 | 0 | 0 | 0 | `None` | `COMPLETE` | `True` | `(none)` |
| `ACCT_184488` | High Activity (Corpus Max >15K) | 2 | 15,148 | 15,148 | 0 | 83 | `False` | `COMPLETE` | `True` | `batch-4/part_0365`, `batch-4/part_0396` |
| `ACCT_131573` | High Activity (`batch-3` >15K) | 2 | 15,115 | 15,115 | 0 | 68 | `False` | `COMPLETE` | `True` | `batch-3/part_0259`, `batch-4/part_0396` |
| `ACCT_076151` | High Activity (`batch-2` >15K, single) | 2 | 15,025 | 15,025 | 0 | 71 | `True` | `COMPLETE` | `True` | `batch-2/part_0150` |
| `ACCT_120232` | Sequential-Gap Tail-Only (`0396`-only) | 1 | 10 | 10 | 0 | 0 | `False` | `COMPLETE` | `True` | `batch-4/part_0396` |
| `ACCT_200190` | Max Account ID (`0396`-only > `part_0395`) | 1 | 1,308 | 1,308 | 0 | 5 | `False` | `COMPLETE` | `True` | `batch-4/part_0396` |

---

## 3. Stage 3 — Independent Full-Partition DuckDB Equivalence

Stage 3 executes an independent batched DuckDB `read_parquet` query over all **`396`** primary files with `SET TimeZone = 'UTC'` and `WHERE account_id IN (...)` (`0.960s` query time; `2.888s` total Stage 3 including Pandas normalization and multiset verification), plus an unpruned `use_footer_pruning=False` cross-check on two boundary accounts (`ACCT_000494` and `ACCT_051185`):

- **Result:** **`33 / 33` `eq=True` (`mismatches=0`, `unexpected_failures=0`)**.
- **Multiset Parity:** 100% `(transaction_id, ts_utc)` `Counter` multiset equality across all `151,017` valid pre-cutoff rows, exact `raw_rows` equality (`151,093`), exact `post_cutoff_excluded` equality (`76`), and exact SQL `TIMESTAMPTZ` vs. Pandas UTC post-cutoff parity.
- **Unpruned Cross-Check (`use_footer_pruning=False`, `396` files scanned):**
  - `ACCT_000494`: `raw_rows=11,517`, `valid=11,517`, `matches_pruned=True` (`0.394s`).
  - `ACCT_051185`: `raw_rows=1,065`, `valid=1,065`, `matches_pruned=True` (`0.311s`).

---

## 4. Hardening Fixes Applied to `src/ml/motifs/transaction_semantics.py`

All Phase 1C hardening preserves existing public signatures, `CoverageStatus.PARTIAL` fallback semantics, and pre-existing test contracts:

1. **Inverted footer bounds guard & normalized path read (`_read_account_id_row_group_bounds`):**
   - Passes `abs_path` into `pq.read_metadata(abs_path)` consistently with the cache key (`os.path.normcase(os.path.abspath(file_path))`).
   - Rejects malformed inverted statistics (`if lo > hi:`), caching and returning `(False, [])` so `find_candidate_partitions_by_footer` conservatively includes the partition instead of silently pruning valid rows.
2. **Explicit UTC session timezone (`load_account_transactions_with_coverage`):**
   - Executes `con.execute("SET TimeZone = 'UTC'")` immediately after `con = duckdb.connect()` so `TIMESTAMPTZ` Parquets (`pa.timestamp("us", tz="UTC")`) return UTC timestamps in `raw_df` regardless of host OS timezone.
3. **Non-finite `amount` classification guard (`normalize_and_classify_transactions`):**
   - Checks `if pd.isna(a) or not np.isfinite(a) or a == 0.0:` so `+inf` / `-inf` amounts classify as `ZERO_OR_INVALID` rather than corrupting `POSITIVE_INFLOW` / `NEGATIVE_REVERSAL_OR_ADJUSTMENT` totals.
4. **Uniform `pd.NA` / `pd.NaT` counterparty null handling (`normalize_and_classify_transactions`):**
   - Uses `if pd.isna(val) or str(val).strip() == "":` so `pd.NA`, `pd.NaT`, `np.nan`, `None`, and blank strings map cleanly to `None` and increment `missing_counterparty_count` instead of coercing `pd.NA` to `"<NA>"`.
5. **Previously applied structural safeguards verified intact:**
   - `threading.RLock()`-guarded `_FOOTER_STATS_CACHE` + `clear_footer_stats_cache()`, `md.num_columns != len(arrow_schema)` and `account_id` type/name checks, digit-prefix-safe split-file matching and `OSError` handling in `_check_additional_enrichment`, `max_events < 0` / `max_events == 0` guards, and typed `empty_cols` DataFrame return on empty `raw_df`.

---

## 5. Automated Fault & Edge-Case Test Coverage

Running `pytest tests/test_temporal_motifs.py tests/test_phase1c_partition_coverage.py -v` passes **`28 / 28` tests (`5.28s`)**:

- **`tests/test_temporal_motifs.py` (`16 passed`):** All 6 motif rules, negative/reversal isolation, duplicate/missing timestamp/counterparty hygiene, cutoff boundaries, determinism/order independence, `UNSUPPORTED` direction, `RuleStatus` truthfulness, synthetic footer-pruning equivalence, `PARTIAL` on `max_events`/corrupt file, and episode gap boundaries.
- **`tests/test_phase1c_partition_coverage.py` (`12 passed`):**
  - *Group 1–6 (6 tests):* Sequential + 2-RG internal splits; `part_0396` tail overlap, false-positive match, duplicate & cutoff; footer fallback variants (missing col, 0-row, 0-RG, partial RG, `write_statistics=False`, `int64`, nested struct, dictionary string) + 4-thread cache safety; full-scan equivalence with mixed timestamps, apostrophe paths, `ACCT_MISSING`, `max_events=0/<0`; corrupt/schema-bad mixed & all-bad `PARTIAL` isolation; `transactions_additional` split `a/b`, missing, digit-prefix non-collision, absent dir, and `OSError` resilience.
  - *Group 7 hardening & fault edge tests (6 tests):*
    1. Corrupt row-group data pages with intact Parquet footer (`has_stats=True` -> DuckDB batch fails -> per-partition fallback isolates corrupt file into `failed_partitions`, `CoverageStatus.PARTIAL`, healthy partition rows preserved).
    2. Missing `account_id` column end-to-end through `load_account_transactions_with_coverage` (`use_footer_pruning=True` and `False`) + `normalize_and_classify_transactions`.
    3. Multi-RG partial statistics where target account exists solely in unindexed RG1 (`has_stats=False`, conservatively scanned, row returned, `CoverageStatus.COMPLETE`).
    4. Inverted footer bounds (`lo > hi`) defensive fallback in `_read_account_id_row_group_bounds`.
    5. Corrupt `transactions_additional` enrichment file alongside valid primary Parquet (`CoverageStatus.COMPLETE`, motif detection unaffected).
    6. UTC `raw_df` timezone on `pa.timestamp("us", tz="UTC")` Parquet + `pd.NA` `counterparty_id` + `inf`/`-inf` `amount` + fractional ISO cutoff (`2025-06-30T23:59:59.000001Z` excluded vs `.000000Z` retained).
