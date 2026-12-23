# MULE-X — Phase 1A Controlled Pilot & Performance Validation Report

**Phase:** 1A (Stages C, D, E, F, G) | **Catalogue Config:** `configs/motif_rules_v1.yaml` (`v1.0.0`) | **Audit Cutoff:** `2025-06-30T23:59:59Z`  
**Scope Guardrail:** Evaluated strictly on controlled 1-partition samples via DuckDB out-of-core queries; no full 396-partition / 397M-row scan was triggered and no GBDT retraining or frozen-feature updates occurred.

---

## 1. Controlled Pilot Results (`4` Accounts Across `2` Partitions)

| Account ID | Source File Scanned | Raw Events | Valid Pre-Cutoff Events | Post-Cutoff Excluded | Negative Postings Isolated | Span (Days) | Left Censored | Query (s) | Detect (s) | Detected Motifs |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :--- |
| `ACCT_000002` | `batch-1/part_0001.parquet` (`1` file) | 4,038 | 4,038 | 0 | 22 | 1,822 | Yes (`2019-08-05`) | 0.1674 | 1.3133 | `134` (`FAN_IN=19, FAN_OUT=30, RAPID=22, BURST=63`) |
| `ACCT_000005` | `batch-1/part_0001.parquet` (`1` file) | 554 | 554 | 0 | 3 | 1,822 | Yes (`2019-01-03`) | 0.1333 | 0.2051 | `1` (`RAPID=1`) |
| `ACCT_000015` | `batch-1/part_0001.parquet` (`1` file) | 2,733 | 2,733 | 0 | 11 | 1,181 | No | 0.1558 | 1.0352 | `82` (`FAN_IN=11, FAN_OUT=16, RAPID=9, BURST=46`) |
| `ACCT_119961` | `batch-4/part_0396.parquet` (`1` file) | 41 | 18 | **23** | 0 | 13 | No | 0.1691 | 0.0858 | `2` (`RAPID=2`; `BURST` & `DORMANT`: `INSUFFICIENT_HISTORY`) |

---

## 2. Performance Observations & Reader Limitation Analysis

1. **Peak Memory:** `3.46 MB` peak Python heap allocation (`tracemalloc`) across the 3-account `batch-1` pilot (processing `7,325` total events cleanly out-of-core via DuckDB predicate pushdown), and `0.30 MB` for `ACCT_119961`.
2. **Latency Scaling:** Single-file DuckDB predicate pushdown stayed within `0.13–0.17s` per account, and sliding-window detection completed in `0.09–1.31s` for up to `4,038` events (`O(n log n)` / two-pointer linear scans).
3. **Existing `TransactionReader` Sufficiency Verdict:** `src/data/transactions.py:TransactionReader.get_account_transactions(limit=1000)` silently drops older history (`df.iloc[-limit:]`) whenever an account exceeds `1,000` transactions (`14/15` sampled accounts in `part_0001`, and `2/3` accounts in this pilot: `4,038` and `2,733` events). Furthermore, `TransactionReader` lacks a default `2025-06-30T23:59:59Z` cutoff and aggregates negative postings via `.abs()`. The Temporal Motif Engine bypasses that silent truncation via `load_account_transactions_out_of_core()` and sets explicit `history_truncated` metadata only if a caller explicitly passes `max_events`.
4. **Calibration Observation (Non-Label-Conditioned):** `ACCT_000002` (`4,038` txns / `1,822` days = `2.20` tx/day) triggered `63` non-overlapping 24h `BURST_ACTIVITY` windows over 5 years under the `max(6, 3x baseline)` threshold (`~7` tx/day). Per Phase 1A rules, thresholds were not tuned on `is_mule`; Phase 1B evaluation should compare empirical rate percentiles against baseline variance rather than lowering coverage or hardcoding thresholds.
5. **Production Scaling Note:** Before executing full-corpus motif extraction across all `396` partition files (`397.88M` rows), accounts should be bucketed by `account_id` or queried in grouped partition sweeps inside DuckDB rather than executing `160,153` individual 396-file globs (`160,153 × full glob` would incur massive per-query parquet footer overhead).

---

## 3. Unresolved Data Limitations Tracked in Output Contracts

* `left_censored`: Accounts opened prior to `2020-07-01` lack pre-extract history; silence before `2020-07-01` is excluded from dormancy computation.
* Reversal-link absence: Negative amounts (`< 0`) across `C` and `D` reduce balance algebraically (`delta = amount < 0`) with no `original_transaction_id`; isolated as `NEGATIVE_POSTING_REVERSAL_OR_ADJUSTMENT` (`negative_postings_isolated: 22` on `ACCT_000002`, `11` on `ACCT_000015`).
* Temporal proximity vs funds tracing: `RAPID_INFLOW_OUTFLOW` reports `funds_tracing_verified: false` because internal mirror legs and off-extract `CP_*` endpoints are incomplete (`0/500` reciprocal rows observed in `part_0396`).
* Cutoff protection validated: `ACCT_119961` confirmed `23` post-`2025-06-30` transactions excluded cleanly (`post_cutoff_excluded = 23`), while sparse `13`-day span cleanly returned `INSUFFICIENT_HISTORY` (`None` features in `motif_features.py`) for `BURST_ACTIVITY` and `DORMANT_TO_ACTIVE`.
