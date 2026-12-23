# MULE-X — Phase 1C: API Pagination, Caching, Payload & Latency Report

**Phase:** 1C (R3) | **Catalogue:** `configs/motif_rules_v1.yaml` (`v1.0.0`, `episode_v1.0`) | **Observation Cutoff:** `2025-06-30T23:59:59Z`  
**Scope & Guardrails:** Controlled API payload, latency, bounded pagination, cache concurrency, and frontend progressive-loading verification across the 5-account sample (`ACCT_000002`, `ACCT_000015`, `ACCT_119961`, `ACCT_156301`, `ACCT_097111`). All transaction reads are strictly read-only over Parquet; no customer PII or ground-truth mule labels are exposed.

---

## 1. Benchmark Methodology

- **Test Harness:** In-process FastAPI `TestClient(app)` with `account_store` (`160,153` accounts) pre-loaded.
- **Cold vs. Warm Protocol:**
  - **First-ever query (`ACCT_000002`):** Cleared `motif_service` LRU cache with cold Parquet footer metadata cache (`_FOOTER_STATS_CACHE`), capturing initial 396-footer scan + DuckDB query + motif detection (`575.11 ms`).
  - **Per-account cold motif-cache run:** `motif_service.clear_cache()` before the first `GET /api/v1/accounts/{account_id}/motifs?motifs_limit=25&episodes_limit=25` call (with footer metadata already cached).
  - **Warm runs (`N = 5` iterations per mode):** Measured wall-clock round-trip latency (`time.perf_counter()`, reporting median / min / max in ms) and exact HTTP JSON payload size (`len(response.content)` in bytes) across:
    1. `GET /motif-summary`
    2. `GET /motifs?motifs_limit=25&episodes_limit=25` (default bounded page)
    3. `GET /motifs?motifs_limit=25&episodes_limit=25&deduplicate_transaction_refs=true`
    4. `GET /motifs?motifs_limit=10&episodes_limit=10` (and `deduplicate_transaction_refs=true`)
    5. `GET /motifs?motifs_limit=100&episodes_limit=100` (and `deduplicate_transaction_refs=true`)
    6. `GET /motifs?motifs_limit=20&episodes_limit=20&motif_type=RAPID_INFLOW_OUTFLOW`
- **Before Baseline:** Unpaginated `motif_service.get_full_account_motifs(account_id)` serialized JSON size (alongside Phase 1B `AccountMotifAnalysisResponse` byte sizes from `docs/phase1b_audit_and_performance.md` Section 2.1).

---

## 2. Before vs. After Payload & Latency Results (5 Sample Accounts)

### 2.1 Payload Size Comparison (Bytes & Reduction vs. Unpaginated Full Response)

| Account ID | Motifs / Episodes | Phase 1B `/motifs` (`B`) | Phase 1C Full `get_full_account_motifs` (`B`) | `/motif-summary` (`B`, vs Full) | `/motifs` `limit=25` (`B`, vs Full) | `/motifs` `limit=25, dedup=true` (`B`) | `/motifs` `limit=10` (`B`, vs Full) | `/motifs` `limit=10, dedup=true` (`B`) | `/motifs` `limit=100` (`B`) | `/motifs` `limit=100, dedup=true` (`B`) | `motif_type=RAPID` `limit=20` (`B`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ACCT_000002` | `134 / 126` | `239,961` | `240,324` | `4,269` (**`-98.2%`**) | `50,961` (**`-78.8%`**) | `48,282` (`-79.9%`) | `24,156` (**`-89.9%`**) | `23,094` (`-90.4%`) | `185,469` (`-22.8%`) | `175,500` (`-27.0%`) | `43,707` (`-81.8%`) |
| `ACCT_000015` | `82 / 80` | `150,748` | `151,103` | `4,187` (**`-97.2%`**) | `50,407` (**`-66.6%`**) | `47,728` (`-68.4%`) | `23,676` (**`-84.3%`**) | `22,682` (`-85.0%`) | `151,105` (`+0.0%`) | `142,395` (`-5.8%`) | `22,001` (`-85.4%`) |
| `ACCT_119961` | `280 / 51` | `342,338` | `342,697` | `4,311` (**`-98.7%`**) | `59,542` (**`-82.6%`**) | `57,437` (`-83.2%`) | `27,912` (**`-91.9%`**) | `26,620` (`-92.2%`) | `165,841` (`-51.6%`) | `159,959` (`-53.3%`) | `45,607` (`-86.7%`) |
| `ACCT_156301` | `13 / 13` | `29,294` | `29,649` | `4,176` (**`-85.9%`**) | `29,649` (`+0.0%`) | `29,049` (`-2.0%`) | `24,298` (`-18.0%`) | `23,899` (`-19.4%`) | `29,651` (`+0.0%`) | `29,051` (`-2.0%`) | `24,431` (`-17.6%`) |
| `ACCT_097111` | `0 / 0` | `5,286` | `5,633` | `3,990` (**`-29.2%`**) | `5,635` (`+0.0%`) | `5,634` (`+0.0%`) | `5,635` (`+0.0%`) | `5,634` (`+0.0%`) | `5,637` (`+0.1%`) | `5,636` (`+0.1%`) | `5,653` (`+0.4%`) |

**Key Payload Findings:**
1. **Default Bounded Page (`limit=25`):** Reduces payload by **`66.6% – 82.6%`** on multi-motif accounts (`342,697 B -> 59,542 B` on `ACCT_119961`; `240,324 B -> 50,961 B` on `ACCT_000002`), and at `limit=10` achieves **`84.3% – 92.2%`** reduction.
2. **Lightweight `/motif-summary`:** Remains **`3,990 – 4,311 B`** (`-85.9%` to `-98.7%` vs. full `/motifs` on active accounts), matching Phase 1B summary byte sizes exactly after removing spurious pagination/filter fields from `AccountMotifSummaryResponse`.
3. **Lossless Non-Inflating `deduplicate_transaction_refs=true`:** Strictly reduces or preserves byte size across every account and page size (`-994 B` to `-9,969 B` additional savings vs. `deduplicate_transaction_refs=false`; e.g., `ACCT_119961` `limit=100`: `165,841 B -> 159,959 B`, `-5,882 B`), eliminating earlier lookup-array bloat while keeping every episode's transaction references 100% recoverable via `supporting_motif_ids -> motifs`.

### 2.2 Cold vs. Warm Wall-Clock Latency (`N = 5` Warm Iterations, ms)

| Account ID | Cold Motif-Cache (`limit=25`, ms) | `/motif-summary` Warm Median (min–max ms) | `/motifs` `limit=25` Warm Median (min–max ms) | `/motifs` `limit=25, dedup=true` Warm Median (min–max ms) | `/motifs` `limit=10` Warm Median (min–max ms) | `/motifs` `limit=100` Warm Median (min–max ms) | `motif_type=RAPID` Warm Median (min–max ms) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ACCT_000002` | `356.29` *(1st w/ footer scan: `575.11`)* | `6.97` (`6.53–8.41`) | `9.26` (`9.09–9.68`) | `9.25` (`8.50–10.37`) | `7.95` (`7.29–8.79`) | `17.75` (`13.80–19.02`) | `7.76` (`7.69–10.59`) |
| `ACCT_000015` | `299.91` | `5.91` (`5.23–6.39`) | `7.84` (`6.34–8.72`) | `9.37` (`6.78–11.11`) | `7.55` (`6.99–8.09`) | `11.45` (`10.78–12.26`) | `6.92` (`6.26–7.78`) |
| `ACCT_119961` | `481.51` | `6.24` (`5.71–6.80`) | `9.66` (`8.06–10.27`) | `9.61` (`8.48–9.73`) | `8.51` (`7.58–9.01`) | `13.10` (`11.95–14.32`) | `8.82` (`8.36–9.16`) |
| `ACCT_156301` | `207.83` | `5.86` (`5.71–6.47`) | `7.24` (`5.86–7.62`) | `7.47` (`7.39–8.30`) | `7.72` (`6.55–9.49`) | `7.85` (`7.45–8.53`) | `7.11` (`6.62–7.94`) |
| `ACCT_097111` | `178.69` | `5.85` (`5.49–6.98`) | `9.59` (`6.04–20.03`) | `10.06` (`7.08–14.93`) | `6.72` (`6.47–7.48`) | `7.27` (`6.52–8.00`) | `6.91` (`5.76–8.27`) |

- **Cache Speedup:** Warm LRU-cached endpoint responses complete in **`5.85 – 10.06 ms`** median at default `limit=25` / `/motif-summary` (`~20x–50x` faster than cold `178.69 – 481.51 ms` DuckDB/detector execution).

---

## 3. Bounded Pagination, Filtering & Deduplication Contract

1. **Bounded Offset/Limit Parameters (`src/api/v1/accounts.py`, `src/schemas/common.py`, `src/schemas/motifs.py`):**
   - `GET /api/v1/accounts/{account_id}/motifs` accepts `motifs_offset` (`>= 0`, default `0`), `motifs_limit` (`1..100`, default `settings.default_page_size = 25`), `episodes_offset` (`>= 0`, default `0`), `episodes_limit` (`1..100`, default `25`), `motif_type` (`Optional[MotifType]`), and `deduplicate_transaction_refs` (`bool`, default `false`).
   - Out-of-bounds limits (`<= 0` or `> 100`), negative offsets (`< 0`), or invalid `motif_type` values are rejected with **HTTP `422`** (and **`InvalidQueryError`** on direct `MotifService` calls).
2. **Exact Totals & Explicit `OffsetPaginationMeta` (Zero Silent Truncation):**
   - `total_motifs` and `total_episodes` (as well as `motifs_by_type` and `episodes_by_type`) always report full-account totals.
   - `filtered_total_motifs` and `filtered_total_episodes` report exact filtered counts matching `motif_type_filter`.
   - `motifs_pagination` and `episodes_pagination` each report `{ offset, limit, total, returned, has_more, next_offset }`, where `has_more = (offset + returned) < total` and `next_offset = offset + returned` when `has_more` is `True` (else `None`). Out-of-range offsets return `[]` with `returned = 0`, `has_more = False`, and exact `total`.
3. **Deterministic Stable Ordering (`src/services/motif_service.py`):**
   - Motifs are sorted deterministically by `(window_start, rule_id, motif_id)`.
   - Episodes are sorted deterministically by `(_parse_iso_utc_ns(first_observed_at), motif_type.value, episode_id)`.
4. **Lossless `deduplicate_transaction_refs` Semantics:**
   - When `deduplicate_transaction_refs=True`, `paged_motifs[*].supporting_transaction_ids` remain intact (with intra-list duplicates removed via `dict.fromkeys`).
   - For each `ep` in `paged_episodes`, transaction IDs are omitted from `ep.supporting_transaction_ids` **only** if they already appear in a motif `m` in `paged_motifs` referenced by `ep.supporting_motif_ids`. Any omitted reference is 100% recoverable from `paged_motifs` in the same HTTP response without cross-page ambiguity or payload inflation (`transaction_refs` remains `None`).
5. **Lightweight `/motif-summary`:**
   - `AccountMotifSummaryResponse` excludes `motifs`, `episodes`, `history_coverage`, and pagination/filter fields, keeping responses under `~4.3 KB`.

---

## 4. Thread-Safe LRU Cache & Backwards Compatibility

- **Thread-Safe Bounded Cache (`src/services/motif_service.py`):**
  - `MotifService` uses `OrderedDict` (`max_cache_size = 256` default) protected by `threading.RLock()` on all reads, LRU promotions (`move_to_end`), insertions, evictions (`popitem(last=False)`), and `clear_cache()`.
  - DuckDB/Parquet detection (`self._detector.detect_for_account`) runs **outside** `self._lock`, avoiding lock contention across concurrent requests.
  - Deep-copy isolation (`model_copy(deep=True)`) ensures mutations to returned slices or `deduplicate_transaction_refs` transformations never corrupt cached state.
- **Backwards Compatibility:**
  - `MotifService.get_full_account_motifs(account_id, max_events=None)` returns the complete deep-copied unpaginated response.
  - Legacy unpaginated `MotifService.get_account_motifs(account_id)` calls (with all pagination/filter/dedup parameters defaulted) delegate to `get_full_account_motifs(...)`, preserving `EvidenceLedgerService` (`src/services/evidence_ledger.py`) Section `2b` compatibility without changes.

---

## 5. Frontend Progressive Loading Architecture

- **Mount-Time Summary Badge (`frontend/src/pages/AccountDossierPage.tsx`):**
  - On dossier mount, `AccountDossierPage` fetches only `GET /api/v1/accounts/{id}/motif-summary` (`['account-motif-summary', id]`, `~4.2 KB`) to populate the `"Temporal Motifs"` tab badge count (`motifSummary?.total_motifs`).
- **Deferred Paginated Loading (`activeTab === 'motifs'`):**
  - `GET /api/v1/accounts/{id}/motifs` is disabled (`enabled: !!id && activeTab === 'motifs'`) until the user activates the Temporal Motifs tab, then loads `MOTIF_PAGE_SIZE = 25` with `deduplicate_transaction_refs: true`.
- **Independent Accumulation & Server-Side Filtering (`TemporalMotifsView.tsx` & `AccountDossierPage.tsx`):**
  - Independent `"Load More Motifs"` (`data-testid="load-more-motifs-btn"`) and `"Load More Episodes"` (`data-testid="load-more-episodes-btn"`) controls append unseen IDs without regressing the other entity's pagination metadata.
  - Selecting a `motif_type` filter triggers a server-side query resetting both offsets to `0`.
  - `resolveEpisodeTransactionIds(episode, motifById)` seamlessly reconstructs deduplicated episode transaction IDs from `supporting_motif_ids -> motifById` for episode expansion and `TransactionTimeline` inspection, and clicking a motif ID located on a later page surfaces a non-crashing inline notice.

---

## 6. Verification Summary

- **Backend Pagination Suite (`tests/test_phase1c_api_pagination.py`):** **`24/24` passed** (`7.72s`).
- **Full Backend Suite (`pytest -v`):** **`139 passed, 1 failed`** (`32.77s`). All M3 pagination/cache/API tests (`24/24`) and `tests/test_differentiator_api_contracts.py` (`7/7`) passed; the single failure (`tests/test_motif_api_and_ledger.py::test_motif_to_evidence_ledger_derived_indicator_mapping`) stems from M2's parallel update in `src/services/evidence_ledger.py` emitting `13` per-episode `MOTIF_INDICATOR_<TYPE>_EP_<ID>` assertions while that Phase 1B test still asserts `1` assertion per motif type (`13 == 3`).
- **OpenAPI Spec Parity:** `app.openapi() == openapi.json == frontend/openapi.json` (`18` paths), with surgical `frontend/src/types/api.d.ts` contract alignment.
- **Frontend Tests & Production Build:** `vitest run` (`6` files, `60` tests passed) and `npm run build` (`tsc -b && vite build`, `0` TypeScript/Vite errors).
