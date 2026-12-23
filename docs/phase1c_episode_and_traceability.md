# MULE-X — Phase 1C (R2): Episode Grouping Quality & Evidence Traceability Audit

**Milestone:** M2 (`R2`) | **Status:** Verified | **Observation Cutoff:** `2025-06-30T23:59:59Z`  
**Core Modules:** `src/ml/motifs/motif_detector.py` (frozen `episode_v1.0`), `configs/motif_rules_v1.yaml` (frozen thresholds), `src/services/evidence_ledger.py` (Section `2b`), `frontend/src/components/dossier/EvidenceLedgerView.tsx`  
**Tests:** `tests/test_motif_api_and_ledger.py`, `tests/test_phase1c_episode_and_traceability.py`, `frontend/src/tests/evidence_ledger_ui.test.ts`

> **CRITICAL SCOPE & CLAIM BOUNDARY:**  
> Empirical episode grouping metrics in Part 1 are measured across **50 real accounts** (`32` stratified M1 accounts + `18` diverse accounts = `12,191` motifs grouped into `3,364` episodes), not a full-corpus `160,153`-account batch scan (`R4` restricts execution to controlled dry-runs). Temporal motifs and grouped episodes are **derived behavioral indicators**, never proof of financial crime or end-to-end funds tracing (`CLAIM_BOUNDARY_DISCLAIMER`). Both configured grouping thresholds (`72h` and `168h`) remain strictly **FROZEN** in `configs/motif_rules_v1.yaml`.

---

## Part 1 — 6-Motif Episode Grouping Quality Analysis

### 1.1 `episode_v1.0` Algorithm & Configuration Specification

`group_motifs_into_episodes` (`src/ml/motifs/motif_detector.py:118-228`) and `configs/motif_rules_v1.yaml:10-20` define deterministic episode grouping (`episode_grouping_rule_version = "episode_v1.0"`):

| Parameter / Rule | Configured Value | Implementation Detail |
| :--- | :--- | :--- |
| `rule_version` | `"episode_v1.0"` | `configs/motif_rules_v1.yaml:11` |
| `default_max_gap_hours` | `72` | Applied when `motif_type` is absent from `max_gap_hours_by_motif` |
| `max_gap_hours_by_motif` (`72h` = `259,200s`) | `FAN_IN`, `FAN_OUT`, `RAPID_INFLOW_OUTFLOW`, `BURST_ACTIVITY` | End-to-start inclusive (`<= max_gap_ns`) |
| `max_gap_hours_by_motif` (`168h` = `604,800s`) | `DORMANT_TO_ACTIVE`, `REPEATED_AMOUNT_PATTERN` | End-to-start inclusive (`<= max_gap_ns`) |
| Partitioning & Sorting | Per `MotifType`, sorted by `(window_start_ns, window_end_ns, motif_id)` | Cross-type merging is structurally impossible (`motif_detector.py:139-151`) |
| Merge Criterion & High-Water Mark | `(start_ns - current_last_ns) <= max_gap_ns` | `current_last_ns = max(current_last_ns, end_ns)` (`motif_detector.py:165-168`) |
| Episode ID Determinism | `EP-<12-hex>` (SHA-256) | Hash of `(account_id, motif_type, version, first_observed_at, last_observed_at, sorted(supporting_motif_ids))` |
| `MotifEpisode` ID Cap | `min(50, max_supporting_transaction_ids) = 50` | `MotifEpisode.unique_transaction_count` remains exact via `full_ids_by_motif_id` (`motif_detector.py:187-196, 812`) |
| Detector Overlap Suppression | `_select_non_overlapping` (`motif_detector.py:92-115`) | Enforces `cand["end_ns"] < s["start_ns"] or cand["start_ns"] > s["end_ns"]` (rejects even point-touching `start_ns == end_ns`) |

**Instance Preservation & Back-Link Observation:**
- Every detected `MotifInstance` is preserved untouched in `AccountMotifAnalysisResult.motifs` (`len(motifs) == sum(ep.window_count for ep in episodes)`). Zero motifs are dropped or ungrouped; isolated motifs become singleton episodes (`window_count=1`).
- **Back-link asymmetry:** `MotifEpisode.supporting_motif_ids` (`src/ml/motifs/contracts.py:150`) forward-links episodes to their constituent `MotifInstance`s, whereas `MotifInstance` (`contracts.py:115-137`) and `MotifInstanceResponse` (`src/schemas/motifs.py:25-46`) do **not** carry an `episode_id` field. In downstream Evidence Ledger assertions (Part 2), full bidirectional linkage (`motif_id` <-> `episode_id` <-> `supporting_transaction_ids`) is reconstructed explicitly in `value["supporting_motif_ids"]` and `value["motif_instances"]`.

---

### 1.2 Empirical Cohort & Per-Motif-Type Compression (50 Real Accounts)

Read-only evaluation via `TemporalMotifDetector.detect_for_account` across **50 real accounts** (`43` with `>= 1` motif, `7` with `0` motifs; zero customer PII exposed):
- **32 real accounts** from `STRATIFIED_MANIFEST` (`scripts/phase1c_partition_validation.py:38-72`, excluding synthetic `ACCT_999999`), covering the 5 Phase 1B baseline anchors, sequential boundaries, 2-RG splits, 3-partition spillovers, post-cutoff accounts, low-activity (`5`-txn) accounts, high-activity (`>15K`) accounts, and `part_0396`-only accounts.
- **18 diverse accounts** sampled deterministically from `account_dimension.parquet` joined with `features/all_features_v4.parquet` (prioritizing `f_dormant_months > 0` + `hash(account_id)` diversity, without accessing `train_labels.parquet`).

| Cohort Slice | Accounts | Motif Count | Episode Count | Compression Ratio (`M/E`) | Episode Reduction % |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Phase 1B 5-Account Anchor (`ACCT_000002`, `000015`, `119961`, `156301`, `097111`) | 5 | 509 | 270 | 1.8852x | 46.95% |
| M1 Stratified Real Sample (incl. Phase 1B 5) | 32 | 10,892 | 2,406 | 4.5270x | 77.91% |
| Extra Diverse Sample | 18 | 1,299 | 958 | 1.3559x | 26.25% |
| **Combined Empirical Cohort (All 50 Accounts)** | **50** | **12,191** | **3,364** | **3.6240x** | **72.41%** |

Across all 50 accounts (`2,110` singleton episodes with `window_count=1`; `1,254` multi-window episodes with `window_count >= 2`; `12,041` consecutive same-type motif pairs; `0` missing/unmatched motifs; `0` overlap or zero-gap detector-emitted pairs):

| Motif Type | Max Gap (h) | Motif Count | Episode Count | Singleton Eps (`wc=1`) | Multi-Window Eps (`wc>=2`) | Compression (`M/E`) | Reduction % | Max Windows / Ep | Max Ep Span (h) | Consec. Pairs | Merged (`<=T`) | Split (`>T`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FAN_IN` | 72 | 4,240 | 749 | 356 | 393 | 5.6609x | 82.33% | 256 | 9,746.25 | 4,210 | 3,491 | 719 |
| `FAN_OUT` | 72 | 4,927 | 733 | 392 | 341 | 6.7217x | 85.12% | 384 | 15,262.87 | 4,897 | 4,194 | 703 |
| `RAPID_INFLOW_OUTFLOW` | 72 | 1,860 | 1,161 | 794 | 367 | 1.6021x | 37.58% | 71 | 1,516.04 | 1,818 | 699 | 1,119 |
| `BURST_ACTIVITY` | 72 | 725 | 471 | 392 | 79 | 1.5393x | 35.03% | 48 | 1,660.11 | 698 | 254 | 444 |
| `DORMANT_TO_ACTIVE` | 168 | 7 | 7 | 7 | 0 | 1.0000x | 0.00% | 1 | 166.82 | 1 | 0 | 1 |
| `REPEATED_AMOUNT_PATTERN` | 168 | 432 | 243 | 169 | 74 | 1.7778x | 43.75% | 21 | 1,628.25 | 417 | 189 | 228 |
| **ALL TYPES TOTAL** | — | **12,191** | **3,364** | **2,110** | **1,254** | **3.6240x** | **72.41%** | **384** | **15,262.87** | **12,041** | **8,827** | **3,214** |

---

### 1.3 Structural Grouping Phenomena: Chaining, Cross-Bucket Merges, and Thresholds

1. **Unbounded Transitive Chaining (`49.20%` of multi-window episodes):**
   - Because `episode_v1.0` merges whenever `(next.window_start - current_last_ns) <= max_gap_hours` with no episode duration or window-count cap, **`617 / 1,254` (`49.20%`)** of multi-window episodes (or **`18.34%`** of all `3,364` episodes) exhibit multi-hop transitive chaining (`window_count >= 3` and `(last.window_start - first.window_end) > max_gap_hours`).
   - High-activity accounts generate dense daily `24h` `FAN_IN` / `FAN_OUT` windows separated by `< 72h`, driving compression ratios of `5.66x` / `6.72x` and multi-month chained spans up to `15,262.87h` (`635.95` days). By contrast, `RAPID_INFLOW_OUTFLOW` (`>= 10,000 INR` + drain ratio `[0.75, 1.50]`) and `BURST_ACTIVITY` (`>= 3x` baseline velocity) occur more sparsely (`1.60x` / `1.54x` compression).

2. **`REPEATED_AMOUNT_PATTERN` Cross-Amount-Bucket Merges & Detector Overlap Suppression:**
   - **At grouping time:** `group_motifs_into_episodes` keys only by `motif_type`, ignoring `evidence_metadata["repeated_amount_inr"]`. Consequently, **`35 / 74` (`47.30%`)** of multi-window `REPEATED_AMOUNT_PATTERN` episodes merged motifs belonging to **different** repeated-amount buckets (`2–3` distinct INR amounts within `168h`), while `39 / 74` (`52.70%`) merged windows of the same repeated amount.
   - **At detection time:** `_detect_repeated_amount` (`motif_detector.py:607-654`) collects per-`amt_key` candidates and invokes `_select_non_overlapping(candidates)` globally (line `654`). Across the 50 accounts, out of `1,633` raw per-amount candidate windows, `432` were selected, `793` were suppressed by same-amount overlap, and **`408` were suppressed by cross-amount temporal overlap** (e.g., `ACCT_000494`: a `5,000.0 INR` window `[2023-04-03T21:48:05Z..2023-04-06T01:09:35Z]` suppressed an overlapping `1,000.0 INR` window `[2023-04-04T11:45:59Z..2023-04-06T16:29:07Z]`).

3. **`DORMANT_TO_ACTIVE` 90-Day Non-Merge Mathematical Invariant (`1.0000x`):**
   - `_detect_dormant_to_active` (`motif_detector.py:531-585`) requires a preceding inactivity gap `>= 90 days` (`2,160h`) before each reactivation window (`<= 168h`). Therefore, any two detector-emitted `DORMANT_TO_ACTIVE` windows are guaranteed to satisfy `(next.window_start - prev.window_end) >= 2,160h >> 168h`. Across the 50 accounts, `0 / 7` merged (`1` consecutive pair on `ACCT_051185` separated by `91.21d` / `2,233.93h`).

4. **Consecutive Gap Boundary Distributions Around `72h` and `168h`:**
   - **`72h` rules (`11,623` consecutive pairs):**
     - Merged `<= 72h`: **`8,638`** (including **`1,025`** in `(48h..72h]`).
     - Split `> 72h`: **`2,985`**, comprising **`316`** in `(72h..84h]`, **`262`** in `(84h..96h]` (**`578`** total in `(72h..96h]` = **`19.36%`** of `72h` splits), `351` in `(96h..120h]`, `466` in `(120h..168h]`, and `1,590` in `> 168h`.
   - **`168h` rules (`418` consecutive pairs):**
     - Merged `<= 168h`: **`189`** (including **`59`** in `(120h..168h]`).
     - Split `> 168h`: **`229`**, comprising **`19`** in `(168h..200h]` (**`8.30%`** of `168h` splits), `20` in `(200h..240h]`, and `190` in `> 240h`.
   - Across all rules, `467` pairs fell within `[T - 12h, T]`.

---

### 1.4 Sanitized Representative Merge & Split Examples (Zero PII)

1. **Extreme Unbounded Chaining (`ACCT_002609`, `FAN_OUT`):**
   - `EP-DACEB92C2CFE`: `384` consecutive `FAN_OUT` windows (`4,286` unique txns, `supporting_ids_truncated=True`), spanning **`2023-09-29T19:40:42Z` to `2025-06-26T18:33:03Z` (`15,262.87h` = `635.95 days`)** merged into **1 episode** because no inter-window gap exceeded `72h`. Similarly, `ACCT_027732` `FAN_IN` `EP-6B9BC69F131A` chained `256` windows (`3,392` unique txns) across `9,746.25h` (`406.09 days`).
2. **Multi-Hop Transitive Burst Chaining (`ACCT_000002`, `BURST_ACTIVITY`):**
   - `EP-2F8D7F5145DB` (`window_count=3`, `unique_transaction_count=22`, span `139.13h`):
     - `MOTIF-6EB8A5603936` (`2025-03-11T21:13:13Z..2025-03-12T18:54:33Z`, 7 txns) -> gap `48.94h` (`<= 72h`) -> `MOTIF-8EB2D81E9843` (`2025-03-14T19:50:56Z..2025-03-15T18:19:01Z`, 7 txns) -> gap `23.52h` (`<= 72h`) -> `MOTIF-1A66DF8B63E7` (`2025-03-16T17:50:05Z..2025-03-17T16:21:18Z`, 8 txns). Direct gap between first end and last start = `94.93h > 72h`.
3. **Cross-Amount False Merge (`ACCT_000494`, `REPEATED_AMOUNT_PATTERN`):**
   - `EP-E84492B559B4` (`window_count=2`, `unique_transaction_count=14`, span `242.34h`): merges `MOTIF-8B38382DA5AA` (`2023-04-03T21:48:05Z..2023-04-06T01:09:35Z`, 5 txns, `repeated_amount_inr=5000.0`) with `MOTIF-E7BEC0F2D4E6` (`2023-04-11T13:19:16Z..2023-04-14T00:08:31Z`, 9 txns, `repeated_amount_inr=1000.0`) across a `132.16h` (`<= 168h`) gap. Similarly, `ACCT_027732` `EP-59ACAAE03A43` merges 7 windows (`500.0`, `1,000.0`, `2,000.0 INR`) across `964.57h`.
4. **Near-Boundary Merge (`ACCT_076151` & `ACCT_000494`):**
   - `ACCT_076151` `RAPID_INFLOW_OUTFLOW` `EP-83D3B16DA065`: `MOTIF-EA904DF1FA6D` merges with `MOTIF-797045406918` at gap **`71.8878h`** (`71h 53m 16s`).
   - `ACCT_000494` `FAN_OUT` `EP-40CBDE0C4EEB`: `2023-03-24T19:19:02Z` -> `2023-03-27T19:17:49Z` merges at gap **`71.9797h`** (`71h 58m 47s`).
5. **Razor-Thin Fragmentation Split (`ACCT_131573`, `FAN_OUT` — 5 seconds over `72h`):**
   - `EP-2C4174971766` (`189` windows, ending with `MOTIF-3A7D22181EA8` at `2024-03-28T16:53:32Z`) vs `EP-7BFD26D9F14D` (`28` windows, starting with `MOTIF-D35FDE7F6180` at `2024-03-31T16:53:37Z`): gap = **`72.0014h` (`72h 00m 05s`)** -> split into two episodes.
6. **Razor-Thin Fragmentation Split (`ACCT_076151`, `REPEATED_AMOUNT_PATTERN` — 62 seconds over `168h`):**
   - `EP-B6032D768E22` (`1` window `MOTIF-52F701718D68`, `1,000.0 INR`, ends `2025-05-14T12:51:07Z`) vs `EP-1D1915074F80` (`5` windows starting with `MOTIF-4FCCE3A74A51`, `1,000.0 INR`, starts `2025-05-21T12:52:09Z`): gap = **`168.0172h` (`168h 01m 02s`)** -> split despite identical repeated amount (`1,000.0 INR`).
7. **`DORMANT_TO_ACTIVE` Split (`ACCT_051185`):**
   - `MOTIF-1A77361D8ECD` (`2023-03-21T16:12:00Z..2023-03-28T12:49:00Z`, `preceding_inactivity_gap_days=354.79`) -> `EP-5F0AA71E9362` (`wc=1`); `MOTIF-2E21B578D0EC` (`2023-06-29T14:44:54Z..2023-07-05T19:05:58Z`, `preceding_inactivity_gap_days=91.21`) -> `EP-031F44D6A741` (`wc=1`). Inter-motif gap = `2,233.93h >> 168h`.

---

### 1.5 Scientific & Empirical Rationale for Keeping `72h` and `168h` FROZEN

Both `72h` and `168h` in `configs/motif_rules_v1.yaml` MUST remain **FROZEN** in Phase 1C for two independent reasons:
1. **Empirical gap continuum tradeoff:** Neither threshold sits at a bimodal trough. Widening `72h` (e.g., to `96h`) to eliminate 5-second boundary splits like `ACCT_131573` immediately merges `578` additional pairs (`19.36%` of `72h` splits) and exacerbates unbounded transitive chaining (already `49.20%` of multi-window episodes). Narrowing `72h` (e.g., to `48h`) fragments `1,025` multi-day/weekend bursts in `(48h..72h]`. Similarly, `168h` sits smoothly between `59` pairs in `(120h..168h]` and `19` pairs in `(168h..200h]`.
2. **Scientific evaluation & leakage governance (R5):** As documented in `docs/phase1c_scientific_evaluation.md`, all `96,091` labelled accounts in `data/train_labels.parquet` were exposed during v1–v7 model/feature development, and `data/test_accounts.parquet` (`64,062` accounts) is unlabelled—zero untouched labelled holdout exists. Tuning `72h` / `168h` or redefining `episode_v1.0` without an untouched external holdout or nested customer-grouped CV (`StratifiedGroupKFold`) would leak dataset-specific properties into heuristic rules and break baseline comparability.

---

## Part 2 — Evidence Traceability Audit & Lossless Upgrade

### 2.1 Diff Summary vs Phase 1B (`src/services/evidence_ledger.py` Section `2b`)

| Dimension | Phase 1B Baseline (`.bak`, 450 lines) | Intermediate Partial Refactor (524 lines) | Phase 1C M2 Lossless Upgrade (Current) |
| :--- | :--- | :--- | :--- |
| **Granularity** | 1 assertion per `motif_type` (only `rep_episode[0]`, `rep_motif[0]`) | 1 assertion per `MotifEpisode` + orphan `MotifInstance`s | 1 assertion per `MotifEpisode` + orphan `MotifInstance`s (zero dropped episodes/motifs) |
| **MotifService Call** | `motif_service.get_account_motifs(account_id)` | `motif_service.get_account_motifs(account_id)` | `motif_service.get_full_account_motifs(account_id)` (isolated from pagination) |
| **Type Loop Guard** | `if motif_analysis.motifs:` + `motifs_by_type.keys()` | `if motif_analysis.motifs:` + `motifs_by_type.keys()` | `if motif_analysis.motifs or motif_analysis.episodes:` + `sorted(set(motifs_by_type) \| set(episodes_by_type))` |
| **`ep_motifs` Fallback** | Selected `sorted_motifs[0]` | Fell back to `type_motifs` if `ep_motifs` empty | **No fallback to `type_motifs`**; cleanly derives fields from `ep` (`representative_motif_id = ep.supporting_motif_ids[0] if ep.supporting_motif_ids else None`) |
| **`claim_code` / `source_record_id`** | `MOTIF_INDICATOR_<TYPE>`, `motif_id=<rep>` | `MOTIF_INDICATOR_<TYPE>_EP_<EP_ID>`, `episode_id=<EP_ID>` (or `_MOTIF_<ID>`) | Same per-episode & orphan codes |
| **Transaction ID Cap** | Sliced to `[:10]` | `_MAX_TXIDS_PER_ASSERTION = 25` over `ep.supporting_transaction_ids` | **Removed `_MAX_TXIDS_PER_ASSERTION`**; uncapped sorted union across `ep.supporting_transaction_ids` and all `m.supporting_transaction_ids` |
| **Per-Instance Lineage** | Absent | Absent (`instance_count` only) | Added `value["motif_instances"]` (ordered per-instance IDs, windows, counts, `supporting_transaction_ids`, truncation flags) |
| **Claim Boundary** | `"Derived behavioral indicator..."` | `"Derived behavioral indicator..."` | `CLAIM_BOUNDARY_DISCLAIMER` imported from `src.schemas.motifs`, stored in `value["claim_boundary_disclaimer"]` and appended to `limitations` |
| **Detection Duplication** | None (delegated to `motif_service`) | None | **Zero** duplicate motif detection logic (Section `2` remains pre-Phase-1B structuring/dormancy checks) |

### 2.2 Two-Layer Truncation Root Cause & 10-Account Lossless Verification

Prior to M2, two independent truncation layers broke transaction-level traceability on multi-window episodes:
1. **Upstream `MotifEpisode` cap (`configs/motif_rules_v1.yaml:13`, `motif_detector.py:194-196`):** `MotifEpisode.supporting_transaction_ids` is capped at `50` IDs, even when `ep.unique_transaction_count` is `364` (`ACCT_119961`) or `943` (`ACCT_000494`). Meanwhile, every individual `MotifInstance` in those episodes had `<= 21` transactions (`< 25` motif cap), so `motif_analysis.motifs` already held **100%** of the underlying transaction IDs (`trunc_m = 0`).
2. **Ledger cap (`_MAX_TXIDS_PER_ASSERTION = 25`):** `evidence_ledger.py` previously read *only* `ep.supporting_transaction_ids` (ignoring `ep_motifs[i].supporting_transaction_ids`) and sliced at `25`, silently dropping **`192 / 280` (`68.6%`)** of motif trails on `ACCT_119961` and **`901 / 1,119` (`80.5%`)** on `ACCT_000494`, while misreporting `total_supporting_transaction_count = 50` instead of `364` / `943`.

By taking the uncapped sorted union `sorted(set(ep.supporting_transaction_ids).union(*(m.supporting_transaction_ids for m in ep_motifs)))`, setting `total_supporting_transaction_count = max(ep.unique_transaction_count, len(ordered_tids))`, and reporting `supporting_transaction_ids_truncated = any(m.supporting_ids_truncated for m in ep_motifs) or (len(ordered_tids) < ep.unique_transaction_count)`, **100% of recoverable transaction IDs are preserved**:

| Account | Motifs | Episodes | Motif Asserts | `trunc_m` | `trunc_ep` (Upstream 50-cap) | Max Ep `ep.supp / uniq_tx` | Pre-M2 Lost Ep Txns | Pre-M2 Motifs Missing Txns | Post-M2 Union == `uniq_tx`? | Post-M2 Lost Txns |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: |
| `ACCT_156301` | 13 | 13 | 13 | 0 | 0 | `6 / 6` | 0 | 0 / 13 | **Yes (13/13)** | **0** |
| `ACCT_000002` | 134 | 126 | 126 | 0 | 0 | `22 / 22` | 0 | 0 / 134 | **Yes (126/126)** | **0** |
| `ACCT_000015` | 82 | 80 | 80 | 0 | 0 | `15 / 15` | 0 | 0 / 82 | **Yes (80/80)** | **0** |
| `ACCT_119961` | 280 | 51 | 51 | 0 | 11 | `50 / 364` | 370 | 192 / 280 (`68.6%`) | **Yes (51/51)** | **0** |
| `ACCT_097111` | 0 | 0 | 0 | 0 | 0 | `0 / 0` | 0 | 0 / 0 | N/A | **0** |
| `ACCT_045849` | 100 | 87 | 87 | 0 | 0 | `22 / 22` | 0 | 0 / 100 | **Yes (87/87)** | **0** |
| `ACCT_200079` | 1 | 1 | 1 | 0 | 0 | `2 / 2` | 0 | 0 / 1 | **Yes (1/1)** | **0** |
| `ACCT_000494` | 1,119 | 137 | 137 | 0 | 23 | `50 / 943` | 613 | 901 / 1,119 (`80.5%`) | **Yes (137/137)** | **0** |
| `ACCT_000008` | 0 | 0 | 0 | 0 | 0 | `0 / 0` | 0 | 0 / 0 | N/A | **0** |
| `ACCT_200190` | 2 | 2 | 2 | 0 | 0 | `—` | 0 | 0 / 2 | **Yes (2/2)** | **0** |

*Honest upstream truncation fallback:* If an unseen account has a single motif window with `> 25` transactions, frozen `configs/motif_rules_v1.yaml:5` caps `MotifInstance.supporting_transaction_ids` at `25`. In that case, `evidence_ledger.py` does not duplicate detection logic to re-scan raw transactions; instead, `supporting_transaction_ids_truncated` is set to `True` and `total_supporting_transaction_count` accurately reports `max(ep.unique_transaction_count, len(ordered_tids))` (or `max(om.total_supporting_events or om.transaction_count, len(ordered_tids))` for orphan motifs).

### 2.3 End-to-End Traceability Graph Walk & UI Safeguard

Every detected motif instance now traces cleanly through the full lineage graph:

```
MotifInstance (MOTIF-*, window_start..window_end, supporting_transaction_ids)
   └─▶ MotifEpisode (EP-*, supporting_motif_ids, unique_transaction_count)
          └─▶ EvidenceAssertion (MOTIF_INDICATOR_<TYPE>_EP_<EP_ID>, AssertionType.DERIVED_INDICATOR)
                 ├─ value["supporting_motif_ids"]        == ep.supporting_motif_ids
                 ├─ value["motif_instances"]             == [full per-instance metadata & txns]
                 ├─ value["supporting_transaction_ids"]  == sorted union of all member txns
                 ├─ value["claim_boundary_disclaimer"]   == CLAIM_BOUNDARY_DISCLAIMER
                 └─ source_refs                          == ["transactions:transaction_id=<tid>", ...]
```

- **Cache & Pagination Isolation:** Calling `motif_service.get_full_account_motifs(account_id)` ensures paginated API requests (`GET /api/v1/accounts/{id}/motifs?motifs_limit=2&episodes_limit=2`) never affect `EvidenceLedgerService` manifests (`test_evidence_ledger_cache_and_full_motifs_isolation_from_paginated_calls`).
- **Frontend UI Safeguard (`frontend/src/components/dossier/EvidenceLedgerView.tsx`):** Because uncapped episode assertions can carry up to `943` `source_refs` (`10,339` refs across `137` cards on `ACCT_000494`), `EvidenceLedgerView.tsx` tracks per-card `expandedRefs` state (`DEFAULT_VISIBLE_SOURCE_REFS = 12`). Cards with `> 12` `source_refs` render the first `12` badges plus a `"Show all {totalRefs} source references"` / `"Show fewer"` toggle button, protecting DOM performance while keeping the underlying manifest JSON and CSV export (`exportCsv.ts`) 100% lossless.
