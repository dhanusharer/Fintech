# MULE-X — Phase 1A: Transaction Data Semantics Audit

**Phase:** 1A (Stage A) | **Audit Cutoff:** `2025-06-30T23:59:59Z` | **Dataset:** RBIH NFPC Phase 2 Parquet Extract  
**Verification Basis:** Schema inspection (`pyarrow.parquet`), bounded DuckDB partition queries (`data/transactions/batch-1/part_0001.parquet`, `data/transactions/batch-4/part_0396.parquet`, paired `transactions_additional`), serving dimension comparison (`data/accounts.parquet`, `data/serving/account_dimension.parquet`), and source code audit (`src/data/transactions.py`, `src/services/evidence.py`, `src/services/timeline.py`, `feature_builders/build_features.py`).

---

## 1. Verified Schemas & Types

### 1.1 Primary Transactions (`data/transactions/batch-*/part_*.parquet` — `396` files)
| Column | PyArrow Type | Nulls Observed (Sampled Parts) | Verified Role |
| :--- | :--- | :---: | :--- |
| `transaction_id` | `string` | `0` | Unique transaction identifier |
| `account_id` | `string` | `0` | Primary bank account (`ACCT_*`); accounts can span multiple partition files (`ACCT_156301` spans `2` files) |
| `transaction_timestamp` | `string` | `0` | Naive timestamp string (`YYYY-MM-DDTHH:MM:SS` or `YYYY-MM-DD HH:MM:SS`) |
| `mcc_code` | `int64` | `0` | Merchant Category Code |
| `channel` | `string` | `0` | Payment/posting channel (`UPC`, `UPD`, `IPM`, `STD`, `ATW`, `SCW`, etc.) |
| `amount` | `double` | `0` | Signed ledger posting amount in INR |
| `txn_type` | `string` | `0` | Posting type flag: `"C"` or `"D"` only |
| `counterparty_id` | `string` | `0` | Counterparty endpoint (`CP_*`, `ACCT_*`, or system tag `BANK_INTEREST`) |

### 1.2 Supplementary Transactions Additional (`data/transactions_additional/batch-*/part_*.parquet` — `311` files)
Notice **`85` of `396` transaction partitions lack a corresponding `transactions_additional` file**, making fields such as `balance_after_transaction`, `mnemonic_code`, `part_transaction_type`, `latitude`, `longitude`, and `ip_address` partially unavailable across the full extract.

---

## 2. Empirical Audit Findings (10 Required Questions)

1. **Signed vs Positive Amounts:** `amount` is **signed** (`double`). In `docs/audit_semantics_summary.json` (`397,875,323` total transactions), `395,915,096` (`99.51%`) are positive (`> 0`), **`1,960,227` (`0.4927%`) are strictly negative (`< 0`)**, and **`0` are zero (`= 0`)**. Sample partition checks confirm `4,893 / 1,000,000` (`part_0001.parquet`) and `946 / 670,496` (`part_0396.parquet`) negative rows.
2. **Actual `txn_type` Values & Running-Balance Verification:** Only `"C"` (`467,493` in `part_0001`) and `"D"` (`532,507` in `part_0001`) appear. Joining `batch-1/part_0001.parquet` with `transactions_additional/batch-1/part_0001.parquet` (`999,593` consecutive pairs with non-null `balance_after_transaction` deltas):
   - `(txn_type == "C") & (amount > 0)`: `460,196 / 464,986` pairs match `balance_after - prev_bal == +amount` (`0` match `-amount`) -> **verified credit / inflow**.
   - `(txn_type == "D") & (amount > 0)`: `524,202 / 529,715` pairs match `balance_after - prev_bal == -amount` (`0` match `+amount`) -> **verified debit / outflow**.
3. **Direction Classification (`Inflow` vs `Outflow`):** Because negative postings decrease balance regardless of `txn_type`, only strictly positive rows carry clear directional transfer semantics:
   - **Inflow:** `txn_type == "C" and amount > 0`
   - **Outflow:** `txn_type == "D" and amount > 0`
4. **Reversals & Negative Postings:** Negative amounts (`amount < 0`) appear on **both** `txn_type == "C"` (`2,308` pairs in `part_0001`, e.g., `TXN_0000234420`: `C`, `-3000.00`, `delta = -3000.00`) and `txn_type == "D"` (`2,584` pairs in `part_0001`, e.g., `TXN_0000233559`: `D`, `-43.97`, `delta = -43.97`). Empirically, `2,284/2,308` (`C < 0`) and `2,564/2,584` (`D < 0`) match `balance_after - prev_bal == amount < 0` algebraically (`0` match `+abs(amount)`). Negative amounts **always reduce ledger balance** and represent reversals/refunds/clawbacks/adjustments—using `.abs()` (as legacy services/readers did) falsely inflates gross inflows and outflows.
5. **Reversal-Link Identifiers:** **None exist** in either `transactions` or `transactions_additional`. Therefore, deterministically pairing a negative reversal/adjustment to the specific original transaction it reversed is **unsupported**.
6. **Transaction ID Uniqueness:** `1,000,000 / 1,000,000` unique in `part_0001.parquet`, `670,496 / 670,496` unique in `part_0396.parquet`, and `532 / 532` unique across the `2` files containing `ACCT_156301`. Even so, because accounts span multiple files, the Motif Engine explicitly deduplicates `transaction_id` deterministically and surfaces `duplicate_transaction_ids_removed`.
7. **Timestamp Timezone & Cutoff Behaviour:** Timestamps are stored as timezone-naive strings with mixed separators (`T` and space). Normalization maps valid strings to UTC (`2025-06-30T23:59:59Z` observation cutoff). Critically, **`batch-4/part_0396.parquet` contains `356` post-cutoff transactions up to `2025-07-12T18:00:00`**. All motif detection MUST enforce `ts <= 2025-06-30T23:59:59Z`.
8. **Missing Identifiers & System Counterparties:** Sampled partitions show `0` null `transaction_id`, `0` null `transaction_timestamp`, and `0` null `counterparty_id`. However, `BANK_INTEREST` (`13,203` rows in `part_0001`, channel `STD`, `11,917` `C` + `1,286` `D`) is a bank interest/system posting rather than an external transfer counterparty, so it must be excluded from counterparty degree counts (`FAN_IN`, `FAN_OUT`) while remaining visible in ledger volume telemetry.
9. **Internal Transfer Reciprocity:** Transactions do **not** reliably log both legs of internal transfers. `part_0001.parquet` contains `0` `ACCT_*` counterparties (`986,797` `CP_*` + `13,203` `BANK_INTEREST`). `part_0396.parquet` contains `38,686` `ACCT_*` counterparties, of which `385/500` sampled rows exist in `data/accounts.parquet` (rest off-extract/unresolved) and **`0/500` have a matching reciprocal mirror transaction inside `part_0396.parquet`**. Consequently, temporal proximity (`RAPID_INFLOW_OUTFLOW`) **cannot establish end-to-end funds flow or multi-hop pass-through proof**.
10. **Historical Coverage & Silent Reader Truncation:**
    - **Left Censoring:** Transaction records begin on `2020-07-01`. Accounts opened prior to `2020-07-01` (e.g., `ACCT_000002` opened `2019-08-05`, `ACCT_000004` opened `2017-11-25`, `ACCT_000005` opened `2019-01-03`) have incomplete pre-July-2020 history (`earliest_tx = 2020-07-01`), whereas post-2020 accounts (`ACCT_000000`, `ACCT_000003`, `ACCT_000007`) align with `account_opening_date`.
    - **Silent Truncation in Existing Reader:** `TransactionReader.get_account_transactions(limit=1000)` silently slices `df.iloc[-1000:]`. Across `15` sampled accounts in `part_0001`, `14` exceed `1,000` transactions (`2,429` to `7,358` transactions). Complete-history motif detection cannot reuse a silent 1,000-row cap.

---

## 3. Unresolved Questions & Detection Guardrails

1. **Timezone Assumption:** Raw strings omit timezone offsets; normalizing to naive-as-UTC aligns with `model_registry.json` (`2025-06-30T23:59:59Z`) but assumes consistent single-zone clock origin across batches.
2. **Negative `D` Semantics:** Why negative `D` rows (`delta = amount < 0`) decrease balance just like negative `C` rows instead of crediting back (`+abs(amount)`) reflects ledger convention in the underlying dataset; without `original_transaction_id` reversal links, all `amount < 0` postings are isolated as `NEGATIVE_POSTING_REVERSAL_ADJUSTMENT` and excluded from gross positive inflow/outflow transfer counts.
3. **Cross-Institution Visibility:** External `CP_*` endpoints (`~75%+` of counterparties) and off-extract `ACCT_*` IDs lack downstream transaction history, preventing network fund tracing.
