# MULE-X Data Dictionary & Field Catalog

**Snapshot Date:** 23 November 2026  
**Source Dataset:** RBIH NFPC Phase 2 Parquet Dataset  
**Verification Method:** Empirical Inspection (`scripts/audit_dataset.py`)

---

## 1. Entity Overview & Cardinalities

| Entity Name | Storage Path | Row Count | File Size | Primary Key | Foreign Keys / Joins |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Accounts** | `data/accounts.parquet` | 160,153 | 6.74 MB | `account_id` | `branch_code` $\to$ Branch |
| **Customers** | `data/customers.parquet` | 159,416 | 2.34 MB | `customer_id` | None |
| **Linkage** | `data/customer_account_linkage.parquet` | 160,153 | 1.77 MB | Composite | `customer_id` $\to$ Customers, `account_id` $\to$ Accounts |
| **Demographics** | `data/demographics.parquet` | 159,416 | 4.61 MB | `customer_id` | `customer_id` $\to$ Customers |
| **Accounts Additional**| `data/accounts-additional.parquet` | 160,153 | 0.94 MB | `account_id` | `account_id` $\to$ Accounts |
| **Branch** | `data/branch.parquet` | 9,000 | 0.25 MB | `branch_code` | None |
| **Product Details** | `data/product_details.parquet` | 159,416 | 2.89 MB | `customer_id` | `customer_id` $\to$ Customers |
| **Train Labels** | `data/train_labels.parquet` | 96,091 | 0.63 MB | `account_id` | `account_id` $\to$ Accounts |
| **Test Accounts** | `data/test_accounts.parquet` | 64,062 | 0.42 MB | `account_id` | `account_id` $\to$ Accounts |
| **Transactions** | `data/transactions/batch-*/` (396 files) | ~400M | 8.2 GB | `transaction_id`| `account_id` $\to$ Accounts, `counterparty_id` (External) |
| **Transactions Add.** | `data/transactions_additional/` (311 files)| ~400M | 8.4 GB | `transaction_id`| `transaction_id` $\to$ Transactions |

---

## 2. Table-by-Table Schema Specifications

### 2.1 Accounts (`accounts.parquet`)

| Column Name | Data Type | Null % | PII Level | Description & Constraints |
| :--- | :--- | :--- | :--- | :--- |
| `account_id` | String | 0.0% | Public ID | Unique account identifier (`ACCT_######`). Primary Key. |
| `account_status` | String | 0.0% | Internal | Current status: `active` or `frozen`. |
| `product_code` | Int64 | 0.0% | Internal | Bank internal product classification code. |
| `currency_code` | Int64 | 0.0% | Internal | Currency identifier (1 = INR). |
| `account_opening_date` | String/Date | 0.0% | Low | ISO opening date (`YYYY-MM-DD`). |
| `branch_code` | Int64 | 0.0% | Internal | Foreign key to `branch.parquet`. |
| `branch_pin` | Float64 | 9.68% | Low | PIN code of the opening branch. |
| `avg_balance` | Float64 | 5.91% | Financial | Average ledger balance (can be negative for overdraft). |
| `product_family` | String | 0.0% | Internal | Category: `S` (Savings), `K` (K-family), `O` (Overdraft). |
| `nomination_flag` | String | 0.0% | Low | `Y` if nominee registered, `N` otherwise. |
| `cheque_allowed` | String | 0.0% | Internal | `Y` if cheque facility permitted. |
| `cheque_availed` | String | 0.0% | Internal | `Y` if cheque book issued. |
| `num_chequebooks` | Int64 | 0.0% | Internal | Total cheque books issued to date. |
| `last_mobile_update_date`| String/Date | 84.87%| Sensitive | Date of most recent mobile update (key AML takeover indicator). |
| `kyc_compliant` | String | 0.0% | Internal | KYC status: `Y` or `N`. |
| `last_kyc_date` | String/Date | 0.0% | Internal | Date of last KYC verification. |
| `rural_branch` | String | 0.0% | Internal | `Y` if branch is in a rural district. |
| `monthly_avg_balance` | Float64 | 5.91% | Financial | Average balance over past 30 days. |
| `quarterly_avg_balance`| Float64 | 0.0% | Financial | Average balance over past quarter. |
| `daily_avg_balance` | Float64 | 0.0% | Financial | Daily average balance. |
| `freeze_date` | String/Date | 92.64%| Internal | Date account was frozen (null if never frozen). |
| `unfreeze_date` | String/Date | 97.69%| Internal | Date account was un-frozen (null if still frozen / never frozen).|

---

### 2.2 Customers (`customers.parquet`)

| Column Name | Data Type | Null % | PII Level | Description & Constraints |
| :--- | :--- | :--- | :--- | :--- |
| `customer_id` | String | 0.0% | Public ID | Unique customer identifier (`CUST_######`). Primary Key. |
| `date_of_birth` | String/Date | 0.0% | Sensitive | Date of birth. Masked in UI as derived customer age. |
| `relationship_start_date`| String/Date | 0.0%| Internal | Date customer established relationship with bank. |
| `pan_available` | String | 0.0% | Sensitive | `Y` if PAN card is on file. |
| `aadhaar_available` | String | 42.54%| Sensitive | `Y` if Aadhaar is linked. |
| `passport_available` | String | 0.0% | Sensitive | `Y` if Passport is on file. |
| `mobile_banking_flag` | String | 0.0% | Internal | `Y` if registered for mobile banking. |
| `internet_banking_flag`| String | 0.0% | Internal | `Y` if registered for internet banking. |
| `atm_card_flag` | String | 0.0% | Internal | `Y` if debit card issued. |
| `demat_flag` | String | 0.0% | Financial | `Y` if linked to demat trading account. |
| `credit_card_flag` | String | 0.0% | Financial | `Y` if customer holds credit card. |
| `fastag_flag` | String | 0.0% | Internal | `Y` if linked to toll FASTag. |
| `customer_pin` | Int64 | 0.0% | Sensitive | Residential address postal PIN code. |
| `permanent_pin` | Int64 | 0.0% | Sensitive | Permanent address postal PIN code. |

---

### 2.3 Customer-Account Linkage (`customer_account_linkage.parquet`)

| Column Name | Data Type | Null % | PII Level | Description & Constraints |
| :--- | :--- | :--- | :--- | :--- |
| `customer_id` | String | 0.0% | Public ID | Maps to `customers.parquet`. |
| `account_id` | String | 0.0% | Public ID | Maps to `accounts.parquet`. 160,153 unique pairs. |

---

### 2.4 Demographics (`demographics.parquet`) — **Requires Centralized PII Masking**

| Column Name | Data Type | Null % | PII Level | Masking Policy for MULE-X UI / API |
| :--- | :--- | :--- | :--- | :--- |
| `customer_id` | String | 0.0% | Public ID | Unmasked. |
| `name` | String | 0.0% | **Critical PII**| Masked to initial and asterisk (e.g. `R**** S****`). |
| `gender` | String | 0.0% | Low | Unmasked (`M`, `F`). |
| `address_last_update_date`| String | 0.0% | Low | Unmasked. |
| `address` | String | 0.0% | **Critical PII**| City/State preserved, street masked (`***, Jaipur, RJ`). |
| `phone_number` | String | 0.0% | **Critical PII**| Masked: `+91 ******1234`. |
| `passbook_last_update_date`| String | 30.04%| Low | Unmasked. |
| `joint_account_flag`| String | 0.0% | Low | Unmasked (`Y`, `N`). |
| `nri_flag` | String | 0.0% | Low | Unmasked (`Y`, `N`). |

---

### 2.5 Accounts Additional (`accounts-additional.parquet`)

| Column Name | Data Type | Null % | PII Level | Description & Constraints |
| :--- | :--- | :--- | :--- | :--- |
| `account_id` | String | 0.0% | Public ID | Foreign key to `accounts.parquet`. |
| `scheme_code` | String | 0.0% | Internal | Scheme: `PMJDY` (Jan Dhan), `APY`, `PMSBY`, `REGULAR`. |

---

### 2.6 Branch Metadata (`branch.parquet`)

| Column Name | Data Type | Null % | PII Level | Description & Constraints |
| :--- | :--- | :--- | :--- | :--- |
| `branch_code` | Int64 | 0.0% | Public ID | Primary Key (1 to 9000). |
| `branch_address` | String | 0.0% | Internal | Branch location address. |
| `branch_pin_code` | Int64 | 0.0% | Internal | Branch PIN code. |
| `branch_city` | String | 0.0% | Internal | City of branch. |
| `branch_state` | String | 0.0% | Internal | State code (e.g. `MH`, `DL`, `KA`). |
| `branch_employee_count` | Int64 | 0.0% | Internal | Headcount at branch. |
| `branch_turnover` | Float64 | 0.0% | Financial | Annual turnover volume. |
| `branch_asset_size` | Float64 | 0.0% | Financial | Total asset balance managed by branch. |
| `branch_type` | String | 0.0% | Internal | Classification: `urban`, `semi-urban`, `rural`. |

---

### 2.7 Product Details (`product_details.parquet`)

| Column Name | Data Type | Null % | PII Level | Description & Constraints |
| :--- | :--- | :--- | :--- | :--- |
| `customer_id` | String | 0.0% | Public ID | Maps to `customers.parquet`. |
| `loan_sum` | Float64 | 79.10% | Financial | Total outstanding loan balance. |
| `loan_count` | Int64 | 0.0% | Financial | Number of active loans. |
| `cc_sum` | Float64 | 83.92% | Financial | Credit card outstanding balance. |
| `cc_count` | Int64 | 0.0% | Financial | Total credit cards held. |
| `od_sum` | Float64 | 0.0% | Financial | Overdraft facility amount. |
| `od_count` | Int64 | 0.0% | Financial | Total overdraft lines. |
| `ka_sum` | Float64 | 0.0% | Financial | Balance in K-family accounts. |
| `ka_count` | Int64 | 0.0% | Financial | Count of K-family accounts. |
| `sa_sum` | Float64 | 0.0% | Financial | Total balance in savings accounts. |
| `sa_count` | Int64 | 0.0% | Financial | Total savings accounts held. |

---

### 2.8 Training Labels & Test Accounts

#### `train_labels.parquet` (Evaluation Data Only — Must NOT enter inference features)
* `account_id` (String): Training account identifier (96,091 rows).
* `is_mule` (Int64): Binary target (`1` = verified mule, `0` = legitimate account). 2,683 mules (2.79%).
* `mule_flag_date` (String): Date of mule flag (empty for non-mules).
* `alert_reason` (String): Alert category (14 distinct reasons). Empty for non-mules.
* `flagged_by_branch` (Float64): Branch code reporting the alert. Empty for non-mules.

#### `test_accounts.parquet` (Inference Accounts)
* `account_id` (String): 64,062 accounts requiring risk scoring and temporal interval proposals.

---

### 2.9 Transactions (`transactions/batch-*/part_*.parquet`)

| Column Name | Data Type | Description |
| :--- | :--- | :--- |
| `transaction_id` | String | Unique transaction record key. |
| `account_id` | String | Account initiating or receiving transaction. |
| `transaction_timestamp` | String/Timestamp | ISO timestamp (`2020-07-01` to `2025-07-12`). |
| `mcc_code` | Int64 | Merchant Category Code. |
| `channel` | String | Transaction channel (UPI, IMPS, NEFT, ATM, etc. 35 distinct channels). |
| `amount` | Float64 | Transaction value in INR. Negative values (0.4%) indicate reversals. |
| `txn_type` | String | `C` (Credit) or `D` (Debit). |
| `counterparty_id` | String | External party identifier (`CP_######`). **Independent namespace.** |

---

### 2.10 Transactions Additional (`transactions_additional/batch-*/part_*.parquet`)

| Column Name | Data Type | Description |
| :--- | :--- | :--- |
| `transaction_id` | String | Primary Key (joins 1:1 with transactions). |
| `mnemonic_code` | String | Transaction channel code. |
| `latitude` | Float64 | Geographic latitude of transaction terminal/source. |
| `longitude` | Float64 | Geographic longitude of transaction terminal/source. |
| `ip_address` | String | Source IP address (Must be masked in UI). |
| `balance_after_transaction`| Float64 | Running account ledger balance post-transaction. |
| `part_transaction_type` | String | `CI` (Customer Induced), `BI` (Bank Induced), `IP`, `IC`. |
| `atm_deposit_channel_code` | String | `CDM` (Cash Deposit Machine), `CRM`, or null. |
| `transaction_sub_type` | String | `CLT_CASH`, `LOAN`, `NORMAL`. |
