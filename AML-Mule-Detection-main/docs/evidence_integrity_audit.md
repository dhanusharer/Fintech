# MULE-X — Evidence Integrity & Provenance Audit

**Document Version:** 1.0.0  
**Date:** 23 November 2026  
**Auditor:** Principal ML Systems Architect & Financial Crime Research Engineer  
**Scope:** Forensic Traceability, Independent Mathematical Recomputation, and Zero-Leakage Audit of the Evidence Ledger  

---

## 1. Executive Summary & Epistemic Taxonomy

The **Evidence Ledger** enforces strict epistemic boundaries across all investigator-facing outputs. A critical failure of legacy AML systems is conflating heuristic signals or model feature attributions with factual evidence. In MULE-X, every assertion is bound to a typed contract:

| Epistemic Class | Definition | Verification Standard | Example from ACCT_156301 |
| :--- | :--- | :--- | :--- |
| `OBSERVED_FACT` | Direct historical ledger attribute or administrative action. | Exact file and primary key pointer (`accounts.parquet:account_id=...`). | Account status `frozen` on 2024-09-18. |
| `DERIVED_INDICATOR` | Deterministic mathematical calculation from raw postings. | Algorithm version + exact set of underlying transaction IDs. | Structuring cluster: 2 transactions in ₹45k–₹50k window. |
| `MODEL_INFERENCE` | Empirical ranking signal from GBDT ensemble. | Model artifact paths (`models/cb_models.pkl`, etc.) + `is_calibrated: false`. | Empirical score 0.9772 (CRITICAL priority band). |
| `DATA_GAP` | Unobservable attribute or unmapped internal endpoint. | Bounded extract discrepancy count + transaction pointers. | Unresolved `ACCT_*` counterparty endpoints. |
| `UNKNOWN` | Systemic visibility limit at the banking boundary. | Boundary sentinel version + explicit limitation notice. | Downstream fund flows on domestic external merchants (`CP_*`). |

---

## 2. Evidence Contract Schema Specification

Every evidence assertion implements the following verified schema:
```typescript
interface EvidenceAssertion {
  assertion_id: string;               // e.g. ASSERT-ACCT_156301-01
  account_id: string;                 // Target account identifier
  assertion_type: AssertionType;      // OBSERVED_FACT | DERIVED_INDICATOR | MODEL_INFERENCE | DATA_GAP | UNKNOWN
  claim_code: string;                 // Controlled versioned vocabulary code
  title: string;                      // Human-readable summary
  description: string;                // Detailed description
  value: any;                         // Machine-readable payload
  unit?: string | null;               // Measurement unit
  observation_window: string;         // Temporal window
  observation_cutoff: string;         // Fixed: "2025-06-30T23:59:59Z"
  source_dataset: string;             // "RBIH_NFPC_Phase2_Frozen"
  source_table: string;               // e.g. "accounts.parquet", "transactions"
  source_record_id: string;           // Exact key or transaction ID
  source_refs: string[];              // List of resolvable pointers
  transformation_id: string;          // e.g. "rule_structuring_v1.0.0"
  rule_version: string;               // "1.0.0"
  identity_resolution_status: string; // VERIFIED_INTERNAL | UNRESOLVED | EXTERNAL | FOREIGN | NOT_APPLICABLE
  limitations: string;                // Mandatory statement of what CANNOT be inferred
  created_at: string;                 // ISO-8601 UTC timestamp
  snapshot_id: string;                // "RBIH_NFPC_PHASE2_20250630"
}
```

---

## 3. Independent Forensic Verification (Account ACCT_156301)

An automated audit script (`tests/test_evidence_provenance.py`) executed independent recalculations against raw Parquet partitions:

### 3.1 Traceability Audit
- **Total Assertions Generated:** 6
- **Assertions with Resolvable Source References:** 6 (100.0%)
- **Descriptive String Placeholders:** **0** (Eliminated all pseudo-references like `transactions:inter_arrival_times`).
- **Physical Record Existence Check:** Every transaction ID cited in `source_refs` (e.g. `transactions:transaction_id=...`) was confirmed to physically exist in `data/transactions/` partitions.

### 3.2 Mathematical Recomputation of Derived Indicators
1. **Structuring Cluster (`DERIVED_STRUCTURING_CLUSTER`):**
   - Assertion Claim: 2 transactions in the ₹45,000–₹50,000 window.
   - Independent Extraction: Queried `amount.abs()` from raw transaction partition. Filter `(amount >= 45000.0) & (amount <= 50000.0)`.
   - Result: Exactly 2 transactions identified.
   - **Verdict:** **MATCH (100% BIT-ACCURATE)**.

2. **Dormancy Burst (`DERIVED_DORMANCY_BURST`):**
   - Assertion Claim: Inactivity gap $\ge 90$ days.
   - Independent Extraction: Computed $\Delta t$ between consecutive sorted transaction timestamps.
   - Result: Bracketing transaction IDs identified and validated.
   - **Verdict:** **MATCH (100% BIT-ACCURATE)**.

### 3.3 Leakage & Temporal Boundary Verification
- **Observation Cutoff:** Every assertion specifies `observation_cutoff: "2025-06-30T23:59:59Z"`.
- **Post-Cutoff Metadata Check:** 0 features or assertions ingest timestamps after 2025-06-30.
- **Training Label Quarantine:** Confirmed that `is_mule` or supervisory training targets are never present in assertion payloads or exposed to investigators.

---

## 4. Evidence Quality Profile

Rather than collapsing evidence dimensions into an arbitrary "investigation confidence score", MULE-X reports a multi-dimensional profile:

```json
{
  "source_traceability_rate": 100.0,
  "identifier_resolution_rate": 80.08,
  "temporal_coverage_span_days": 544,
  "required_fields_availability_pct": 100.0,
  "transformation_reproducible": true
}
```

- **Source Traceability Rate (100.0%):** Every displayed finding points to an identifiable record or audit boundary.
- **Identifier Resolution Rate (80.08%):** The exact match rate of account-formatted counterparty IDs against `accounts.parquet`.
- **Temporal Coverage Span (544 days):** The span of recorded transactions within this bank's extract.
- **Required Fields Availability (100.0%):** Core banking and KYC fields populated.
- **Transformation Reproducibility (True):** All derived indicators deterministically recomputed from immutable records.
