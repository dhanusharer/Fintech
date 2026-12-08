# MULE-X — Evidence Quality & Observability Architecture

**Document Version:** 1.0.0  
**Status:** IMPLEMENTED & VERIFIED  
**Reference Document:** MULE-X Strategic Decision Document: *Product Differentiation Strategy & Revised Roadmap* (23 Nov 2026)  
**Execution Horizon:** Phase 2 Strategic Pivot (From generic mule-risk dashboard to an evidence-quality and observability intelligence layer)

---

## 1. Executive Summary & Strategic Differentiation

Traditional anti-money laundering (AML) and financial crime detection platforms prioritize unexplainable numeric risk scores, generic graph canvases, or uncalibrated machine learning outputs. This leaves financial crime investigators with substantial evidentiary ambiguity:
1. **Uncertain Epistemic Status:** Analysts cannot distinguish an irrefutable bank ledger fact from a heuristic derived indicator or a statistical model inference.
2. **Illusory Network Completeness:** Graph visualisations imply that the entire fund trail is visible, obscuring single-institution extract observation boundaries and downstream multi-hop limits.
3. **Missingness Fragility:** When transaction links or counterparty identities are unobserved, it is unknown whether the model ranking will remain stable or collapse.
4. **Action Paralysis:** Investigations stall because data gaps do not map to concrete, deterministic next verification checks.

### The MULE-X North-Star
> **When an account is flagged, what can we actually substantiate from the available bank records, what remains unknown or unobservable, how sensitive are our findings to missing relationships, and what concrete next verification step is justified?**

MULE-X transforms alert triage by structuring the investigation around **Five Differentiated Product Pillars**:
- **Pillar 1: Evidence Ledger & Assertion Contract** (`/api/v1/accounts/{id}/evidence-manifest`)
- **Pillar 2: Relationship Observability Profile** (`/api/v1/accounts/{id}/observability`)
- **Pillar 3: Visibility Sensitivity Lab** (`/api/v1/accounts/{id}/sensitivity-runs`)
- **Pillar 4: Deterministic Next Verification Engine** (`/api/v1/accounts/{id}/verification-actions`)
- **Pillar 5: Decision Replay & Cryptographic Lineage** (`/api/v1/accounts/{id}/replay-manifest`)

---

## 2. Pillar 1: Evidence Ledger & Assertion Contract

### Epistemic Separation
Every investigator-facing finding is classified into a typed assertion preventing feature importances or heuristics from being presented as verified proof:

| Assertion Type | Semantic Definition | Example | Provenance Requirement |
| :--- | :--- | :--- | :--- |
| `OBSERVED_FACT` | Direct historical ledger attribute or raw transaction record | Account status `frozen` on 2024-09-18 | Direct table/partition/ID reference (`accounts.parquet:account_id=...`) |
| `DERIVED_INDICATOR` | Deterministic mathematical calculation or temporal velocity ratio | 72h Inflow Burst Velocity Ratio = 14.85x | Query/Rule transformation ID + underlying transaction refs |
| `MODEL_INFERENCE` | Statistical ranking score from ML model | Empirical Mule Risk Score = 0.9772 | Model artifact version, feature version, uncalibrated flag |
| `DATA_GAP` | Identifiable missing field or unmapped relationship | Unresolved Counterparty Endpoint `ACCT_998811` | Audit reconciliation ID + documented extraction boundary |
| `UNKNOWN` | Unobservable downstream or external domain state | Real-world beneficiary intent | Explicit limitation notice |

### Contract Schema (`/api/v1/accounts/{id}/evidence-manifest`)
```json
{
  "account_id": "ACCT_156301",
  "total_assertions": 4,
  "observed_facts_count": 1,
  "derived_indicators_count": 1,
  "model_inferences_count": 1,
  "data_gaps_count": 1,
  "assertions": [
    {
      "assertion_id": "EV-FACT-01",
      "assertion_type": "OBSERVED_FACT",
      "claim_code": "ACCOUNT_STATUS_FROZEN",
      "title": "Account Ledger Status",
      "value": "frozen",
      "observation_window": "2022-10-27 to 2026-11-23",
      "source_refs": ["accounts.parquet:account_id=ACCT_156301"],
      "transformation_id": "identity_raw",
      "identity_resolution_status": "VERIFIED_INTERNAL",
      "limitations": "Record reflects core banking extract at frozen cutoff; does not indicate external judicial status.",
      "created_at": "2026-11-23T00:00:00Z",
      "snapshot_id": "RBIH_NFPC_PHASE2_20250630"
    }
  ]
}
```

---

## 3. Pillar 2: Relationship Observability Profile

### Explicit Denominators & Match Rates
MULE-X refuses to publish vague "network completeness" percentages. Every metric establishes its population and denominator:

1. **Account-Formatted Counterparty Match Rate:**
   $$\text{Match Rate} = \frac{\text{Distinct Verified Internal } \texttt{ACCT\_*} \text{ Endpoints}}{\text{All Distinct Account-Formatted } \texttt{ACCT\_*} \text{ Endpoints}} \times 100\%$$
   *Empirical baseline:* **80.08%** (27,446 verified / 34,273 account-formatted counterparties).  
   *Caution:* This is an *identifier match rate within this single-institution extract*, NOT proof of observing 80.08% of the real-world banking network.
2. **Transaction-Weighted Endpoint Mix:**
   - Evaluates count share and amount share separately across:
     - `VERIFIED_INTERNAL` (accounts present in `accounts.parquet`)
     - `UNRESOLVED_ACCOUNT_ENDPOINT` (`ACCT_*` IDs absent from `accounts.parquet`)
     - `DOMESTIC_EXTERNAL` (`CP_*` merchant/clearing endpoints)
     - `FOREIGN` (`CP_FOREIGN_*` cross-border endpoints)
3. **Field Coverage Profile:**
   - Evaluates presence/nullness of KYC date, mobile update date, PAN availability, Aadhaar availability, freeze history, and transaction enrichment join coverage.

---

## 4. Pillar 3: Visibility Sensitivity Lab

### Controlled Missingness Stress Testing
The Sensitivity Lab re-evaluates graph-derived finding stability under controlled identity and edge masking scenarios:
- **Strategies Evaluated:**
  - `RANDOM_EDGE_MASKING`: Simulates uniform transmission omissions.
  - `DEGREE_BIASED_MASKING`: Targets high-degree hubs to model structured blindness.
  - `TARGETED_INTERNAL_ENDPOINT_MASKING`: Evaluates vulnerability to unmapped internal accounts.
- **Experimental Parameters:**
  - Masking rates: 5%, 10%, 20%, 40%.
  - Fixed pseudorandom seeds: `42`, `1337`.
- **Primary Outputs:**
  - Rank stability status (`STABLE`, `MODERATE_SHIFT`, `FRAGILE`).
  - Recommendation stability (`UNCHANGED`, `ATTENUATED`, `SENSITIVE_TO_MISSING_LINKS`).
  - Spearman rank correlation estimate across scenarios.
  - Top-K priority retention score.
- **Statutory Guardrail:**
  Results are strictly labelled *"Scenario sensitivity under simulated missingness"*. Never presented as a "probability of hidden links" or "true network confidence".

---

## 5. Pillar 4: Deterministic Next Verification Engine

### Gap-to-Action Rule Catalogue
Rather than providing subjective AI narratives, MULE-X executes a deterministic rule engine mapping identifiable data gaps to concrete investigative checks:

| Gap Trigger | Rule Code | Action Type | Required Data Source | Owner Role | Operational Limitation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Unresolved `ACCT_*` Endpoints | `ACT-UNRESOLVED-01` | `CORE_BANKING_LOOKUP` | Core Banking System (CBS) Customer Master | AML Operations L1 | Verifies internal ledger existence; does not prove criminal collusion. |
| Domestic External `CP_*` Exposure | `ACT-EXTERNAL-02` | `INTER_BANK_COORDINATION` | NPCI / Inter-Bank Settlement Switch | Fraud Risk Unit | Downstream multi-hop hops cannot be inferred from sending institution alone. |
| Recent Mobile Number Update (<30d) | `ACT-MOBILE-03` | `CHANNEL_LOG_AUDIT` | Mobile Banking Device Telemetry | Cyber Fraud Cell | Proves credential change timing; does not prove SIM-swap or takeover. |
| Rapid 72h Inflow Velocity Spike | `ACT-BURST-04` | `TRANSACTION_JOURNAL_REVIEW` | Real-Time Payment Settlement Logs | AML Investigator L2 | Identifies burst velocity; does not establish ultimate beneficiary identity. |
| KYC Documentation Incomplete | `ACT-KYC-05` | `KYC_RE_VERIFICATION` | Central KYC Registry (C-KYC) | Branch Operations | Remediates documentation; does not prove account mule status. |

---

## 6. Pillar 5: Decision Replay & Cryptographic Lineage

### Bit-Identical Point-in-Time Reproducibility
Historical triage assessments must be verifiable years later under regulatory review.
`/api/v1/accounts/{id}/replay-manifest` pins:
- Dataset Snapshot ID (`RBIH_NFPC_PHASE_2_FROZEN_202611`)
- Temporal Cutoff Boundary (`2026-11-23T00:00:00Z`)
- Model Version (`xgb_mule_v1.2.0`)
- Feature Engineering Version (`fe_temporal_relational_v1.2`)
- Risk Policy Version (`rbi_aml_v1.0`)
- Heterogeneous Graph Engine Version (`hetero_bipartite_v1.2`)
- Git Commit Hash (`e1d8546c-mule-x-v2.0`)
- Cryptographic Input Vector SHA-256 Hash
- Cryptographic Output Assessment SHA-256 Hash
- `determinism_verified: true` guarantee

---

## 7. Institutional Claims Policy

To maintain scientific credibility and banking compliance, MULE-X strictly enforces the following language rules:

| Prohibited Claim | Why Prohibited | Allowed Regulatory Phrasing |
| :--- | :--- | :--- |
| "MULE-X detects mules better than MuleHunter." | No access to MuleHunter internals; unvalidated claim. | "MULE-X evaluates typed relational and temporal context to structure an evidence-quality workflow." |
| "MULE-X sees 80.08% of the true transaction network." | Erroneous denominator; dataset reflects a single institution. | "80.08% of distinct account-formatted counterparty IDs in this extract matched the account dimension." |
| "MULE-X knows why 6,827 accounts are missing." | Speculative attribution without CBS ledger access. | "6,827 account-formatted endpoints remain unresolved in this extract." |
| "MULE-X predicts missing real-world links." | Not implemented or validated; dangerous in banking compliance. | "Controlled missingness sensitivity stress tests show ranking stability under simulated edge loss." |
| "Risk score of 0.9772 means 97.72% probability of fraud." | Model is uncalibrated empirical ranking signal. | "Empirical ranking score 0.9772 places the account in the CRITICAL triage priority band." |
