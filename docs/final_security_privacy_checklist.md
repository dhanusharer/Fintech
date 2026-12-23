# MULE-X — Final Security & Privacy Audit Checklist

**Compliance Frameworks Evaluated:**  
- Prevention of Money Laundering Act (PMLA), 2002  
- RBI Master Direction – Know Your Customer (KYC) Direction, 2016 (Updated 2024)  
- Reserve Bank of India (RBI) Cyber Security Framework for Banks  
- OWASP Top 10 & CWE-1236 (Improper Neutralization of Formula Elements in CSV)  
- Digital Personal Data Protection (DPDP) Act, 2023 Principles

---

## 1. Security & Privacy Control Evaluation Matrix

| Category | Security Control Description | Implementation Mechanism | Verification Method | Status |
| :--- | :--- | :--- | :--- | :---: |
| **PII Protection** | Redaction of National Identifiers (Aadhaar, PAN, Passport) | Identifiers are never sent to client; replaced with internal synthetic keys | Automated Playwright inspection of CSV/PDF payload | **PASS** |
| **PII Protection** | Masking of Customer Full Names & Contact Information | Displayed as `A**** S****` and phone numbers as `******1234` | Regex verification in `frontend/src/tests/export.test.ts` | **PASS** |
| **Data Injection** | CSV Formula Injection Neutralization (CWE-1236) | Prefix values starting with `=`, `+`, `-`, `@`, `\t`, `\r` with single quote (`'`) | Automated injection unit test with malicious DDE commands | **PASS** |
| **Input Validation** | Strict Schema Validation on All REST Endpoints | FastAPI Pydantic v2 schemas with bound checks and sanitization | Backend pytest suite (`tests/test_api_*.py`) | **PASS** |
| **Audit Integrity** | Bit-Identical Decision Replay Determinism | Cryptographic SHA-256 hash manifests over canonical inputs and outputs | Endpoint `/accounts/{id}/replay-manifest` audit | **PASS** |
| **Audit Lineage** | Immutable Model & Feature Snapshot Versioning | Pinned registry `v2.2` and frozen Parquet dataset snapshots | Model registry verification script | **PASS** |
| **Client Segregation**| Client-Side Working Drafts Segregation | Local storage explicitly labeled as non-statutory drafts | UI banner audit & Playwright Step 11 assertion | **PASS** |
| **Access Control** | Controlled 404 & Non-Disclosure of Underlying Storage | Safe JSON error envelopes with zero stack traces in production | Playwright Step 18 non-existent account test | **PASS** |

---

## 2. In-Depth Technical Analysis of Critical Controls

### 2.1 CSV Formula Injection Defense (CWE-1236)
Spreadsheet applications (such as Microsoft Excel, LibreOffice Calc, and Google Sheets) automatically execute formulas when cell values begin with certain special characters. If an attacker injects a malicious formula into customer notes or counterparty IDs, opening the exported CSV can trigger Remote Code Execution (RCE) via Dynamic Data Exchange (DDE).

#### Defense Implementation in `frontend/src/utils/exportCsv.ts`:
```typescript
function sanitizeCSVField(val: unknown): string {
  if (val === null || val === undefined) return '';
  let str = String(val).trim();
  
  // CWE-1236 Defense: Neutralize formula prefixes
  if (/^[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }
  
  // RFC-4180 Escaping
  if (str.includes(',') || str.includes('"') || str.includes('\n') || str.includes("'")) {
    str = `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}
```

#### Test Verification:
Unit test `frontend/src/tests/export.test.ts` verifies:
```typescript
const maliciousAssertions = [
  { claim_code: '=cmd|"/c calc"!A0', title: '+2+5+cmd', description: '-@SUM(1+1)*cmd', value: '@malicious_payload' }
];
const csv = buildEvidenceCSVString(mockDossier, mockRisk, maliciousAssertions);
expect(csv).toContain("\"'=cmd|\"\"/c calc\"\"!A0\"");
expect(csv).toContain("\"'+2+5+cmd\"");
expect(csv).toContain("\"'-@SUM(1+1)*cmd\"");
expect(csv).toContain("\"'@malicious_payload\"");
```
**Result: PASS.** All formula execution vectors are neutralized before client download.

---

### 2.2 PII Protection & Data Minimization
Under Section 8 of the Prevention of Money Laundering Act and Section 4 of the DPDP Act 2023, personal data shared across investigative tiers must adhere to data minimization principles.

1. **Identity Anonymization:**
   - Raw identity numbers (Aadhaar, PAN, Driving Licenses) are never exposed via the REST API.
   - The serving Parquet dataset (`data/serving/account_predictions.parquet`) contains only synthetic account identifiers (`ACCT_xxxxxx`) and masked customer names (`A**** S****`).
2. **Masked PDF Export:**
   - In `frontend/src/utils/exportPdf.ts`, customer names and identifiers are rendered using masked strings.
   - Disclaimers on generated PDFs state: *"RESEARCH PROTOTYPE DOSSIER — RBIH NFPC PHASE 2 CHALLENGE DATASET. PII Masked in accordance with statutory guidelines."*

---

### 2.3 Cryptographic Lineage & Decision Replay (Pillar 5)
To support legal evidentiary admissibility before judicial bodies and supervisory authorities (such as the Financial Intelligence Unit - India / FIU-IND), MULE-X implements SHA-256 cryptographic lineage tracking:

1. **Input Features Hash:**
   - Evaluated over the canonical JSON serialization of the 128 pre-cutoff feature values.
2. **Output Assessment Hash:**
   - Evaluated over the decision score, risk tier, top attribution factors, and policy recommendation.
3. **Reproducibility Guarantee:**
   - When fed the identical input feature vector, the frozen model artifact guarantees bit-identical output scores ($< 10^{-7}$ variance across platform runs).

---

### 2.4 Case Management & Persistence Boundaries
1. **Current State (M2.8):**
   - Investigator notes and preliminary hypotheses are persisted in browser `localStorage`.
   - The UI explicitly prevents investigators from confusing local drafts with formal STR filings.
2. **Target State (M3.0):**
   - Formal migration to a dedicated `/api/v1/cases` endpoint backed by PostgreSQL/CockroachDB with append-only write-ahead audit logs and hardware security module (HSM) signing.

---

## 3. Residual Security Findings & Recommendations

| Finding ID | Severity | Description | Recommended Mitigation |
| :--- | :---: | :--- | :--- |
| **SEC-01** | Low | CORS headers currently permit `*` in development mode for localhost port flexibility. | Restrict `allow_origins` to institutional intranet domain in production deployment. |
| **SEC-02** | Low | Browser `localStorage` notes are cleared upon browser cache eviction. | Advise investigators to export PDF/CSV for permanent case recordkeeping until M3.0 backend persistence is deployed. |
| **SEC-03** | Info | Cytoscape graph canvas visualizes in-memory transaction relationships. | Ensure workstation monitors in public triage areas have privacy screens fitted. |

**Audit Status: COMPLIANT WITH PILOT SPECIFICATIONS.**
