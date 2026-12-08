# MULE-X — Final Known Limitations & Epistemic Boundaries

**Document Purpose:** Mandatory Institutional Transparency & Regulatory Governance Disclosures  
**Evaluation Standard:** G0 Scientific Audit Closeout & M2.8 Investigator Pilot  
**Date:** November 24, 2026  
**Auditor:** Model Governance & Financial Crime Research Reviewer

---

## 1. Executive Statement of Epistemic Limits

Machine learning models and graph intelligence engines deployed in financial crime detection operate under severe epistemic constraints. High model scores indicate statistical divergence from baseline customer behavior; **they do not establish legal proof of criminality**. 

Formal regulatory actions (such as Suspicious Transaction Reports under Section 12 of PMLA 2002 or debit freezing under Section 102 of CrPC / Section 106 of BNSS) require corroborative evidence, verified transaction receipts, and human officer review.

The following disclosures document the known boundaries, assumptions, and limitations of MULE-X as of Milestone M2.8.

---

## 2. Methodology & Model Validation Limitations (G0 Closeout)

### Limitation 1: Absence of a Genuinely Untouched Labeled Holdout (G0 PARTIAL)
- **Observed Condition:** All reported model performance benchmarks (AUC-ROC: `0.95078`, Average Precision: `0.74630`, F1: `0.79628`) are derived from **customer-grouped 5-fold cross-validation out-of-fold (OOF)** predictions across 96,091 labeled accounts in the RBIH NFPC Phase 2 challenge dataset.
- **Epistemic Limit:** Cross-validation pooled OOF is an *internal validation protocol*, not an independent external holdout. While customer grouping strictly prevents cross-fold leakage of multi-account entities, real-world temporal shift and concept drift cannot be fully measured without a forward-looking test dataset collected after July 2025.
- **Mitigation / Guidance:** Evaluators and stakeholders must cite these figures as *internal cross-validation benchmarks*, not untouched holdout generalization truths.

### Limitation 2: External AML Practitioner Validation Pending (G0 PARTIAL)
- **Observed Condition:** Strategic Pillar 4 (Deterministic Next Verification Engine) generates gap-resolution steps based on deterministic rule logic implemented in Python (`src/services/verification.py`).
- **Epistemic Limit:** While the verification rules correctly reflect institutional AML typologies (e.g., triggering in-person KYC re-verification on rapid turnover PMJDY accounts), they have not yet been evaluated in a double-blind field trial by certified Anti-Money Laundering Specialists (CAMS) or active bank compliance officers.
- **Mitigation / Guidance:** Verification recommendations must be treated as decision-support suggestions, not mandatory regulatory directives.

### Limitation 3: Population-Weighted Sensitivity Estimates
- **Observed Condition:** The Visibility Sensitivity Lab (Pillar 3) measures graph stability across 40 controlled missingness scenarios (5%, 10%, 20%, 40% masking at fixed seeds 42 and 1337).
- **Epistemic Limit:** Simulated edge and identity masking represents a *controlled stress test*, not an empirical distribution of real-world hidden banking links. A model that is invariant to edge masking at 20% demonstrates that its scoring is decoupled from Cytoscape runtime subgraphs; it does not guarantee that unobserved real-world transactions would not alter suspicion levels.

---

## 3. Data Engineering & Network Visibility Boundaries

### Limitation 4: Single-Institution Network Blindspot
- **Observed Condition:** In the RBIH NFPC Phase 2 dataset, transactional relationships are observed primarily from the vantage point of the reporting institution.
- **Epistemic Limit:** Transactions transferring to external banks (off-us counterparties) terminate at the boundary of the institution. Without centralized multi-bank account-to-account (A2A) graph sharing or privacy-preserving federated intelligence, mule rings operating across multiple banks cannot be fully reconstructed.
- **Mitigation / Guidance:** The Observability Profile (Pillar 2) explicitly flags off-us counterparties as `UNRESOLVED_EXTERNAL` endpoints to alert investigators to external blindspots.

### Limitation 5: Bounded Graph Rendering (30 Counterparty Limit)
- **Observed Condition:** The Cytoscape network view defaults to `max_counterparties=30`. High-velocity accounts with hundreds of counterparties render only their top 30 counterparties (resulting in 31 nodes and 30 edges).
- **Epistemic Limit:** While this bounds DOM complexity and prevents browser canvas freezes, investigators must consult the **Activity Timeline** and **Evidence Ledger** to inspect the full counterparty volume distribution.

---

## 4. Software Architecture & Persistence Boundaries

### Limitation 6: Client-Side Working Drafts (Pending M3.0 Backend Persistence)
- **Observed Condition:** Analyst notes created in the "Case Notes & Audit" tab are persisted in browser `localStorage`.
- **Epistemic Limit:** `localStorage` is vulnerable to browser cache eviction and does not constitute an immutable, tamper-evident audit trail required for regulatory filing.
- **Mitigation / Guidance:** Milestone M3.0 will introduce `/api/v1/cases` backed by a dedicated audit database with append-only write-ahead logs and digital signatures. Investigators must export PDF/CSV dossiers for permanent recordkeeping.

### Limitation 7: Synthetic Dataset Augmentation
- **Observed Condition:** The underlying challenge dataset provided by RBIH NFPC Phase 2 contains synthetically augmented and anonymized account and transaction structures.
- **Epistemic Limit:** Characteristics such as customer names, mobile numbers, branch codes, and demographic attributes are synthetic. Behavioral anomalies and burst patterns reflect the challenge dataset generator's assumptions and may differ in subtle ways from live production core banking telemetry.

---

## 5. Summary Boundary Disclosure Table

| Domain | Boundary / Limitation | Epistemic Risk | Recommended Practice |
| :--- | :--- | :--- | :--- |
| **Model Scoring** | Internal 5-fold CV (AUC: 0.9508, AP: 0.7463) | Cannot claim external temporal generalization | Disclose as internal cross-validation benchmarks |
| **AML Review** | Deterministic verification engine | Lacks double-blind bank officer sign-off | Treat next actions as investigative guidance |
| **Graph Intelligence** | Single-institution boundary | Cannot trace funds beyond off-us endpoints | Use Observability Profile to identify external gaps |
| **Graph UI** | 30-counterparty visual cap | Visual canvas truncates high-degree nodes | Cross-reference with tabular Activity Timeline |
| **Case Storage** | Browser `localStorage` working drafts | Risk of client cache loss; non-statutory | Export official PDF/CSV dossiers for case files |
| **Dataset** | RBIH NFPC Phase 2 synthetic challenge | Synthetic artifacts differ from live core banking | Conduct pilot validation before production deployment |

---

**Approved for Institutional Distribution Alongside M2.8 Demonstration Pack.**
