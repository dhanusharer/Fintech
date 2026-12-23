# MULE-X — Final Demonstration Walkthrough & Presenter Guide

**Audience:** Regulatory Observers, Financial Crime Investigators, ML System Auditors, Technical Evaluators  
**Dataset Scope:** RBIH NFPC Phase 2 Challenge Dataset (Synthetically Augmented / 160,153 Accounts)  
**Platform Version:** MULE-X Intelligence Workbench v1.2.0 (React 19 / FastAPI Backend)  
**Demo Duration:** 15–20 minutes

---

## Pre-Flight Checklist Before Presenting

1. Ensure FastAPI backend is active on `http://127.0.0.1:8000`:
   ```powershell
   & "C:\Users\DHANUSH A G\AppData\Local\Programs\Python\Python311\python.exe" run_server.py
   ```
2. Ensure Vite frontend dev server is active on `http://127.0.0.1:5173`:
   ```powershell
   cd frontend; npm run dev -- --host 127.0.0.1 --port 5173
   ```
3. Open Google Chrome in full-screen (1920x1080 or 1440x900) at `http://127.0.0.1:5173`.
4. Ensure test screenshots in `frontend/screenshots/` are available for offline reference.

---

## Demonstration Script & Step-by-Step Flow

```mermaid
flowchart LR
    A["1. Dashboard<br/>(Macro Scale)"] --> B["2. Triage Queue<br/>(Risk Filtering)"]
    B --> C["3. Account Dossier<br/>(ACCT_156301)"]
    C --> D["4. Five Strategic Pillars<br/>(Evidence & Graph)"]
    D --> E["5. Masked Exports<br/>(PDF & CSV)"]
    E --> F["6. Pilot Accounts<br/>(006862 & 073424)"]
    F --> G["7. Model Observatory<br/>(Frozen Claims & Limits)"]
    G --> H["8. Case Management<br/>(Gated Architecture)"]
```

---

### Step 1: Executive Dashboard (Macro Surveillance)

- **URL:** `http://127.0.0.1:5173/dashboard`
- **Screenshot Reference:** `01_dashboard.png`
- **Actions:**
  1. Point out the top header: **RBIH NFPC Phase 2 Challenge Dataset** serving badge with green "System Ready" status indicator.
  2. Highlight the 4 KPI cards:
     - **Serving Dataset Scale:** `160,153` indexed accounts.
     - **Critical Risk Queue:** Accounts exceeding `0.8500` threshold requiring mandatory EDD review.
     - **High Risk Queue:** Accounts between `0.6500` and `0.8500`.
     - **Calibrated Ensemble Model:** `v7_GBDT_Ensemble` (128 leakage-free features).
  3. Draw attention to the amber **Research & Demonstration Prototype Notice**:
     > *"This platform is an evidence-first investigative decision-support tool evaluated on the RBIH NFPC Phase 2 challenge dataset. Model risk scores and indicators are investigative ranking metrics; independent external AML practitioner validation is currently pending."*
- **Presenter Talking Point:**
  > *"Welcome to MULE-X. Rather than treating mule detection as a black-box probability score, MULE-X is built around the principle of Evidence-First Investigation. Every high-risk score must be supported by an immutable audit trail of observed facts, relationship observability boundaries, and deterministic verification actions."*

---

### Step 2: Triage Queue & Multi-Tier Filtering

- **URL:** `http://127.0.0.1:5173/triage`
- **Screenshot Reference:** `02_triage_queue.png`
- **Actions:**
  1. Click on **Investigation Queue** in the top navigation bar.
  2. Demonstrate tier filtering: click **CRITICAL**, **HIGH**, **MEDIUM**, and **LOW** pills.
  3. Enter `ACCT_156301` into the search box: `Filter by Account ID or Customer Name...`.
  4. Note instant client-side debouncing and table filtering.
  5. Click on the row for `ACCT_156301`.
- **Presenter Talking Point:**
  > *"Investigators handle hundreds of alerts daily. Our triage queue prioritizes accounts using an empirical ensemble model that pools predictions across 5 stratified folds. Notice how entering an account ID immediately narrows down the queue with zero latency."*

---

### Step 3: Account Dossier Overview (`ACCT_156301`)

- **URL:** `http://127.0.0.1:5173/accounts/ACCT_156301`
- **Screenshot Reference:** `03_dossier_overview.png`
- **Actions:**
  1. Examine the account header banner:
     - Account ID: `ACCT_156301` (with 1-click clipboard copy).
     - Badge: `CRITICAL RISK` (Red glowing badge).
     - Account Status: `FROZEN`.
     - Model Score: `0.9653 / 1.0000`.
     - Calibration Info: `Empirical Score (power(0.85)_oof)`.
     - Features: `v4_132_features` / Serving snapshot.
  2. Point out the **Evidentiary Governance Principle**:
     > *"Risk scores are investigative ranking signals and do not establish that an account is fraudulent. Formal regulatory actions require verified transaction and identity corroboration."*
- **Presenter Talking Point:**
  > *"ACCT_156301 is our primary retail mule pilot account. It represents a classic funnel mule: a low-activity Jan Dhan (PMJDY) account that suddenly experienced an explosive burst of counterparty velocity."*

---

### Step 4: Exploring the Five Strategic Differentiation Pillars

#### Pillar 1: Evidence Ledger & Lineage Trail
- **Action:** Click the **Evidence Ledger** tab (Badge: `7`).
- **Screenshot Reference:** `04_dossier_evidence_ledger.png`
- **Talking Points:**
  - Shows 7 typed assertions partitioned into **Observed Facts** (e.g., turnover velocity, burst count, cash ratio) and **Inferred Assessments**.
  - Every assertion lists its transformation ID, observation window (`2022-10-27` to `2025-06-30`), and data source reference.
  - Explain: *"We do not present assertions without establishing source provenance and observation windows."*

#### Pillar 2: Relationship Observability Profile
- **Action:** Click the **Observability Profile** tab (Badge: `100%`).
- **Screenshot Reference:** `05_dossier_observability.png`
- **Talking Points:**
  - Highlights visibility boundaries: 100% of internal accounts resolved vs. external counterparty endpoints.
  - Explains single-institution network blindspots: transactions transferring outside the institution cannot be tracked without multi-bank consortium rails.

#### Pillar 3: Visibility Sensitivity Lab
- **Action:** Click the **Sensitivity Lab** tab (Badge: `40`).
- **Screenshot Reference:** `07_dossier_sensitivity.png`
- **Talking Points:**
  - Evaluates graph-derived finding stability under controlled edge masking (5%, 10%, 20%, 40% masking at fixed seeds 42 and 1337).
  - Demonstrates that serving model inference is decoupled from graph visualization (Model Score Invariant).
  - Highlights overall robustness: `HIGHLY ROBUST` with Spearman rank correlation estimate of `0.98`.

#### Pillar 4: Deterministic Next Verification Engine
- **Action:** Click the **Next Verification** tab (Badge: `4`).
- **Screenshot Reference:** `06_dossier_verification.png`
- **Talking Points:**
  - Rule-based deterministic recommendations to close evidence gaps (e.g., "Request Off-Us Bank Statement", "Perform Immediate In-Person KYC Re-Verification").
  - Explicitly non-probabilistic: evaluated deterministically via auditable Python rules.

#### Pillar 5: Decision Replay & Cryptographic Lineage
- **Action:** Click the **Decision Replay Manifest** button in the top action bar.
- **Screenshot Reference:** `12_replay_manifest_modal.png`
- **Talking Points:**
  - Displays SHA-256 hashes for canonical input features and canonical assessment outputs.
  - Guarantees bit-identical replay determinism under identical code commits.
  - Close the modal by clicking `Close Manifest`.

---

### Step 5: Timeline, Cytoscape Network & Feature Attribution

1. **Activity Timeline (Tab 5):**
   - Click **Activity Timeline**. Shows 368 chronological transaction buckets, total turnover volume of ₹3.14 Cr, and debit/credit burst velocity windows (`08_dossier_timeline.png`).
2. **Counterparty Network (Tab 6):**
   - Click **Counterparty Network**. Interactive Cytoscape canvas renders 31 nodes and 30 edges (`09_dossier_network.png`).
   - Explain the 31-node provenance: 1 seed node + top 30 counterparties bounded by `max_counterparties=30`.
3. **Feature Attribution (Tab 7):**
   - Click **Feature Attribution**. Shows top factors driving the score: `velocity_burst_score`, `scheme_pmjdy`, and `counterparty_dispersion` (`10_dossier_attribution.png`).
   - Emphasize: **Notice that `account_previously_frozen` is completely absent.** All 128 features are strictly pre-cutoff compliant.

---

### Step 6: Case Notes & Local Working Drafts Gating

- **Action:** Click **Case Notes & Audit** (Tab 8).
- **Screenshot Reference:** `11_dossier_case_notes.png`
- **Actions:**
  1. Show the prominent blue banner: **Client Draft Only**.
  2. Type a note in the text area: *"Pilot review completed. High burst turnover on PMJDY account. Recommending STR filing."*
  3. Click **Save Local Draft**. Note the green "Draft Saved" confirmation.
  4. Explain the compliance boundary: Working notes are stored locally in browser session storage. Statutory filing under PMLA 2002 requires backend case persistence.

---

### Step 7: Masked PDF & CSV Export Verification

- **Action:** Click **Export CSV Evidence** and **Export PDF Dossier**.
- **Talking Points:**
  - PDF: Generates an official investigative dossier with masked PII, indicator threshold comparisons, and regulatory disclaimers.
  - CSV: Exports evidence assertions with automatic formula injection defense (values starting with `=`, `+`, `-`, `@` are safely prefixed with a single quote).

---

### Step 8: Additional Pilot Accounts

1. **Commercial Entity Mule (`ACCT_006862`):**
   - Navigate to `http://127.0.0.1:5173/accounts/ACCT_006862`.
   - Score: `0.9832`. Demonstrates commercial mule pattern with 69 transactions totaling ₹67.26 Lakhs (`13_dossier_acct_006862.png`).
2. **Unresolved External Endpoints (`ACCT_073424`):**
   - Navigate to `http://127.0.0.1:5173/accounts/ACCT_073424`.
   - Score: `0.9832`. Demonstrates external off-us counterparty concentration totaling ₹1.17 Cr (`14_dossier_acct_073424.png`).

---

### Step 9: Model Observatory & Scientific Governance Freeze

- **URL:** `http://127.0.0.1:5173/observatory`
- **Screenshot Reference:** `15_model_observatory.png`
- **Talking Points:**
  - Displays frozen model claims:
    - **ROC-AUC:** `0.95078` (5-Fold Stratified Pooled OOF).
    - **Average Precision (PR-AUC):** `0.74630` (Mean CV: `0.74112 ± 0.04485`).
    - **F1 Score:** `0.79628` at decision threshold `0.46`.
    - **Engineered Features:** `128` (Leakage-Free).
  - Points to the amber banner: **G0 Scientific Audit Governance Boundaries & Frozen Claims**, emphasizing the absence of an untouched holdout and pending double-blind AML officer review.

---

### Step 10: Case Management Gating & 404 Error State

1. **Case Management Route (`/cases`):**
   - Click **Case Drafts** in the top navigation bar (`16_case_drafts_gated.png`).
   - Explains the architectural boundary: backend persistence (`/api/v1/cases`) is scheduled for Milestone M3.0.
2. **Controlled 404 Error State:**
   - Navigate to `http://127.0.0.1:5173/accounts/NON_EXISTENT_999999` (`17_error_404_state.png`).
   - Shows controlled error recovery: displays friendly error card with a 1-click button to return to the Triage Queue.

---

## Anticipated Evaluator Questions & Authoritative Answers

**Q1: Why do all three pilot accounts display 31 nodes and 30 edges in Cytoscape?**  
*Answer:* The backend API (`/accounts/{id}/network`) applies a standard performance bounding parameter `max_counterparties=30` to prevent browser canvas freeze on high-turnover accounts. The graph consists of 1 subject seed node plus up to 30 top counterparties. Accounts with fewer counterparties (e.g., `ACCT_062962` with 6 counterparties) render exactly 7 nodes and 6 edges. Furthermore, counterparty IDs across all three pilot accounts are 100% distinct.

**Q2: How do you guarantee no post-flag freeze leakage remains?**  
*Answer:* During our forensic audit, four post-flag freeze features were permanently purged from the 128-feature model matrix. In addition, an investigator-facing rule in `src/services/triage.py` that surfaced `account_previously_frozen` based on `status == "frozen"` was eliminated. Every model input and attribution factor is now strictly point-in-time compliant.

**Q3: Is MULE-X ready for live production core banking deployment?**  
*Answer:* No. As explicitly disclosed in our governance notices, MULE-X is currently an investigative pilot prototype evaluated on the RBIH NFPC Phase 2 challenge dataset. Live deployment requires core banking API connectors, HSM-backed key management, and double-blind institutional AML officer review.
