# MULE-X — Case Management & Audit Persistence Backend Requirements Specification

**Document Version:** 1.0.0  
**Status:** Architecture Proposal & Backend Capability Gap Assessment  
**Author:** Principal Frontend Architect & Financial Crime Systems Engineer  
**Scope:** Specification of required backend endpoints and persistent data store for institutional case workflow.

---

## 1. Executive Summary & Problem Statement

The current MULE-X backend (`v1.2.0`) is an analytical, read-only intelligence layer exposing GET endpoints over the frozen RBIH NFPC Phase 2 dataset (`/accounts`, `/evidence`, `/timeline`, `/network`, `/model-metrics`).

The UI/UX blueprint for investigative workflows calls for:
- Flagging accounts for elevated monitoring or SAR filing.
- Creating and attaching formal investigation notes.
- Updating case triage statuses (`NEW`, `UNDER_REVIEW`, `ESCALATED_FIU_IND`, `FALSE_POSITIVE`, `CLEARED`).
- Preserving an immutable, tamper-evident audit history of all analyst determinations.
- Assigning case ownership and tracking investigative SLAs.

### Fundamental Engineering Principle
**Local browser storage (`localStorage`, `sessionStorage`, or Zustand in-memory state) must NEVER be represented as an authoritative investigation case management system or compliance audit log.**

Browser-local storage is non-collaborative, transient, unauthenticated, trivially editable, and violates statutory financial crime audit standards (e.g., PMLA / RBI FIU-IND compliance guidelines). Until persistent backend endpoints and an authenticated database layer are implemented, all client-side note taking must be explicitly labelled in the UI as **"Local Draft / Unpersisted Demo"**.

---

## 2. Target REST API Contract for Case Management

To support multi-analyst, enterprise-grade financial crime investigation, the backend must be extended with a dedicated `/api/v1/cases` router.

### 2.1 Proposed Endpoints

| Method | Path | Summary | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/cases` | Create Case | Initiates an investigative case for an account |
| `GET` | `/api/v1/cases` | List Cases | Paginated list with filtering by status, priority, assignee |
| `GET` | `/api/v1/cases/{case_id}` | Get Case Detail | Retrieves full case record, account snapshot, and notes |
| `PATCH` | `/api/v1/cases/{case_id}` | Update Case | Transitions case status, updates priority or assignee |
| `POST` | `/api/v1/cases/{case_id}/notes` | Add Case Note | Appends an immutable, timestamped investigator note |
| `GET` | `/api/v1/cases/{case_id}/audit` | Case Audit Log | Retrieves full append-only audit event trail |

---

## 3. Data Models & Pydantic Schema Specifications

### 3.1 Case Status Enum & Valid Transitions

```python
from enum import Enum

class CaseStatus(str, Enum):
    NEW = "NEW"
    UNDER_REVIEW = "UNDER_REVIEW"
    ESCALATED_FIU_IND = "ESCALATED_FIU_IND"
    REGULATORY_FREEZE_REQUESTED = "REGULATORY_FREEZE_REQUESTED"
    FALSE_POSITIVE = "FALSE_POSITIVE"
    CLEARED = "CLEARED"
```

**State Transition Machine:**
- `NEW` → `UNDER_REVIEW`, `FALSE_POSITIVE`
- `UNDER_REVIEW` → `ESCALATED_FIU_IND`, `REGULATORY_FREEZE_REQUESTED`, `FALSE_POSITIVE`, `CLEARED`
- `ESCALATED_FIU_IND` → `REGULATORY_FREEZE_REQUESTED`, `CLEARED` (requires supervisor role)
- `FALSE_POSITIVE` / `CLEARED` → `UNDER_REVIEW` (requires formal reopening justification note)

### 3.2 Schemas

```python
from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime

class CaseCreateRequest(BaseModel):
    account_id: str = Field(..., regex=r"^ACCT_\d{6}$")
    initial_priority: str = Field("HIGH", regex=r"^(CRITICAL|HIGH|MEDIUM|LOW)$")
    assigned_to: Optional[str] = Field(None, description="Analyst user ID")
    initial_note: Optional[str] = Field(None, max_length=2000)

class CaseNote(BaseModel):
    note_id: str
    case_id: str
    author_id: str
    author_name: str
    author_role: str
    content: str
    created_at: datetime
    is_internal_only: bool = True

class AuditEvent(BaseModel):
    event_id: str
    case_id: str
    account_id: str
    operator_id: str
    event_type: str  # e.g., CASE_CREATED, STATUS_TRANSITION, NOTE_ADDED, PDF_EXPORTED
    previous_state: Optional[dict] = None
    new_state: Optional[dict] = None
    timestamp: datetime
    client_ip: Optional[str] = None
```

---

## 4. Security, Identity & Storage Requirements

1. **Authentication & Identity Propagation:**
   - Every case mutation must extract the authenticated identity (`analyst_id`, `role`, `department`) from a verified JWT / API token (`request.state.user`).
   - Anonymous case creation or status transition is strictly prohibited.
2. **Immutable Audit Trail:**
   - Case notes and audit log events must be strictly **append-only**.
   - No `DELETE` or `PUT` endpoints permitted on audit events or historical notes.
3. **Database Architecture:**
   - Relational store (PostgreSQL or SQLite with WAL mode for local/edge deployment).
   - Foreign key integrity linking `cases.account_id` to `accounts.account_id`.
   - Indexing on `case_status`, `assigned_to`, and `created_at`.

---

## 5. UI Integration Strategy (Milestone Gating)

1. **Phase 2.1 (Current Scope):**
   - Provide a functional mock draft view in the dossier with an unambiguous warning:  
     `"Notice: Local Prototype Draft. Backend persistent case management (/api/v1/cases) is not yet active."`
   - In-memory/localStorage stores are treated as temporary session scratchpads.
2. **Phase 2.2 / Phase 3 (Persistent Milestone):**
   - Connect UI directly to `/api/v1/cases` once the backend storage migration is completed.
