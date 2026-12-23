# MULE-X Phase 2.1 — UI/UX Design System & Product Specification

**Document Version:** 2.1.0  
**Target Audience:** AML Investigators, Fraud Analysts, Financial Crime Compliance Officers  
**Design Direction:** Institutional Financial Intelligence Terminal (Palantir Foundry / Bloomberg Aesthetic)

---

## 1. Visual Hierarchy & Design System

### 1.1 Color Palette & Theme Tokens

The design strictly employs high-contrast, non-glare slate/navy backgrounds with functional semantics:

| Token Name | Dark Value | Light Value | Semantic Application |
| :--- | :--- | :--- | :--- |
| **Canvas Background** | `#080C14` | `#F8FAFC` | Primary viewport background |
| **Surface Panel** | `#0F172A` | `#FFFFFF` | Glass panels, cards, data containers |
| **Surface Raised** | `#1E293B` | `#F1F5F9` | Hover states, table headers, active buttons |
| **Border Neutral** | `rgba(255,255,255,0.08)` | `#E2E8F0` | Structural dividers, card borders |
| **Text Primary** | `#FFFFFF` | `#0F172A` | Account identifiers, main figures |
| **Text Secondary** | `#94A3B8` | `#475569` | Metric labels, secondary timestamps |
| **Brand Accent** | `#38BDF8` (Sky) | `#0284C7` | Active navigation, selected nodes, links |

### 1.2 Risk Tier Palette (Color + Symbolism)
To ensure accessibility, risk status is **never conveyed by color alone**. Each tier is paired with a distinct icon and text label:

| Risk Tier | Accent Hex | Tailwind Classes | Icon / Symbol | Policy Meaning |
| :--- | :---: | :--- | :---: | :--- |
| **CRITICAL** | `#EF4444` | `bg-red-500/10 text-red-400 border-red-500/30` | 🔴 `AlertOctagon` | Score ≥ 0.85; Immediate freeze review |
| **HIGH** | `#F97316` | `bg-orange-500/10 text-orange-400 border-orange-500/30` | 🟠 `AlertTriangle` | 0.65 ≤ Score < 0.85; Priority investigation |
| **MEDIUM** | `#EAB308` | `bg-amber-500/10 text-amber-400 border-amber-500/30` | 🟡 `AlertCircle` | 0.40 ≤ Score < 0.65; Enhanced due diligence |
| **LOW** | `#10B981` | `bg-emerald-500/10 text-emerald-400 border-emerald-500/30` | 🟢 `ShieldCheck` | Score < 0.40; Standard monitoring |

### 1.3 Typography
- **Prose & Interface:** `Inter, -apple-system, BlinkMacSystemFont, sans-serif`
- **Numerical & Ledger Data:** `JetBrains Mono, monospace` (Tabular figures enabled for zero layout shift during real-time sorting)

---

## 2. Information Architecture & Navigation

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ MULE-X [PROD v1.2]  |  Dashboard   Investigation Queue   Observatory   Case Drafts    │
│ System Ready (160,153 Indexed)                     [ Search Account ID ]  [ Theme ☀️/🌙 ]│
└────────────────────────────────────────────────────────────────────────────────────────┘
```

Persistent Global Topbar:
1. **Brand Identity:** MULE-X institutional logo and environment indicator (`RBIH NFPC Phase 2 Dataset`).
2. **Primary Navigation Links:**
   - `/dashboard` — Investigation Overview & Queue Health
   - `/triage` — High-Throughput Account Search & Triage
   - `/observatory` — Model Evaluation & Dataset Audit
   - `/cases` — Local Session Case Drafts (Gated backend notice)
3. **Global Quick Search:** Debounced input triggering rapid navigation to `/accounts/:id`.
4. **Backend Readiness Indicator:** Live ping to `/health/ready` showing green/amber/red status.
5. **Theme Toggle:** Instant switch between Dark Institutional and Light Compliance modes.

---

## 3. Screen Specifications (M2.1 & M2.2 Focus)

### 3.1 Screen 1: Investigation Dashboard (`/dashboard`)
- **Metric Cards (Row 1):**
  * Total Accounts Served (`160,153`)
  * Critical Risk Cohort (`Score >= 0.85`)
  * High Risk Cohort (`0.65 <= Score < 0.85`)
  * Observation Cutoff (`June 30, 2025`)
- **Risk Distribution Chart (Row 2 Left):**
  * Bar chart representing volume across `CRITICAL`, `HIGH`, `MEDIUM`, `LOW` tiers.
- **Top Priority Triage Queue (Row 2 Right):**
  * Top 5 highest risk accounts requiring urgent investigation, displaying Account ID, Risk Score, Scheme Code, Status, and Action link.
- **Analytical Governance Banner:**
  * Mandatory disclaimer emphasizing that risk rankings reflect behavioral clustering, not judicial determinations of fraud.

### 3.2 Screen 2: Account Triage Queue (`/triage`)
- **Filter Toolbar:**
  * Search input with 350ms debounce and instant clear button.
  * Risk tier pill buttons: `ALL`, `CRITICAL`, `HIGH`, `MEDIUM`, `LOW`.
  * Active result counter (`Showing X of 160,153 accounts`).
- **Data Grid (Server-Paginated):**
  * Columns: Account ID, Status (Active/Frozen), Scheme Code, Average Ledger Balance, Risk Score (tabular mono), Risk Tier badge, Leading Indicator, Actions.
  * Loading skeleton during server pagination requests.
  * Empty state with clear instructions when no accounts match filters.
- **Pagination Bar:**
  * `Previous` / `Next` buttons, current page number, total pages, and jump-to-page input.

---

## 4. Accessibility & Regulatory Compliance Standards

- **WCAG 2.1 AA Conformance:** Minimum contrast ratio of 4.5:1 for standard text and 3:1 for large text.
- **Keyboard Traversal:** Full tab-indexing across table rows, pagination controls, and filter buttons.
- **Screen Reader Support:** Clear `aria-label` tags on icons, pagination controls, and status badges.
- **Non-Color Dependence:** Color is always reinforced with text and geometric icons.
