# MULE-X — Frontend/Backend REST API Integration Contract

**Specification Version:** 2.1.0  
**Backend Base URL:** `http://127.0.0.1:8000`  
**API Prefix:** `/api/v1`  
**Protocol:** HTTP/1.1 JSON (OpenAPI 3.1.0)  
**Security & Privacy:** Deterministic PII Masking applied server-side; Zero internal training labels (`is_mule`) returned in API responses.

---

## 1. Global Standards & Error Format

All API errors return a standardized JSON structure with HTTP status codes:

```json
{
  "error_type": "AccountNotFoundError | InvalidQueryError | DatasetUnavailableError | MuleXError",
  "message": "Human-readable sanitized error description",
  "details": { ... }
}
```

Standard Response Headers returned by FastAPI middleware:
- `X-Process-Time-Ms`: Backend query execution duration in milliseconds
- `X-Request-ID`: Traceable unique request identifier

---

## 2. Endpoint Specifications

### 2.1 Health & Readiness Probes

#### `GET /health/live`
- **Summary:** Basic liveness probe.
- **Response:** `200 OK` `{ "status": "alive", "timestamp": "ok" }`

#### `GET /health/ready`
- **Summary:** Serving analytical store readiness.
- **Response:** `200 OK` `HealthResponse`
```json
{
  "status": "ok",
  "app_name": "MULE-X Intelligence Workbench",
  "version": "1.0.0",
  "environment": "development",
  "serving_data_ready": true,
  "model_artifacts_ready": true,
  "total_accounts_indexed": 160153
}
```

---

### 2.2 Account Triage & Search

#### `GET /api/v1/accounts`
- **Summary:** Paginated account lookup and risk triage queue.
- **Query Parameters:**
  - `page` (int, default: 1): 1-based page index.
  - `page_size` (int, default: 25, max: 100): Number of accounts per page.
  - `risk_tier` (string, optional): Filter by `CRITICAL`, `HIGH`, `MEDIUM`, or `LOW`.
  - `search` (string, optional): Partial match on account ID (e.g. `ACCT_156`).
  - `split` (string, optional): `train` or `test` (Evaluation mode only).
- **Response Model:** `PaginatedResponse<AccountSummary>`
```json
{
  "items": [
    {
      "account_id": "ACCT_156301",
      "account_status": "frozen",
      "product_family": "K",
      "scheme_code": "PMJDY",
      "avg_balance": 121811.81,
      "risk_score": 0.9772,
      "risk_tier": "CRITICAL",
      "top_indicator": "Freeze History",
      "opening_date": "2022-10-27"
    }
  ],
  "total": 160153,
  "page": 1,
  "page_size": 25,
  "total_pages": 6407
}
```

---

### 2.3 Account 360° Profile & KYC

#### `GET /api/v1/accounts/{account_id}`
- **Summary:** Full account master, customer KYC, and servicing branch intelligence.
- **Path Parameter:** `account_id` (string, e.g. `ACCT_156301`).
- **Response Model:** `AccountDossier`
```json
{
  "account_id": "ACCT_156301",
  "account_status": "frozen",
  "product_family": "K",
  "product_code": 1313,
  "scheme_code": "PMJDY",
  "account_opening_date": "2022-10-27",
  "account_age_days": 977,
  "kyc_compliant": true,
  "last_kyc_date": "2025-06-08",
  "last_mobile_update_date": "2025-06-27",
  "days_since_mobile_update": 3,
  "freeze_date": "2024-09-18",
  "unfreeze_date": null,
  "avg_balance": 121811.81,
  "monthly_avg_balance": 139792.83,
  "customer": {
    "customer_id": "CUST_155839",
    "customer_age": 65.5,
    "relationship_years": 6.3,
    "masked_name": "A**** S****",
    "gender": "F",
    "masked_phone": "+91 ******2505",
    "masked_address": "***, 432 Civil Lines, Bangalore",
    "pan_available": true,
    "aadhaar_available": false,
    "digital_footprint_score": 0
  },
  "branch": {
    "branch_code": 8454,
    "branch_city": "Shimla",
    "branch_state": "Chhattisgarh",
    "branch_type": "urban",
    "branch_turnover": 8.34
  }
}
```

---

### 2.4 Account Risk Assessment & Explainability

#### `GET /api/v1/accounts/{account_id}/risk`
- **Summary:** Model risk score, calibration status, policy action, and top explanatory factors.
- **Response Model:** `RiskAssessment`
```json
{
  "account_id": "ACCT_156301",
  "model_score": 0.9772,
  "is_calibrated": false,
  "calibrated_probability": null,
  "risk_tier": "CRITICAL",
  "model_version": "v7_GBDT_Ensemble",
  "feature_version": "v4_132_features",
  "calibration_version": "power(0.85)_oof",
  "policy_version": "1.0.0",
  "scored_at": "2026-11-23T07:35:36.152229+00:00",
  "top_factors": [
    {
      "factor_name": "scheme_pmjdy",
      "category": "Profile Vulnerability",
      "observed_value": 1.0,
      "impact_direction": "ELEVATED",
      "summary": "Account opened under PMJDY (Jan Dhan) financial inclusion scheme"
    }
  ],
  "score_disclaimer": "Model score is an empirical ranking metric, not a verified legal finding of financial crime."
}
```

---

### 2.5 Explainable Behavioral AML Evidence

#### `GET /api/v1/accounts/{account_id}/evidence`
- **Summary:** Structured rule-based behavioral AML indicators and observed statistical deviations.
- **Response Model:** `EvidenceReport`
```json
{
  "account_id": "ACCT_156301",
  "total_indicators_flagged": 2,
  "primary_typology": "Structuring",
  "indicators": [
    {
      "indicator_id": "STRUCT-01",
      "name": "structuring_like_pattern",
      "typology": "Structuring",
      "severity": "MEDIUM",
      "observed_value": { "count": 3, "ratio": 0.006 },
      "threshold_value": { "min_amount": 45000.0, "max_amount": 50000.0, "threshold_ratio": 0.2 },
      "aggregation_window": "Account Transaction History",
      "rule_version": "1.0.0",
      "provenance": "transactions.amount",
      "limitations": "Represents behavioral clustering below reporting ceilings; does not prove criminal intent."
    }
  ],
  "is_model_explanation_only": false
}
```

---

### 2.6 Activity Timeline & Anomaly Candidate Windows

#### `GET /api/v1/accounts/{account_id}/timeline`
- **Summary:** Aggregated transaction buckets (daily/weekly) with net flow and candidate anomaly overlay.
- **Query Parameters:**
  - `granularity` (string, default: `daily`): `daily` or `weekly`.
  - `start_date` (string, optional): ISO date filter.
  - `end_date` (string, optional): ISO date filter.
- **Response Model:** `TimelineResponse`

---

### 2.7 Heterogeneous Counterparty Graph

#### `GET /api/v1/accounts/{account_id}/network`
- **Summary:** Cytoscape-formatted graph with heterogeneous node typing.
- **Query Parameters:**
  - `max_depth` (int, default: 1, max: 2): Graph traversal depth.
  - `limit_neighbors` (int, default: 30, max: 100): Node degree bound.
- **Response Model:** `CytoscapeGraphResponse`
- **Node Taxonomy:** `ACCOUNT`, `EXTERNAL_COUNTERPARTY`, `FOREIGN_COUNTERPARTY`, `UNRESOLVED_ACCOUNT_ENDPOINT`.

---

### 2.8 Model Architecture & Metrics

#### `GET /api/v1/model-metrics`
- **Summary:** GBDT ensemble composition, hyperparameters, operating threshold, and validation metrics.
- **Response Model:** `ModelMetricsResponse`
