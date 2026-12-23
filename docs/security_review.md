# MULE-X Phase 1.2 Security & Privacy Review

**Audit Date:** 23 November 2026  
**Auditor:** Senior Security, Privacy & Compliance Reviewer  
**Classification:** Financial Crime Intelligence Application (Production-Hardened)

---

## 1. Security Scope & Architecture Controls

MULE-X processes highly sensitive retail banking records. The Phase 1.2 security review evaluated:
1. PII exposure across all API responses.
2. Coordinate masking and geographical privacy policy.
3. Model and training label leakage.
4. Swagger and OpenAPI schema access in production.
5. Resource exhaustion and unbounded pagination/graph queries.
6. Error message sanitization and path disclosure.

---

## 2. PII Masking & Data Redaction Assessment

| Sensitive Field | Raw Storage Example | API/UI Representation | Masking Implementation | Security Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Customer Name** | `Rohan Sharma` | `R**** S****` | `src.core.security.mask_name` | **PASS** |
| **Phone Number** | `9876543210` | `+91 ******3210` | `src.core.security.mask_phone` | **PASS** |
| **Residential Address** | `123 MG Road, Indiranagar, Bangalore` | `***, Bangalore` | `src.core.security.mask_address` | **PASS** |
| **Source IP Address** | `192.168.1.45` | `192.168.***.***` | `src.core.security.mask_ip` | **PASS** |
| **PAN Document ID** | `ABCDE1234F` | `AB****34F` | `src.core.security.mask_pan` | **PASS** |
| **Exact GPS Coordinates** | `Lat: 28.613939, Lon: 77.209021` | **Omitted Entirely** | Zero coordinates in API schema (`CustomerProfile`, `BranchInfo`) | **PASS** |

### Coordinate Privacy Evaluation
* **Review Finding:** Exact GPS coordinates pose an acute privacy risk (geofencing individual residential or workplace addresses).
* **Policy Applied:** Exact GPS coordinates are **entirely omitted from API response schemas by default**. High-level regional context (City, State, Rural/Urban flag) is preserved in `BranchInfo`.
* **Utility Available:** `mask_coordinates(lat, lon)` coarsens to 1 decimal place (~11 km) if regional map visualizations are enabled. Verified by `test_no_coordinates_in_api_responses`.

---

## 3. Ground Truth & Training Label Leakage Prevention

* **Physical Isolation:** Ground truth labels (`is_mule`, `mule_flag_date`, `alert_reason`, `flagged_by_branch`) remain strictly physically isolated in `data/evaluation/train_labels.parquet`.
* **Zero Leakage:** Automated test `test_no_labels_in_account_dossier` validates that no training ground-truth fields are accessible or leaked through public inference endpoints (`/api/v1/accounts/*`).
* **Test Accounts Unlabeled:** Zero ground truth exists in the dataset for test accounts, maintaining competition compliance.

---

## 4. Swagger & API Documentation Policy

* **Development Mode:** Swagger UI (`/docs`), ReDoc (`/redoc`), and OpenAPI schema (`/openapi.json`) are accessible for local development and reviewer inspection.
* **Production Mode:** Controlled by `settings.environment == "production"`. When set to production, FastAPI initializes with `docs_url=None`, `redoc_url=None`, and `openapi_url=None`, preventing unauthorized external endpoint enumeration. Verified by `test_swagger_disabled_in_production`.

---

## 5. Denial-of-Service & Resource Exhaustion Controls

1. **Pagination Clamping:** Parameter `page_size` is strictly capped at `le=100`. Queries requesting $> 100$ return `422 Unprocessable Entity` (`test_pagination_hard_limit`).
2. **Graph Expansion Clamping:** Parameter `max_counterparties` is capped at `le=50`. Queries requesting $> 50$ return `422 Unprocessable Entity` (`test_graph_node_hard_limit`).
3. **Transaction Query Clamping:** Target account transactions are bounded by `settings.max_transactions_limit = 1000`.

---

## 6. Error Sanitization & Path Masking

* Custom exception handlers in `src/main.py` run all outgoing error messages through `sanitize_error_message()`.
* Internal Windows filesystem paths (`C:\Users\...`) and Unix paths are replaced with `[REDACTED_PATH]`.
* Verified by `test_nonexistent_account_returns_controlled_404`.
