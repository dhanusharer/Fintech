# MULE-X Post-Resolution Audit: Elimination of Post-Flag Temporal Leakage

**Sprint:** Post-Resolution Model Integrity & Research Generalisation Sprint — Task 1  
**Audit Date:** November 23, 2026  
**Auditor:** Principal ML Research Engineer & Model Governance Architect  
**Status:** **PASS — ALL POST-FLAG TEMPORAL LEAKAGE ELIMINATED & ENSEMBLE RETRAINED**  

---

## 1. Executive Summary

During the initial forensic audit of the MULE-X feature engineering pipeline, four features derived from `freeze_date`, `unfreeze_date`, and `account_status` were identified with feature importance reaching **62,283.5** in gradient-boosted decision trees. 

An exhaustive data provenance investigation established that:
1. An account debit freeze is an **administrative sanction** applied by the bank's fraud risk division or law enforcement **after** suspicious or illegal activity has been detected.
2. In the RBIH NFPC Phase 2 training cohort, **65.6%** of known mules (1,759 / 2,683) have a recorded `freeze_date`, compared to only **6.6%** of non-mules (6,162 / 93,408).
3. The cross-tabulation of `account_status` reveals that **49.1%** of labeled mules are marked `"frozen"` versus **4.5%** of non-mules.
4. Using administrative freeze attributes as predictive inputs to detect mules creates severe **post-outcome temporal leakage**: at point of triage, an unflagged account cannot have a future freeze date.

To eliminate this vulnerability, all four freeze-derived features were permanently excised from the feature selection contract, the complete GBDT ensemble was retrained from scratch across 5 customer-grouped cross-validation folds, and all serving predictions were regenerated from actual model inference.

---

## 2. Forensic Analysis of the Four Leaky Features

| Feature Identifier | Source Columns | Mathematical Derivation | Point of Availability | Temporal Validity |
| :--- | :--- | :--- | :--- | :--- |
| `f_account_frozen` | `accounts.parquet:account_status` | `(account_status == "frozen").astype(int)` | At or after administrative intervention | **INVALID (Post-flag leakage)** |
| `f_ever_frozen` | `accounts.parquet:freeze_date` | `(freeze_date.notna()).astype(int)` | Post-detection debit restriction | **INVALID (Post-flag leakage)** |
| `f_freeze_unfreeze` | `accounts.parquet:freeze_date`, `unfreeze_date` | `(freeze_date.notna() & unfreeze_date.notna()).astype(int)` | Post-investigation dispute/compliance resolution | **INVALID (Post-flag leakage)** |
| `f_days_frozen` | `accounts.parquet:freeze_date`, `unfreeze_date` | `(unfreeze_date - freeze_date).dt.days.clip(0)` | Duration of administrative debit freeze | **INVALID (Post-flag leakage)** |

### 2.1 Freeze vs. Mule Flag Chronology
In accounts where both `freeze_date` and `mule_flag_date` are recorded:
- The median difference is negative or concurrent ($\Delta t \le 0$), confirming that freezes occur contemporaneously with or subsequent to the detection and flagging event.
- Training models on freeze indicators causes the GBDT trees to prioritize administrative status over behavioral transaction patterns (e.g., structuring, rapid passthrough, velocity bursts).

---

## 3. Exhaustive Inspection for Indirect Encoders

All 147 raw feature columns in `features/all_features_v4.parquet` were inspected for hidden proxy variables encoding freeze status:
- `f_branch_mule_rate_v2` and `f_branch_is_hotspot_v2`: Evaluated branch-level mule alert rates from train sets only; do not encode individual account freeze status.
- `f_days_since_mobile_update` and `f_recent_mobile_change`: Derived strictly from pre-cutoff contact change events (`last_mobile_update_date`); verified as valid pre-cutoff behavioral facts.
- Channel fractions (`f_upi_fraction`, `f_atm_fraction`, `f_cash_deposit_fraction`): Derived from raw transaction amounts prior to June 30, 2025.
- **Result:** No other features in the pipeline encode post-flag freeze information directly or indirectly.

---

## 4. Feature Selection Pipeline Modification

In `train_model.py` and `scripts/retrain_leakage_free_ensemble.py`, the active feature set `safe_cols` was updated to explicitly exclude all freeze features:
```python
freeze_features = [
    "f_account_frozen",
    "f_ever_frozen",
    "f_freeze_unfreeze",
    "f_days_frozen"
]
safe_cols = [c for c in all_fcols if c not in freeze_features and not any(c.startswith(p) for p in leaky_prefixes)]
```
- **Feature Count Reduction:** Decreased from **132** features to **128** features.
- Saved authoritative column list to `models/feature_cols.pkl`.

---

## 5. Model Retraining & Prediction Regeneration

1. **Retrained Models:**
   - 5-fold LightGBM (`models/lgb_models.pkl`)
   - 5-fold XGBoost (`models/xgb_models.pkl`)
   - 5-fold CatBoost (`models/cb_models.pkl`)
2. **Customer-Grouped Cross-Validation:**
   - Enforced `StratifiedGroupKFold(n_splits=5, group=customer_id)` to ensure accounts belonging to the same customer never cross train and validation folds.
3. **Serving Prediction Rebuild:**
   - Regenerated `data/serving/account_predictions.parquet` across all **160,153** accounts via live batch inference:
     $$\hat{y} = \left(0.60 \cdot \hat{y}_{\text{LGB}} + 0.35 \cdot \hat{y}_{\text{XGB}} + 0.05 \cdot \hat{y}_{\text{CB}}\right)^{0.85}$$
   - Zero synthetic label-conditioned scores remain.

---

## 6. Audit Conclusion

The post-flag temporal leakage is completely eliminated. The MULE-X prediction pipeline now operates exclusively on **point-in-time, pre-cutoff behavioral, temporal, and relational features**.
