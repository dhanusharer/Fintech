# MULE-X Authoritative Model Registry & Governance Manifest (v2.2)

**Document Status:** FROZEN SCIENTIFIC SPECIFICATION  
**Registry Version:** `model_registry_v2.2_frozen_claims`  
**Effective Date:** November 24, 2026  
**Governance Scope:** Production Model Lineage, Reconciled Metrics, Cryptographic Manifest, and Operational Governance Boundaries  

---

## 1. Authoritative Production Model Identity

The single authoritative model deployed across the MULE-X analytical and serving workbench is:

$$\mathbf{v7\_GBDT\_Ensemble}$$

This model represents a weighted, calibrated heterogeneous gradient-boosted decision tree ensemble trained exclusively on **128 leakage-free behavioral, temporal, and relational features**.

---

## 2. Model Architecture & Constituent Ensemble Weights

The final probability inference is a linear combination of three distinct GBDT model families trained across 5 customer-grouped cross-validation folds:

$$\hat{y}_{\text{raw}} = 0.60 \cdot \hat{y}_{\text{LGB}} + 0.35 \cdot \hat{y}_{\text{XGB}} + 0.05 \cdot \hat{y}_{\text{CB}}$$

| Component Model Family | Implementation | K-Fold Models | Assigned Weight | Weight Share | Artifact Path |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **LightGBM** | `lightgbm.LGBMClassifier` | 5 folds | $w_{\text{LGB}} = 0.60$ | 60.0% | `models/lgb_models.pkl` |
| **XGBoost** | `xgboost.XGBClassifier` | 5 folds | $w_{\text{XGB}} = 0.35$ | 35.0% | `models/xgb_models.pkl` |
| **CatBoost** | `catboost.CatBoostClassifier` | 5 folds | $w_{\text{CB}} = 0.05$ | 5.0% | `models/cb_models.pkl` |
| **Sum of Weights** | — | **15 models** | $\sum w_i = \mathbf{1.0000}$ | **100.0%** | `models/ensemble_weights.pkl` |

---

## 3. Score Calibration & Operating Thresholds

- **Score Transformation (Power Calibration):**
  $$\hat{y}_{\text{final}} = \left(\hat{y}_{\text{raw}}\right)^{0.85}$$
  Fitted and stored in `models/score_transform.pkl`.
- **Optimal F1 Grid Threshold:** $\tau^* = \mathbf{0.46}$ (`models/best_threshold.pkl`).
- **Standard Operating Threshold:** $\tau = \mathbf{0.50}$.
- **Risk Policy Tiers (`risk_policy.yaml`):**
  - **CRITICAL:** $[0.85, 1.00]$
  - **HIGH:** $[0.70, 0.85)$
  - **MEDIUM:** $[0.40, 0.70)$
  - **LOW:** $[0.00, 0.40)$

---

## 4. Training Cohort & Validation Boundaries

- **Dataset Snapshot:** RBIH NFPC Phase 2 Frozen Extract (`RBIH_NFPC_PHASE_2_FROZEN_202611`).
- **Total Training Accounts:** 96,091 accounts (2,683 mules, 2.792% base rate).
- **Unique Customers:** 95,820 customers.
- **Cross-Validation Scheme:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on `customer_id`.
  - Accounts belonging to the same customer are strictly isolated within the same fold to prevent customer identity leakage.
- **Validation Scope Boundary:** Customer-grouped 5-fold cross-validation is strictly an **INTERNAL validation scheme**. In compliance with model audit standards, it is **not** an untouched final holdout, as historical iterations exposed labels to feature and threshold tuning.

---

## 5. Reconciled Model Performance Metrics

To eliminate ambiguity across reports, all reported metrics are traced to their exact evaluation scope and aggregation method:

### 5.1 Average Precision (AP) Lineage & Reconciliation

| Metric Value | Assigned Role | Exact Scope & Aggregation Method | Source Artifact / File |
| :---: | :--- | :--- | :--- |
| **0.74630** | **Authoritative Production AP** | Concatenated 96,091 Out-of-Fold blended predictions from the full 3-model weighted ensemble (0.60 LGB + 0.35 XGB + 0.05 CB) after power calibration. | `audit/independent_audit_results.json` |
| **0.74281** | **Standalone LightGBM AP** | Concatenated 96,091 Out-of-Fold predictions from the single-model LightGBM baseline in the 4-way ablation (Model E). | `docs/scientific_validation_and_ablation_results.json` |
| **0.74112** | **Fold-Level CV Distribution** | Unweighted arithmetic mean across the 5 customer validation folds ($\pm 0.04485$). Individual folds: $[0.80374, 0.68654, 0.71240, 0.74414, 0.75880]$. | `audit/independent_audit_results.json` |

*Scientific Justification of Divergence:*  
Because Average Precision is a non-linear ranking metric dependent on global threshold rankings, the AP of concatenated predictions ($0.74630$) is not mathematically identical to the arithmetic mean of per-fold APs ($0.74112$). Furthermore, the blended ensemble outperforms the standalone LightGBM model ($0.74630 > 0.74281$).

### 5.2 ROC-AUC Lineage & Reconciliation

| Metric Value | Assigned Role | Scope |
| :---: | :--- | :--- |
| **0.95078** | **Authoritative Production ROC-AUC** | Full 3-model weighted ensemble pooled Out-of-Fold ROC-AUC across all 96,091 training accounts. |
| **0.95274** | **Standalone LightGBM CV ROC-AUC** | Single-model LightGBM 5-fold CV mean ROC-AUC on 128 features. |

### 5.3 Separation of Ranking Discrimination vs Probabilistic Calibration

In banking model governance, alert ranking must be evaluated separately from probability calibration:

- **Ranking Discrimination (Alert Prioritization):**
  - Out-of-Fold ROC-AUC: **0.95078**
  - Out-of-Fold Average Precision: **0.74630**
  - Best F1-Score (@ $\tau^* = 0.46$): **0.79628**
  - Precision@500: **83.00%**
  - Recall@Top-1% (961 accounts): **29.74%**
  - Target Permutation Null AP: **0.02848** (Random Chance $\approx 0.02792$)
  - Constant Prevalence Baseline AP: **0.02792** (Trapezoidal PR-AUC artifact: $0.51396 = \frac{1+\pi}{2}$)
- **Probabilistic Calibration (Confidence Trust):**
  - Calibration Function: Power transformation $\hat{y}_{\text{final}} = \hat{y}^{0.85}$
  - Expected Calibration Error (ECE, 10 Bins): **0.00531** ($0.53\%$)
  - Brier Score Loss: **0.01002**
  - Binary Log Loss: **0.04428**

---

## 6. Frozen Model Claims & Operational Boundaries

1. **Internal Validation Boundary:** All reported performance numbers are derived from internal 5-fold customer-grouped cross-validation. An untouched final holdout requires external evaluation on the 64,062 unlabelled accounts or post-cutoff data.
2. **External Temporal Generalization:** Performance on transactions occurring strictly after July 1, 2025 has not been empirically measured and remains an unverified claim.
3. **Verification Engine Evaluation Status:** Deterministic verification rules ($0.00\%$ duplicates, $100\%$ evidence links, valid banking roles) are verified in software. However, formal double-blind user studies with external bank compliance officers have not been conducted and remain **pending**. Operational time savings are strictly disclaimed.
4. **Sensitivity Benchmark Extrapolation:** The population-weighted volume retention estimate ($94.43\%$) is an analytical stratum-weighted projection; it is not an exact census measurement of all transaction streams.
5. **The 20% Stability Boundary:** The rank stability drop at $20\%$ random edge masking is a deterministic threshold boundary effect of the $|\Delta_{\text{degree}}| \le 15.0\%$ rule in `src/services/sensitivity.py`, not a collapse of model risk scores (which remain $100\%$ invariant).

---

## 7. Artifact Integrity Checksums (SHA-256)

All production artifacts in `models/` match their verified cryptographic fingerprints:

| Artifact File | Assigned Purpose | SHA-256 Checksum Digest | Size (Bytes) |
| :--- | :--- | :--- | :---: |
| `models/lgb_models.pkl` | 5-Fold LightGBM Models ($w=0.60$) | `429b1435096d13c26290887e5e0dd85cdddd18f3d7ceb1fe3b183e199853d9d7` | 14,255,927 |
| `models/xgb_models.pkl` | 5-Fold XGBoost Models ($w=0.35$) | `fd8b94e7863047b3d178655e4a97cd08fb6d3de45413774378f5f806efbabfdf` | 3,383,153 |
| `models/cb_models.pkl` | 5-Fold CatBoost Models ($w=0.05$) | `46f00241ac150ce241f765f5525e432c2bba8e48bce2b256c73be793146f2c0a` | 1,980,852 |
| `models/feature_cols.pkl` | 128 Leakage-Free Column Index | `27df7fea6a683207ab1761dc8f5cdcc6ddfe8bbfc92f902088828dd37eb7a7ad` | 2,571 |
| `models/ensemble_weights.pkl` | Ensemble Blending Weights ($0.60/0.35/0.05$) | `95d9696228e73fa627800356e402c4ca55dbf1a94cbccf6b6ebf32ebfa2e6eb0` | 41 |
| `models/best_threshold.pkl` | Optimal F1 Operating Threshold ($\tau^*=0.46$) | `eb8a9aef66bf386390319a2e158516fb14cfc0a32192a0cdc96a452e0b27d756` | 21 |
| `models/score_transform.pkl` | Power Calibration Parameters ($\hat{y}^{0.85}$) | `9441f2a419b3167e0d940bf01befb1238fbed6df086902c505a29a307e13c74b` | 59 |
| `data/serving/account_predictions.parquet` | Serving Predictions (160,153 accounts) | `fbc279167ebd32251e54272e57e0af543357a4a9f1d1244294bd92e6e4d7b61b` | 1,707,819 |

---

## 8. Operational & Legal Disclaimer

Model scores generated by `v7_GBDT_Ensemble` are empirical investigative ranking signals intended to prioritize human investigator workflows. In compliance with model risk governance best practices, scores are **not** conclusive determinations of unlawful conduct and do not constitute an autonomous instruction to freeze customer assets without secondary operational verification.
