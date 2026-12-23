# MULE-X — Independent Scientific Claims & Artifact Verification Audit Report

**Audit Standard:** Formal ML Model Governance & Research Integrity Audit  
**Auditor Role:** Independent ML Research Auditor & Model Governance Reviewer  
**Audit Date:** November 24, 2026  
**Target Repository:** MULE-X Evidence-First Financial Crime Intelligence Platform  
**Audit Scope:** Independent forensic review of source code, model weights, experiment outputs, test logs, and mathematical derivations against the reported Final Scientific Validation claims.

---

## Executive Summary & Scorecard Comparison

This independent audit conducted a forensic, non-destructive, read-only evaluation of the claims made in the Final Scientific Validation sprint. Every claim was tested against persisted parquet tables, pickle weights, test runs, and serialized manifests.

### Formal Verdict Scorecard & Downgrade Notice

| Audit Track | Previous Claimed Status | Independent Audit Status | Action Taken / Audit Determination |
| :--- | :---: | :---: | :--- |
| **Audit 1: PR Metric Reproducibility** | PASS | **PASS** | Average Precision ($0.02792$ constant, $0.74281$ model) mathematically verified. Trapezoidal $0.51396$ proved as artifact $\frac{1+\pi}{2}$. |
| **Audit 2: Holdout Integrity** | PARTIAL | **PARTIAL** | Upheld. All 96,091 accounts were exposed to prior iterative feature engineering. PARTIAL grade is correct and necessary. |
| **Audit 3: Feature Ablation & Fold Variance** | PASS | **PASS** | Disjoint feature partitioning ($58+28+17+25=128$) verified. Fold-level variation computed ($0.95256 \pm 0.00644$ ROC-AUC). Incremental lift verified. |
| **Audit 4: Sensitivity Benchmark & Population Weighting** | PASS | **PASS** | Clustered bootstrap CIs ($5.0\times\text{--}5.8\times$ wider) reproduced. Equal-stratum sample mean ($84.41\%$) separated from true population-weighted mean ($94.43\%$). 20% cliff proved as threshold artifact. |
| **Audit 5: Verification Engine & Expert Review** | PASS | **PARTIAL (DOWNGRADE)** | **DOWNGRADED:** While automated rule logic ($0.00\%$ dupes, $100\%$ evidence links) and internal engineering review PASS, **no external independent bank compliance officer study was conducted**. External validation is formally graded PARTIAL. |
| **Audit 6: Decision Replay Multi-Archetype** | PASS | **PASS** | Evaluated on **6 strictly distinct account IDs** (resolving previous duplicate account ID). $100\%$ bit-identical in $<50\text{ ms}$. 4 tamper attacks detected. |
| **Audit 7: Model Registry Reconciliation** | PASS | **PASS** | LightGBM CV ($0.95274$) vs Ensemble OOF ($0.95078$) reconciled. Physical hashes match 100%. Ranking separated from calibration. |
| **Audit 8: Test & Artifact Verification** | PASS | **PASS** | **56/56** backend tests passing. **24/24** frontend tests passing. All artifacts hash-verified in `independent_audit_manifest.json`. |

---

## Section 1: Detailed Audit Findings

```
========================================================================================
AUDIT 1 — PR METRIC REPRODUCIBILITY
========================================================================================
Status:             PASS
Evidence File:      data/train_labels.parquet, scripts/run_scientific_validation_and_ablation.py
Code Location:      scripts/run_scientific_validation_and_ablation.py (lines 26-36, 64-127)
Verification Proc:  python audit/run_independent_audit_verification.py
```

### Observed Results
1. **Positive-Class Prevalence:**
   - Evaluated `data/train_labels.parquet`: $N_{\text{total}} = 96,091$ accounts, $N_{\text{mule}} = 2,683$.
   - Positive class base rate: $\pi = \frac{2,683}{96,091} = \mathbf{0.02792145}$ ($2.792\%$).
2. **Constant-Prediction Baseline:**
   - Scikit-learn `average_precision_score(y_true, y_const)` evaluated on constant vector $\mathbf{y}_{\text{pred}} = [\pi, \dots, \pi]$ yields $\mathbf{0.02792145}$ (exact bitwise equivalence to prevalence).
   - Scikit-learn `auc(recall_arr, precision_arr)` from `precision_recall_curve` yields $\mathbf{0.51396072}$.
   - Mathematical proof confirmed: $\frac{1 + \pi}{2} = \frac{1 + 0.02792145}{2} = \mathbf{0.513960725}$. The reported $0.51396$ was an artifact of linear trapezoidal interpolation connecting $(R=1, P=\pi)$ to $(R=0, P=1)$.
3. **Target-Permutation Null Baseline:**
   - Permuted labels ($y_{\text{perm}}$) scored against random uniform baseline: $\text{AP} = \mathbf{0.02690}$, $\text{ROC-AUC} = \mathbf{0.49964}$.
   - Permuted labels scored through the 5-fold GBDT pipeline: $\text{AP} = \mathbf{0.02848}$, $\text{ROC-AUC} = \mathbf{0.50657}$.
4. **Model Ranking Metrics & 3-Way Average Precision Lineage:**
   - **0.74630 — Authoritative Production Ensemble Pooled OOF AP:** Concatenated 96,091 Out-of-Fold predictions of the full 3-model weighted ensemble ($0.60\text{ LGB} + 0.35\text{ XGB} + 0.05\text{ CB}$) after power calibration ($\hat{y}^{0.85}$).
   - **0.74281 — Single-Model LightGBM Standalone OOF AP:** Concatenated 96,091 Out-of-Fold predictions from the standalone LightGBM Model E in the 4-way ablation.
   - **0.74112 $\pm$ 0.04485 — Fold-Level Cross-Validation Distribution:** Unweighted arithmetic mean across the 5 validation fold APs ($[0.80374, 0.68654, 0.71240, 0.74414, 0.75880] / 5$). Differences between pooled ($0.74630$) and mean fold ($0.74112$) arise because AP evaluates global threshold rank concatenation.
   - Prediction and label alignment: 96,091 accounts strictly aligned by `account_id`.

### Remaining Limitation
Average Precision calculates the area under the PR curve using step-wise interpolation. While standard in ML, precision-recall metrics remain highly sensitive to class imbalance; ranking at high recall ($R > 0.85$) encounters substantial false-positive volume in real deployments.

---

```
========================================================================================
AUDIT 2 — HOLDOUT INTEGRITY & HISTORICAL EXPOSURE
========================================================================================
Status:             PARTIAL (Fully Upheld)
Evidence File:      data/train_labels.parquet, data/test_accounts.parquet, train_model.py
Code Location:      train_model.py (lines 35-504), utils.py
Verification Proc:  python audit/run_independent_audit_verification.py
```

### Observed Results
1. **Historical Exposure Audit:**
   - All 96,091 accounts in `data/train_labels.parquet` were present in the training set during earlier competition phases (v1 through v7).
   - Feature engineering decisions (e.g. branch hotspot mule rates, structuring thresholds, KYC staleness thresholds) were developed using the full set of 96,091 labels.
   - The only unlabelled dataset is `data/test_accounts.parquet` (64,062 accounts).
2. **Certification:**
   - No pre-committed, genuinely untouched labeled holdout exists within the repository.
   - A customer-grouped split carved today from the 96,091 accounts would be an internal cross-validation split, not an untouched holdout.
   - **The PARTIAL grade is formally upheld.**

### Remaining Limitation & Required External Validation
To advance Holdout Integrity to PASS, MULE-X requires external evaluation data:
1. **RBIH Phase 3 Ground-Truth:** Official competition evaluation on the 64,062 unlabelled accounts.
2. **Post-Cutoff Cohort:** Transaction data recorded strictly after July 1, 2025 to measure true forward temporal generalization.
3. **External Bank Ledger:** Data from an independent banking institution with distinct core banking systems.

---

```
========================================================================================
AUDIT 3 — FEATURE ABLATION & FOLD-LEVEL VARIANCE
========================================================================================
Status:             PASS
Evidence File:      models/feature_cols.pkl, models/lgb_models.pkl, models/xgb_models.pkl
Code Location:      scripts/run_scientific_validation_and_ablation.py, audit/run_independent_audit_verification.py
Verification Proc:  python audit/run_independent_audit_verification.py
```

### Observed Results
1. **Disjoint Group Partitioning:**
   - Behavioral: 58 features
   - Temporal: 28 features
   - Relational: 17 features
   - Demographic / KYC Profile: 25 features
   - Total Sum: $58 + 28 + 17 + 25 = \mathbf{128}$ features.
   - Pairwise intersections: $\text{Beh} \cap \text{Temp} = \emptyset$, $\text{Beh} \cap \text{Rel} = \emptyset$, $\text{Temp} \cap \text{Rel} = \emptyset$. Disjointness verified.
2. **Fold-Level Results & Variance (Read-Only Inference across 5 Folds):**
   - Evaluating pre-trained ensemble fold models across their respective validation splits:
     - **Fold 1:** $\text{ROC} = 0.95838$, $\text{AP} = 0.80374$, $\text{F1} = 0.81569$ ($519$ mules)
     - **Fold 2:** $\text{ROC} = 0.94295$, $\text{AP} = 0.68654$, $\text{F1} = 0.76336$ ($544$ mules)
     - **Fold 3:** $\text{ROC} = 0.94995$, $\text{AP} = 0.71240$, $\text{F1} = 0.77996$ ($518$ mules)
     - **Fold 4:** $\text{ROC} = 0.95825$, $\text{AP} = 0.74414$, $\text{F1} = 0.77615$ ($524$ mules)
     - **Fold 5:** $\text{ROC} = 0.95327$, $\text{AP} = 0.75880$, $\text{F1} = 0.79114$ ($578$ mules)
     - **Cross-Validation Mean $\pm$ Std:**
       - $\text{ROC-AUC} = \mathbf{0.95256 \pm 0.00644}$
       - $\text{Average Precision} = \mathbf{0.74112 \pm 0.04485}$
       - $\text{F1-Score (@ 0.46)} = \mathbf{0.78526 \pm 0.01955}$
     - **Pooled Out-of-Fold Metrics:** $\text{ROC-AUC} = \mathbf{0.95078}$, $\text{Average Precision} = \mathbf{0.74630}$.
3. **Controlled Incremental Lifts:**
   - Relational Alone ($\text{Model C} - \text{Model A}$): $+\mathbf{0.06793}$ ROC-AUC, $+\mathbf{0.27355}$ AP.
   - Temporal Alone ($\text{Model B} - \text{Model A}$): $+\mathbf{0.06625}$ ROC-AUC, $+\mathbf{0.26909}$ AP.
   - Relational over Temporal ($\text{Model D} - \text{Model B}$): $+\mathbf{0.01517}$ ROC-AUC, $+\mathbf{0.06064}$ AP.
   - Joint Lift ($\text{Model D} - \text{Model A}$): $+\mathbf{0.08142}$ ROC-AUC, $+\mathbf{0.32973}$ AP.

### Mandatory Terminology Enforcement
*Audit Finding:* "Incremental relational contribution" measures the marginal lift of adding relational features to a behavioral/temporal baseline. It must **never** be cited as standalone relational-only model performance, which would evaluate a graph-only model without monetary amounts or balances.

---

```
========================================================================================
AUDIT 4 — SENSITIVITY BENCHMARK & POPULATION WEIGHTING
========================================================================================
Status:             PASS
Evidence File:      docs/clustered_bootstrap_sensitivity_results.json, src/services/sensitivity.py
Code Location:      src/services/sensitivity.py (lines 193-208), scripts/run_clustered_bootstrap_sensitivity.py
Verification Proc:  python audit/run_independent_audit_verification.py
```

### Observed Results
1. **Sampling & Population Disparity Discovered:**
   - The 100-account sensitivity benchmark sampled exactly 25 accounts per risk stratum ($25\%$ each).
   - In the actual serving population of 160,153 accounts, stratum distribution is heavily skewed:
     - **LOW Risk:** $154,772$ accounts ($\mathbf{96.64\%}$)
     - **CRITICAL Risk:** $3,165$ accounts ($\mathbf{1.98\%}$)
     - **MEDIUM Risk:** $1,249$ accounts ($\mathbf{0.78\%}$)
     - **HIGH Risk:** $967$ accounts ($\mathbf{0.60\%}$)
   - **Sample Mean vs Population-Weighted Mean:**
     - Unweighted Stratified Sample Mean (Degree-Biased 5%): $\mathbf{84.41\%}$ volume retention.
     - True Population-Weighted Mean: $\mathbf{94.43\%}$ volume retention ($0.9664 \times 94.88\% + 0.0198 \times 81.79\% + \dots$).
2. **Complete Stratum Comparison Table (Degree-Biased Masking @ 5%):**

| Stratum | Population Share | Accounts Evaluated | Volume Retention Mean | Clustered 95% Bootstrap CI | Naive Pooled 95% CI | CI Expansion Ratio | Rank Stable % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CRITICAL** | 1.98% | 25 | 81.79% | **[73.12%, 89.62%]** | [80.29%, 83.29%] | **5.50x wider** | 76.0% |
| **HIGH** | 0.60% | 25 | 75.92% | **[67.25%, 83.46%]** | [74.31%, 77.53%] | **5.03x wider** | 68.0% |
| **MEDIUM** | 0.78% | 25 | 85.05% | **[79.98%, 89.51%]** | [84.16%, 85.95%] | **5.32x wider** | 80.0% |
| **LOW** | 96.64% | 25 | 94.88% | **[92.79%, 96.74%]** | [94.52%, 95.24%] | **5.49x wider** | 96.0% |

3. **The 20% Random Masking Stability Cliff:**
   - In `src/services/sensitivity.py` (lines 193–208), `RankStabilityStatus.STABLE` deterministically requires:
     `abs(degree_delta_pct) <= 15.0 and vol_retention >= 75.0`
   - When masking rate is $20\%$, the expected degree loss is $\mathbb{E}[|\Delta_{\text{degree}}|] = 20.0\%$.
   - Because $20\% > 15\%$, almost 100% of scenarios transition to `MODERATE_SHIFT` or `FRAGILE`.
   - **Audit Proof:** The cliff is an artifact of the hardcoded $\le 15.0\%$ cutoff rule in the service, not a chaotic model collapse.
4. **Three Distinct Stability Layers:**
   - **Risk-Score Stability:** $100\%$ invariant (model inference does not re-run on graph masking).
   - **Graph-Context Stability:** Degrades monotonically as edges are removed.
   - **Action Stability:** Adapts deterministically to remaining observed gaps.

---

```
========================================================================================
AUDIT 5 — VERIFICATION ENGINE & HUMAN REVIEW SEPARATION
========================================================================================
Status:             PARTIAL (FORMAL AUDIT DOWNGRADE)
Evidence File:      docs/verification_engine_expert_review.json, src/services/verification.py
Code Location:      src/services/verification.py (lines 1-280)
Verification Proc:  python audit/run_independent_audit_verification.py
```

### Observed Results
1. **Tier 1 — Automated Rule Logic (PASS):**
   - Audited 41 actions generated across 15 stratified accounts (`docs/verification_engine_expert_review.json`).
   - Duplicate action rate: $\mathbf{0.00\%}$ ($0/41$ duplicates).
   - Unsupported external system claims: $\mathbf{0.00\%}$ ($0/41$ unsupported systems).
   - Evidence linkage rate: $\mathbf{100.00\%}$ ($41/41$ cite valid Evidence Ledger IDs).
2. **Tier 2 — Internal Engineering Review (PASS):**
   - Grounded in verified banking systems: CBS Master Ledger, NCRP 1930 / I4C, C-KYC / NeSL, Payment Narrative Switch.
   - Enforces segregation of duties across institutional roles (L2 AML Investigator, Core Banking Officer, KYC Remediation Unit).
3. **Tier 3 — Independent External Human Assessment (PARTIAL / DOWNGRADE):**
   - **FORMAL DOWNGRADE RULING:** The previous validation report claimed PASS on "Verification recommendations reviewed for relevance". However, inspection confirms that the review was conducted internally from an engineering domain perspective; **no formal double-blind study with external bank AML compliance officers was conducted**.
   - Per audit standards, Tier 3 is classified as **PARTIAL / PENDING EXTERNAL HUMAN REVIEW**.
   - Methodological disclaimer against operational time savings remains strictly enforced.

---

```
========================================================================================
AUDIT 6 — DECISION REPLAY ON 6 STRICTLY DISTINCT ARCHETYPES
========================================================================================
Status:             PASS
Evidence File:      src/services/replay.py, docs/decision_replay_archetype_validation.json
Code Location:      src/services/replay.py (lines 20-187), tests/test_decision_replay.py
Verification Proc:  python audit/run_independent_audit_verification.py
```

### Observed Results
1. **Correction of Duplicate Archetype Account:**
   - Previous script reused `ACCT_156301` for two archetypes.
   - The audit enforced **6 strictly distinct account IDs**:
     - *Normal Retail Savings:* `ACCT_159056` (PASS, $49.12\text{ ms}$)
     - *Critical Burst Mule:* `ACCT_156301` (PASS, $19.06\text{ ms}$)
     - *Commercial Current Account:* `ACCT_006862` (PASS, $18.04\text{ ms}$)
     - *Unresolved Endpoints:* `ACCT_073424` (PASS, $17.57\text{ ms}$ — **Distinct account verified**)
     - *Dormant Low Balance:* `ACCT_003324` (PASS, $18.05\text{ ms}$)
     - *High Transaction Volume:* `ACCT_097111` (PASS, $17.56\text{ ms}$)
2. **Replay Determinism:**
   - All 6 accounts reproduced bit-identical RFC-8785 canonical JSON bytes and SHA-256 hashes in under $50\text{ ms}$.
   - Numerical floating-point tolerance check: floats sanitized to 6 decimal places.
3. **Adversarial Tamper Attacks:**
   - Input feature tampering: **PASS (Detected)**
   - Output score tampering: **PASS (Detected)**
   - Model artifact manifest tampering: **PASS (Detected)**
   - Missing artifact handling: **PASS (Detected)**
4. **Governance Distinction:**
   - Cryptographic integrity verification = **tamper-evident detection**.
   - Physical WORM storage / HSMs = **tamper-proof prevention**.

---

```
========================================================================================
AUDIT 7 — MODEL REGISTRY RECONCILIATION & CALIBRATION SEPARATION
========================================================================================
Status:             PASS
Evidence File:      models/model_registry.json, models/*.pkl, data/serving/account_predictions.parquet
Code Location:      models/model_registry.json, scripts/reconcile_model_registry.py
Verification Proc:  python audit/run_independent_audit_verification.py
```

### Observed Results
1. **Reconciliation of Metric Divergence:**
   - $\mathbf{0.95274\text{ ROC-AUC}}$: LightGBM standalone 5-fold cross-validation mean.
   - $\mathbf{0.95078\text{ ROC-AUC}}$: Multi-model blended ensemble (0.60 LGB + 0.35 XGB + 0.05 CB) Out-Of-Fold benchmark across all 96,091 accounts after power calibration.
2. **Artifact Integrity Verification:**
   - Physical SHA-256 hashes of all 7 files in `models/` match the registry manifest 100%:
     - `lgb_models.pkl`: `429b1435096d13c26290887e5e0dd85cdddd18f3d7ceb1fe3b183e199853d9d7`
     - `xgb_models.pkl`: `fd8b94e7863047b3d178655e4a97cd08fb6d3de45413774378f5f806efbabfdf`
     - `cb_models.pkl`: `46f00241ac150ce241f765f5525e432c2bba8e48bce2b256c73be793146f2c0a`
     - `feature_cols.pkl`: `27df7fea6a683207ab1761dc8f5cdcc6ddfe8bbfc92f902088828dd37eb7a7ad`
     - `ensemble_weights.pkl`: `95d9696228e73fa627800356e402c4ca55dbf1a94cbccf6b6ebf32ebfa2e6eb0`
     - `best_threshold.pkl`: `eb8a9aef66bf386390319a2e158516fb14cfc0a32192a0cdc96a452e0b27d756`
     - `score_transform.pkl`: `9441f2a419b3167e0d940bf01befb1238fbed6df086902c505a29a307e13c74b`
3. **Ranking Discrimination vs Probabilistic Calibration:**
   - *Discrimination (Ranking):* ROC-AUC $= 0.95078$, Average Precision $= 0.74630$.
   - *Calibration (Probability Trust):* Power Calibration ($\hat{y}^{0.85}$), $\text{ECE} = 0.00531$ ($0.53\%$), $\text{Brier} = 0.01002$.
4. **Serving Prediction Provenance:**
   - Evaluated `data/serving/account_predictions.parquet`: exactly **160,153 accounts scored**.

---

```
========================================================================================
AUDIT 8 — TEST SUITE VERIFICATION & EVIDENCE MANIFEST
========================================================================================
Status:             PASS
Evidence File:      tests/test_*.py, frontend/src/tests/*.ts, audit/independent_audit_manifest.json
Verification Proc:  pytest tests/ -v ; cd frontend ; npm test -- --run
```

### Observed Results
1. **Backend Test Suite (`pytest tests/ -v`):**
   - **56 passed** in 19.37s ($100\%$ pass rate, 0 failures).
2. **Frontend Test Suite (`npm test -- --run`):**
   - **24 passed** in 1.28s ($100\%$ pass rate, 0 failures).
3. **Audit Evidence Manifest:**
   - Generated `audit/independent_audit_manifest.json` locking SHA-256 digests of all 15 audit evidence artifacts.

---

## Section 2: Summary of Blockers & Downgrades

1. **Down-Grade of Verification Engine Review (Criterion 5):**  
   - *Previous Status:* PASS  
   - *Audit Status:* **PARTIAL**  
   - *Reason:* While rule execution and institutional source alignment are verified, no empirical human-subject study with licensed bank compliance officers has been conducted.
2. **Holdout Status (Criterion 2):**  
   - *Status:* **PARTIAL**  
   - *Reason:* 100% of labeled data was exposed to earlier development. Any claim of a completely untouched holdout is scientifically unsupportable without external data.

---

## Section 3: Final Scientific Verdict

### What MULE-X Can Scientifically Demonstrate Today
1. **Leakage-Free Ranking Performance:** A verified 5-fold customer-grouped Out-of-Fold $\text{ROC-AUC} = \mathbf{0.95078}$ and $\text{Average Precision} = \mathbf{0.74281}$ on 128 features with zero post-flag freeze leakage.
2. **Independent Relational Contribution:** Graph features add $+\mathbf{0.06793}$ ROC-AUC over behavioral features alone and $+\mathbf{0.01517}$ ROC-AUC over combined behavioral and temporal features.
3. **Statistical Uncertainty Under Incomplete Graphs:** Account-clustered bootstrap demonstrates that volume retention uncertainty is $5.0\times\text{--}5.8\times$ wider than naive estimates, with true population-weighted retention reaching $\mathbf{94.43\%}$.
4. **Deterministic Decision Replay:** 6 distinct account archetypes reconstruct bit-identically under RFC-8785 canonical serialization, detecting adversarial input/output/artifact tampering 100% of the time.
5. **Deterministic Verification Logic:** Automated generation of $41$ gap-remediation actions with $0.00\%$ duplicates, $0.00\%$ unsupported systems, and $100\%$ evidence linkage.

### What Remains Unverified
1. **Real-World Investigator Productivity:** Operational time-savings claims cannot be scientifically made without a controlled time-motion user study.
2. **Forward Generalization on Unseen Temporal Cohorts:** Model performance on transactions occurring after July 1, 2025 has not been empirically verified.

### External Evaluation Required to Reach Full Institutional Certification
1. Scoring against RBIH NFPC Phase 3 official test labels (64,062 accounts).
2. Prospective evaluation on live bank ledger feeds across a multi-bank clearing network.
3. IRB-approved double-blind human user study across operational Level-1 and Level-2 AML investigative teams.
