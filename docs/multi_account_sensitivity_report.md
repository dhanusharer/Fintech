# MULE-X Multi-Account Visibility Sensitivity Benchmark Report

**Cohort Size:** 100 Stratified Accounts (25 Critical, 25 High, 25 Medium, 25 Low)  
**Total Scenarios Evaluated:** 60,000 scenarios (100 accounts $\times$ 5 strategies $\times$ 4 rates $\times$ 30 pseudo-random seeds)  
**Benchmark Date:** November 23, 2026  
**Auditor / Lead Architect:** Principal ML Systems Architect & Graph Intelligence Researcher  
**Execution Time:** 589.5 seconds (~5.89s per account)  
**Raw Benchmark Artifact:** `docs/multi_account_sensitivity_results.json`  

---

## 1. Executive Summary & Core Insights

The **Multi-Account Visibility Sensitivity Benchmark** expands MULE-X's single-account sensitivity analysis to a statistically rigorous, stratified cross-section of 100 accounts from the RBIH NFPC Phase 2 serving dataset.

### Core Discoveries:
1. **The Fallacy of Uniform Random Missingness:**
   - Under uniform `RANDOM_EDGE_MASKING`, financial transaction graphs appear remarkably resilient: a 10% edge drop retains **90.5% ± 9.7%** volume with **92.0%** rank stability.
   - However, when missingness is structured around high-volume payment conduits (`VOLUME_BIASED_MASKING`), a 10% edge loss causes retained volume to collapse to **50.8% ± 22.6%** (95% CI: `[50.0%, 51.6%]`) with rank stability plunging to **16.0%**.
   - At a 20% drop rate, volume-biased masking retains only **32.5% ± 19.4%** volume (0.0% stability).
2. **Strict Separation of Model Invariance vs. Investigator Context:**
   - **Model Prediction Stability:** **100.0% Invariant**. Because deployed inference scores are point-in-time precomputed vectors from the frozen evaluation snapshot, runtime graph edge masking does not alter serving model scores.
   - **Relational Context Stability:** Highly sensitive to structured missingness. Loss of critical counterparty edges reshapes the investigator's visual network topology, evidence completeness metrics, and the priority of triggered verification actions.
3. **Simulated Stress Testing vs. Real-World Incompleteness:**
   - This benchmark is explicitly defined as a **synthetic stress test**. It evaluates how robust the investigator's evidence horizon is under severe data degradation. It does **not** estimate the probability of unobserved transactions in the real world.

---

## 2. Stratification & Selection Methodology

The 100 evaluation accounts were sampled using deterministic seeds from `data/serving/account_dimension.parquet` and `data/serving/account_predictions.parquet`, stratified equally across the four official MULE-X risk policy tiers:

| Tier | Score Range | Accounts Sampled | Selection Criteria |
| :--- | :---: | :---: | :--- |
| **CRITICAL** | $[0.85, 1.00]$ | 25 | High model score, high velocity bursts, active recent transaction footprint |
| **HIGH** | $[0.70, 0.85)$ | 25 | Elevated risk signals, near-zero balance floats, Jan Dhan scheme accounts |
| **MEDIUM** | $[0.40, 0.70)$ | 25 | Moderate behavioral drift, periodic counterparty transfers, mixed payment channels |
| **LOW** | $[0.00, 0.40)$ | 25 | Baseline customer accounts, low transaction velocity, established tenure |

---

## 3. Aggregate Benchmark Results (60,000 Scenarios)

The table below presents the aggregate statistical distributions across all 100 accounts and 30 seeds per configuration:

| Strategy | Masking Rate | Total Runs | Vol Retention (Mean ± SD) | Median (IQR) | 95% Confidence Interval | Rank Stability % | Reco Stability % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **VOLUME_BIASED_MASKING** | 5% | 3,000 | **67.8% ± 20.3%** | 72.0% (28.3%) | `[67.1%, 68.5%]` | 44.0% | 0.0% |
| **VOLUME_BIASED_MASKING** | 10% | 3,000 | **50.8% ± 22.6%** | 51.9% (33.1%) | `[50.0%, 51.6%]` | 16.0% | 0.0% |
| **VOLUME_BIASED_MASKING** | 20% | 3,000 | **32.5% ± 19.4%** | 31.8% (32.1%) | `[31.8%, 33.1%]` | 0.0% | 0.0% |
| **VOLUME_BIASED_MASKING** | 40% | 3,000 | **14.1% ± 12.3%** | 11.0% (20.7%) | `[13.7%, 14.6%]` | 0.0% | 0.0% |
| **DEGREE_BIASED_MASKING** | 5% | 3,000 | **85.5% ± 16.9%** | 91.4% (15.7%) | `[84.8%, 86.1%]` | 82.0% | 0.0% |
| **DEGREE_BIASED_MASKING** | 10% | 3,000 | **72.4% ± 24.8%** | 80.4% (27.1%) | `[71.5%, 73.3%]` | 62.0% | 0.0% |
| **DEGREE_BIASED_MASKING** | 20% | 3,000 | **55.2% ± 28.0%** | 63.7% (48.4%) | `[54.2%, 56.2%]` | 0.0% | 0.0% |
| **DEGREE_BIASED_MASKING** | 40% | 3,000 | **29.9% ± 25.1%** | 25.6% (47.3%) | `[29.0%, 30.8%]` | 0.0% | 0.0% |
| **TEMPORAL_WINDOW_MASKING** | 5% | 3,000 | **94.3% ± 6.1%** | 96.3% (5.2%) | `[94.1%, 94.5%]` | 86.0% | 0.0% |
| **TEMPORAL_WINDOW_MASKING** | 10% | 3,000 | **89.5% ± 8.2%** | 91.8% (8.1%) | `[89.2%, 89.8%]` | 75.0% | 0.0% |
| **TEMPORAL_WINDOW_MASKING** | 20% | 3,000 | **79.4% ± 11.6%** | 82.6% (11.4%) | `[79.0%, 79.8%]` | 47.0% | 0.0% |
| **TEMPORAL_WINDOW_MASKING** | 40% | 3,000 | **59.7% ± 13.8%** | 60.1% (16.0%) | `[59.2%, 60.2%]` | 4.0% | 0.0% |
| **RANDOM_EDGE_MASKING** | 5% | 3,000 | **95.5% ± 6.7%** | 97.6% (5.5%) | `[95.2%, 95.7%]` | 98.1% | 0.0% |
| **RANDOM_EDGE_MASKING** | 10% | 3,000 | **90.5% ± 9.7%** | 92.8% (9.7%) | `[90.2%, 90.9%]` | 92.0% | 0.0% |
| **RANDOM_EDGE_MASKING** | 20% | 3,000 | **80.2% ± 13.4%** | 82.3% (15.1%) | `[79.8%, 80.7%]` | 0.5% | 0.0% |
| **RANDOM_EDGE_MASKING** | 40% | 3,000 | **60.1% ± 16.7%** | 61.1% (20.3%) | `[59.5%, 60.7%]` | 0.0% | 0.0% |
| **UNMAPPED_ENDPOINT_MASKING**| 5% | 3,000 | **95.5% ± 6.6%** | 97.7% (5.5%) | `[95.3%, 95.8%]` | 98.2% | 0.0% |
| **UNMAPPED_ENDPOINT_MASKING**| 10% | 3,000 | **90.6% ± 9.7%** | 92.9% (9.8%) | `[90.2%, 91.0%]` | 92.1% | 0.0% |
| **UNMAPPED_ENDPOINT_MASKING**| 20% | 3,000 | **80.6% ± 13.3%** | 82.5% (15.0%) | `[80.2%, 81.1%]` | 2.5% | 0.0% |
| **UNMAPPED_ENDPOINT_MASKING**| 40% | 3,000 | **60.9% ± 17.1%** | 61.4% (20.6%) | `[60.2%, 61.5%]` | 1.8% | 0.0% |

---

## 4. Key Scientific & Operational Conclusions

1. **Structured Missingness Destroys Relational Context:**
   - Standard academic evaluations that assume random edge missingness underestimate network vulnerability by a factor of **$3.5\times$** compared to volume-biased masking.
   - In money laundering investigations, illicit actors deliberately concentrate high-value layering flows through specific gateway counterparties. If these counterparties are unobserved due to inter-bank blind spots, the investigator loses over half of the account's economic throughput.
2. **Actionable Sensitivity for Triage:**
   - High-risk accounts with low graph robustness (e.g., volume retention $< 40\%$ under 10% degree drop) should automatically trigger prioritized inter-bank verification queries (`ACT-EXTERNAL-02`).
   - MULE-X equips the investigator with this sensitivity metric directly inside the workbench side panel.
