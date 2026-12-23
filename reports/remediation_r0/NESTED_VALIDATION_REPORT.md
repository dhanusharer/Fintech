# MULE-X — Remediation R0 Nested Validation Report

## 1. Executive Summary
Remediation R0 implemented a strictly leak-free, 2-level nested cross-validation engine under `src/research_engine/nested_v3/` ([nested_runner.py](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/nested_runner.py)) with all outputs isolated to [output/research_v3_nested/](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/metrics_v3_pilot.json) and `models/research_v3_nested/`. Historical Protocol A results (`output/research_v2/`) and all `11/11` protected artifacts remain completely untouched.

---

## 2. Leakage Vectors Eliminated (`7/7` Addressed)

| Leakage Vector (Protocol A Audit) | Remediation R0 Implementation | Verification Proof |
|---|---|---|
| 1. Outer `va` early stopping (`eval_set=[(X_va, y_va)]`) | [base_estimators.py](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/base_estimators.py#L25-L130): Customer-grouped inner validation slice (`StratifiedGroupKFold`, ~16.7% of `tr`) selects `best_iteration` (`* 1.1`), then refits on `100%` `tr` with fixed trees (`eval_set=None` on `va`). | `test_tree_early_stopping_va_label_flip_invariance` (`PASS`, `diff == 0.0`) |
| 2. Module N & O outer/inner separation | [fold_ops.py](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/fold_ops.py#L89-L260): Fitted per outer fold on `tr_m`, and recomputed cleanly per inner split `(itr -> iva)` inside E10/E5d. | `test_module_n_and_o_va_label_and_feature_invariance` (`PASS`, `diff == 0.0`) |
| 3. `E10` non-grouped `cv=3` & 1-level OOF stacking | [nested_runner.py](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/nested_runner.py#L280-L370): 2-level nested cross-fitting over logit-transformed inner OOFs with `GroupKFold(3)` meta-CV. | `test_cleanlab_and_nested_stack_calibration_threshold_isolation` (`PASS`, `diff < 1e-12`) |
| 4. `E11` global transductive rank averaging | Formally excluded (`EXCLUDED_FROM_STANDARD_DEPLOYMENT_COMPARISON_DUE_TO_TRANSDUCTIVE_COHORT_DEPENDENCE`). | Logged cleanly in `metrics_v3_pilot.json` |
| 5. `E5d` Cleanlab indirect `va` leakage & post-cutoff weights | `find_label_issues` runs strictly on `tr_m` inner-OOF predictions (`in_oof_lgb`); post-cutoff predictive downweighting removed (`post_cutoff_weighting_applied=false`). | [cleanlab_manifest_v3.json](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/manifests/cleanlab_manifest_v3.json) |
| 6. Full-cohort unsupervised feature pruning | [fold_ops.py](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/src/research_engine/nested_v3/fold_ops.py#L27-L53): `fold_strict_prune` fits constant (`std <= 1e-8`) & collinearity (`|r| > 0.992`) per fold solely on `tr_m`. | `test_fold_specific_pruning_va_isolation` (`PASS`) |
| 7. Calibration & threshold evaluation leakage | Isotonic/Platt calibrators and `f1_fold_honest` thresholds fit solely on `tr_m` inner-OOF and evaluate untouched `va_m`. | `test_cleanlab_and_nested_stack_calibration_threshold_isolation` (`PASS`) |

---

## 3. Corrected 5,000-Account Nested Pilot Telemetry ([metrics_v3_pilot.json](file:///C:/Users/DHANUSH%20A%20G/Desktop/AML-Mule-Detection-main%20(1)/AML-Mule-Detection-main/output/research_v3_nested/metrics_v3_pilot.json))

- **Cohort & Customer Grouping:** `5,000` accounts (`650` positives = `13.00%` oversampled pilot prevalence vs `2.7921%` full corpus; `4,987` unique `customer_id`s; `0` cross-fold leaks).
- **Positives per Fold:** `{Fold 1: 132, Fold 2: 139, Fold 3: 118, Fold 4: 124, Fold 5: 137}`.
- **Execution Telemetry:** Total runtime **`1,597.11s`**, Peak RSS **`1.577 GiB`**.

| Experiment (Strictly Outer-Untouched Evaluation) | Feats/Fold | ROC-AUC | PR-AUC | Brier | ECE | Fixed F1@0.50 | Fixed F1@0.46 | Fold-Honest F1 | Bias UB F1 (Do Not Use) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E0_nested_128_lgb` | 128 | `0.952186` | `0.886022` | `0.030699` | `0.012025` | `0.861660` | `0.855356` | `0.856235` | `0.861660` |
| `E3_nested_flow_ch_geo_bal` | 547 | **`0.962058`** | `0.906129` | `0.021861` | `0.008310` | `0.900482` | `0.900080` | `0.898058` | `0.902498` |
| `E4a_nested_static_graph` | 781 | `0.959103` | `0.904874` | `0.021765` | `0.007988` | `0.902811` | `0.903277` | `0.897106` | `0.904153` |
| `E4a_plus_modN_nested_lgb` | 806 | `0.958889` | `0.906972` | `0.021761` | `0.008561` | `0.903382` | `0.902967` | `0.901046` | `0.903692` |
| `E4b_nested_static_plus_NO` | 821 | `0.960775` | `0.905624` | `0.021438` | `0.008622` | `0.905145` | `0.903846` | `0.902341` | `0.905145` |
| `E5a_nested_pruned_lgb` | 679–684 | `0.955775` | `0.904205` | `0.021677` | `0.008295` | `0.901046` | `0.901205` | `0.901771` | `0.903785` |
| `E5d_nested_cleanlab_lgb` | 679–684 | `0.960283` | **`0.909642`** | `0.020956` | `0.009849` | `0.908213` | `0.907631` | `0.904724` | `0.909672` |
| `E6_nested_pruned_xgb` | 679–684 | `0.950211` | `0.899010` | `0.031805` | `0.072460` | `0.899605` | `0.895522` | `0.894528` | `0.901431` |
| `E7_nested_pruned_cb` | 679–684 | `0.955101` | `0.906871` | `0.031143` | `0.063866` | `0.875569` | `0.870023` | `0.899112` | `0.900322` |
| `E8_nested_pruned_et` | 679–684 | `0.951023` | `0.897048` | `0.038891` | `0.074626` | `0.830216` | `0.816643` | `0.889066` | `0.893344` |
| `E9a_nested_pruned_mlp` | 679–684 | `0.946598` | `0.883679` | `0.026233` | `0.021574` | `0.884956` | `0.884093` | `0.880321` | `0.885852` |
| `E9b_conserved_transformer_ref` | 1 | `0.953068` | `0.903455` | `0.020082` | `0.018105` | `0.917342` | `0.917342` | `0.917342` | `0.918086` |
| `E10_nested_tabular_stack` | 5 | `0.953261` | `0.899450` | `0.021462` | `0.006882` | `0.907916` | `0.907631` | **`0.908360`** | `0.908507` |
| `E10b_nested_plus_conserved_tx` | 6 | `0.953950` | `0.904205` | **`0.018435`** | `0.006123` | `0.920712` | `0.921584` | **`0.922338`** | `0.923817` |
| `E12_isotonic_nested_lgb` | 1 | `0.953202` | `0.898525` | `0.021933` | **`0.004097`** | `0.902913` | `0.902913` | `0.901679` | `0.902913` |
| `E12b_platt_nested_stack` | 1 | `0.952697` | `0.901609` | `0.021314` | **`0.004229`** | `0.906752` | `0.908800` | `0.906752` | `0.909528` |

---

## 4. Test Suite Verification (`64/64` Passing)
- `.\.venv-research\Scripts\python.exe -m pytest tests/research_engine/ -v` → **`12 passed`** (`test_pilot_and_leakage.py`: 5, `test_r0_nested_leakage.py`: 7 adversarial leakage/reproducibility tests).
- `.\.venv-phase3\Scripts\python.exe -m pytest ...` (7 offline core & phase regression suites) → **`50 passed`**.
- `.\.venv-phase2b\Scripts\python.exe -m pytest tests/test_phase2c_transformer_diagnostics.py` → **`2 passed`**.
