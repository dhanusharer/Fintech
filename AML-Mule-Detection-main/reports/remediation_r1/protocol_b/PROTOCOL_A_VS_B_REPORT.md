# MULE-X — Protocol A (Full-Horizon) vs. Protocol B (Pre-Alert) Comparative Evaluation

> [!IMPORTANT]
> **Apples-to-Apples Methodological Basis:** Every delta reported below compares **Protocol A (R2 strictly inner-OOF thresholded nested results)** against **Protocol B (strict pre-alert censoring + R2 inner-OOF thresholded nested results)** on the **exact common cohort of 95,876 accounts (`2,484` positives, `93,392` negative controls, `95,607` customer clusters)** using paired customer-cluster bootstrapping (`B = 1,000`). Both `pa_full_96091` and `pa_common_95876` are shown to separate cohort exclusion effects (`215` excluded accounts: `154 POS_OPEN_AFTER_FLAG_DATE`, `45 POS_ZERO_PRE_FLAG_TXNS`, `16 NEG_ZERO_PRE_CUTOFF_TXNS`) from pure pre-alert censoring effects.

---

## 1. Cohorts & Effect Decomposition (`96,091` -> `95,876`)

Comparing full-population Protocol A (`96,091` accounts) against common-cohort Protocol A (`95,876` accounts) isolates the impact of removing the `215` accounts (`199` positives, `16` negatives) that have zero observable pre-cutoff history:

- For `E10_nested_tabular_stack`, moving from `pa_full_96091` (`ROC-AUC 0.952081`, `PR-AUC 0.769573`, `F1_FH_R2 0.857917`) to `pa_common_95876` (`ROC-AUC 0.948472`, `PR-AUC 0.754244`, `F1_FH_R2 0.849932`) already accounts for **`-0.003609` ROC-AUC**, **`-0.015329` PR-AUC**, and **`-0.007985` `F1_FH`**.
- The **remaining delta** (`pa_common_95876` -> `pb_eligible_95876`) measures the **true pre-alert signal difference** caused by removing post-flag transactions, full-horizon graph links, `account_status`/`freeze_date`/update timestamps, and end-of-extract snapshot average balances.

---

## 2. Full 13-Model Common-Cohort Comparison (`n = 95,876`)

| Experiment (PA / PB) | PA Full (`96,091`) AUC / AP / F1 | PA Common (`95,876`) AUC / AP / `F1_FH` | PB Eligible (`95,876`) AUC / AP / `F1_FH` | Paired `Δ` (PB − PA Common) AUC / AP / `F1_FH` |
| :--- | :--- | :--- | :--- | :--- |
| **`E0`** Baseline (`84` vs `128`) | `0.950893` / `0.732204` / `0.789379` | `0.947316` / `0.717728` / `0.778355` | `0.936238` / `0.683328` / `0.759248` | `-0.011078` / `-0.034400` / **`-0.019107`** |
| **`E3`** Flow+Ch+Geo+Bal | `0.955786` / `0.756376` / `0.846707` | `0.952520` / `0.741588` / `0.838585` | `0.944850` / `0.707059` / `0.777936` | `-0.007670` / `-0.034529` / `-0.060649` |
| **`E4a`** Static + Graph | `0.953794` / `0.770869` / `0.852133` | `0.950338` / `0.756489` / `0.843252` | `0.944725` / **`0.708580`** / `0.785323` | `-0.005613` / `-0.047909` / `-0.057929` |
| **`E4b`** Full + Module N/O | `0.952075` / `0.774150` / `0.851992` | `0.948481` / `0.759527` / `0.843574` | `0.943177` / `0.701751` / `0.779421` | `-0.005304` / `-0.057776` / `-0.064153` |
| **`E5a`** Pruned LightGBM | `0.954228` / `0.763671` / `0.850402` | `0.950798` / `0.748584` / `0.841499` | `0.942348` / `0.704704` / `0.783800` | `-0.008450` / `-0.043880` / `-0.057699` |
| **`E5d`** Cleanlab LightGBM | **`0.955908`** / `0.779407` / `0.857194` | **`0.952608`** / `0.765885` / `0.848485` | `0.935985` / `0.707873` / `0.790679` | `-0.016623` / `-0.058012` / `-0.057806` |
| **`E6`** Pruned XGBoost | `0.955501` / **`0.783941`** / `0.848375` | `0.952167` / **`0.769324`** / `0.840124` | `0.936493` / `0.701007` / `0.773274` | `-0.015674` / `-0.068317` / `-0.066850` |
| **`E7`** Pruned CatBoost | `0.953607` / `0.781099` / `0.847795` | `0.950119` / `0.765344` / `0.839036` | **`0.946255`** / `0.701596` / `0.773546` | `-0.003864` / `-0.063748` / `-0.065490` |
| **`E8`** Pruned ExtraTrees | `0.953213` / `0.764247` / `0.842412` | `0.949768` / `0.749648` / `0.833856` | `0.942091` / `0.686117` / `0.760874` | `-0.007677` / `-0.063531` / `-0.072982` |
| **`E9a`** Pruned MLP (CUDA) | `0.950102` / `0.765242` / `0.838391` | `0.946446` / `0.750482` / `0.830352` | `0.934615` / `0.696727` / `0.766694` | `-0.011831` / `-0.053755` / `-0.063658` |
| **`E10`** Nested Tabular Stack | `0.952081` / `0.769573` / **`0.857917`** | `0.948472` / `0.754244` / **`0.849932`** | `0.945242` / `0.707974` / **`0.792344`** | **`-0.003230`** / `-0.046270` / `-0.057588` |
| **`E12`** Isotonic LightGBM | `0.952643` / `0.769441` / `0.848787` | `0.949085` / `0.753751` / `0.839785` | `0.942022` / `0.703494` / `0.783872` | `-0.007063` / `-0.050257` / `-0.055913` |
| **`E12b`** Platt Nested Stack | `0.952218` / `0.770802` / `0.857195` | `0.948618` / `0.755577` / `0.848921` | `0.945257` / `0.707920` / `0.792173` | `-0.003361` / `-0.047657` / `-0.056748` |

*(Un-censored Protocol A frozen Transformer `E9b` common-cohort reference: `ROC-AUC = 0.947790`, `PR-AUC = 0.751268`, `F1_050 = 0.853161`; excluded from Protocol B training comparison.)*

---

## 3. Paired Customer-Cluster Bootstrap Uncertainty (`PB − PA Common`, `B = 1,000`)

| Model | `ΔROC-AUC` Mean [95% CI] | `ΔPR-AUC` Mean [95% CI] | `ΔF1_FH` Mean [95% CI] |
| :--- | :--- | :--- | :--- |
| `E0` Baseline | `-0.011043` [`-0.016003`, `-0.005999`] | `-0.034223` [`-0.050867`, `-0.017734`] | `-0.018842` [`-0.030385`, `-0.007182`] |
| `E3` Flow+Ch+Geo+Bal | `-0.007603` [`-0.011788`, `-0.003866`] | `-0.034397` [`-0.049414`, `-0.019545`] | `-0.060547` [`-0.070393`, `-0.051545`] |
| `E4a` Static+Graph | `-0.005706` [`-0.009890`, `-0.001426`] | `-0.047492` [`-0.062280`, `-0.032480`] | `-0.057644` [`-0.066410`, `-0.048899`] |
| `E5d` Cleanlab LGB | `-0.016643` [`-0.022956`, `-0.010487`] | `-0.057211` [`-0.074890`, `-0.040415`] | `-0.057524` [`-0.065668`, `-0.049373`] |
| `E7` CatBoost | `-0.003883` [`-0.008017`, `+0.000096`] | `-0.063159` [`-0.077608`, `-0.049050`] | `-0.065243` [`-0.075125`, `-0.056186`] |
| **`E10` Nested Stack** | **`-0.003219`** [`-0.006779`, `+0.000365`] | `-0.045621` [`-0.062410`, `-0.029030`] | **`-0.057282`** [`-0.065852`, `-0.048581`] |
| **`E12b` Platt Stack** | **`-0.003361`** [`-0.007048`, `+0.000219`] | `-0.047022` [`-0.063831`, `-0.030501`] | **`-0.056372`** [`-0.065043`, `-0.047747`] |

---

## 4. Error-Shift & Signal Attribution Analysis (`pa_vs_pb_comparison.json`)

Why does `E3..E10` experience a ~`-0.056` to `-0.064` `F1_FH` drop between Protocol A and Protocol B while global ranking (`ROC-AUC`) on **`E10`** (`-0.003230`, 95% CI crosses zero) and **`E7`** (`-0.003864`, 95% CI crosses zero) barely degrades?

1. **Snapshot Enforcement & Post-Flag Censoring Impact on Precision/Recall Balance:**
   - In `Protocol A`, `E10` benefited from `account_status`/`freeze_date` (`frozen = 49.1%` pos vs `4.5%` neg in raw extract) and post-cutoff KYC/mobile update snapshots (`last_kyc_date`: `41.8%` pos vs `13.7%` neg post-cutoff overwrite asymmetry) plus full-horizon balance snapshots, pushing recall on common-cohort `E10` to `0.881240` (`TP = 2,189`, `FN = 295`, `FP = 478`).
   - In `Protocol B`, those post-outcome markers are completely removed: false positives actually **decrease** (`478 -> 450`; precision `0.820772 -> 0.810526`), while `TP` drops from `2,189` to `1,925` (`recall = 0.774960`, `FN = 559`).

2. **Account-Level Error Shift Decomposition (`95,876` Common Cohort):**

| Category | `E10_pb_nested_tabular_stack` | `E5d_pb_cleanlab_lgb` |
| :--- | :---: | :---: |
| `tp_both_pa_and_pb` (Detected pre-alert AND post-alert) | `1,911` | `1,912` |
| `tp_pa_only_missed_in_pb` (Signal dependent on post-alert/snapshot info) | `278` | `272` |
| `tp_pb_only_missed_in_pa` (Detected strictly pre-alert when horizon noise removed) | `14` | `22` |
| `fn_missed_by_both` | `281` | `278` |
| `fp_both_pa_and_pb` | `383` | `395` |
| `fp_pa_only` (Eliminated in PB) | `95` | `85` |
| `fp_pb_only` (New PB false positives) | `67` | `79` |

3. **Conclusion on Realistic Deployment Readiness:**
   - **ROC-AUC retention is `99.66%`** on `E10` (`0.945242` vs `0.948472`, bootstrap 95% CI includes zero), proving that true pre-alert behavioural and graph rankings remain strong without enforcement leakage.
   - **Pre-alert `PR-AUC` (`0.707974`) and `F1_FH` (`0.792344`) represent the honest production target** for alert triage prior to freeze actions, whereas Protocol A's `0.8499` `F1_FH` overstates pre-alert operational recall by **`~5.76` F1 points** (`~10.6` recall points) because Protocol A accesses post-flag transactions, full-horizon snapshots, and account-freeze state.
