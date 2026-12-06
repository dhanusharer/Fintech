"""
src/research_engine/nested_v3/nested_runner.py
Strict 2-Level Nested Cross-Validation & Zero-Leakage Evaluation Engine (Remediation R0).

Guarantees for every outer fold `f`:
  1. Zero access to outer `va` labels in feature pruning, Module N/O, early stopping,
     Cleanlab sample weighting, meta-stacking, calibration, or threshold selection.
  2. Base trees (LightGBM, XGBoost, CatBoost) select iterations via an inner customer-grouped
     split drawn solely from outer `tr`, then refit on 100% of `tr`.
  3. E10 nested stacking generates base inner-OOF meta features via inner StratifiedGroupKFold
     inside outer `tr` (including inner-isolated pruning & inner-isolated Module N/O) and
     fits LogisticRegressionCV with GroupKFold(3).
  4. E5d Cleanlab weighting computes find_label_issues solely on inner-OOF predictions of outer `tr`,
     with zero post-cutoff flag-date predictive downweighting.
  5. Calibration & F1 thresholding fit strictly on outer `tr` inner-OOF and evaluate untouched `va`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import gc
import json
import time
from typing import Any, Dict, List, Tuple

from cleanlab.filter import find_label_issues
import duckdb
import joblib
import numpy as np
import pandas as pd
import psutil
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from src.research_engine.audit.baseline_and_forensics import best_f1_over_grid, compute_ece
from src.research_engine.nested_v3.base_estimators import (
    fit_predict_cb_nested,
    fit_predict_et_nested,
    fit_predict_lgb_nested,
    fit_predict_mlp_nested,
    fit_predict_xgb_nested,
)
from src.research_engine.nested_v3.config_v3 import (
    ACCOUNTS_ADD_PATH,
    ACCOUNTS_PATH,
    EVAL_V2_OOF_PATH,
    GRAPH_V1_DIR,
    LEGACY_MODELS_DIR,
    LEGACY_V4_FEATURES_PATH,
    N_SPLITS,
    RANDOM_SEED,
    RESEARCH_OUTPUT_DIR,
    V3_FOLD_NO_DIR,
    V3_MANIFEST_DIR,
    V3_MODELS_DIR,
    V3_OUTPUT_DIR,
    V5_FEATURES_DIR,
    ensure_v3_dirs,
)
from src.research_engine.nested_v3.fold_ops import (
    _safe_inner_group_splits,
    build_fold_no_split,
    fold_strict_prune,
)


def _to_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5))


def _summarize_nested_predictions(
    y: np.ndarray,
    oof_va: np.ndarray,
    fold_arr: np.ndarray,
    tr_inner_oofs: Dict[int, Tuple[np.ndarray, np.ndarray]] | None,
    elapsed_s: float,
    *,
    feature_counts_per_fold: List[int],
    best_iters_per_fold: List[int] | None = None,
) -> Dict[str, Any]:
    """
    Report strictly separated unbiased metrics (Fixed @0.50, Fixed @0.46, Fold-Honest F1
    where threshold is selected strictly inside each outer training fold) alongside
    full-OOF upper-bound F1 explicitly tagged as non-deployable upper bound.
    """
    p50 = (oof_va >= 0.50).astype(np.int32)
    p46 = (oof_va >= 0.46).astype(np.int32)

    pred_fh = np.zeros(len(y), dtype=np.int32)
    fh_ths: List[float] = []
    per_fold: List[Dict[str, Any]] = []

    for idx_f, f_id in enumerate(sorted(np.unique(fold_arr).tolist())):
        tr_m = fold_arr != f_id
        va_m = fold_arr == f_id
        if tr_inner_oofs is not None and f_id in tr_inner_oofs:
            y_src, p_src = tr_inner_oofs[f_id]
        else:
            y_src, p_src = y[tr_m], oof_va[tr_m]

        th_tr = float(best_f1_over_grid(y_src, p_src)["best_threshold"])
        fh_ths.append(round(th_tr, 2))
        va_pred_fh = (oof_va[va_m] >= th_tr).astype(np.int32)
        pred_fh[va_m] = va_pred_fh
        va_pred_50 = (oof_va[va_m] >= 0.50).astype(np.int32)
        per_fold.append(
            {
                "fold_id": int(f_id),
                "va_n": int(va_m.sum()),
                "va_pos": int(y[va_m].sum()),
                "feature_count": int(feature_counts_per_fold[idx_f]) if idx_f < len(feature_counts_per_fold) else int(feature_counts_per_fold[0]),
                "roc_auc": round(float(roc_auc_score(y[va_m], oof_va[va_m])), 6),
                "pr_auc": round(float(average_precision_score(y[va_m], oof_va[va_m])), 6),
                "brier": round(float(brier_score_loss(y[va_m], oof_va[va_m])), 6),
                "ece_10bin": round(compute_ece(y[va_m], oof_va[va_m]), 6),
                "f1_fixed_050": round(float(f1_score(y[va_m], va_pred_50, zero_division=0)), 6),
                "f1_fold_honest": round(float(f1_score(y[va_m], va_pred_fh, zero_division=0)), 6),
                "tr_tuned_threshold": round(th_tr, 2),
                "best_iter": int(best_iters_per_fold[idx_f]) if best_iters_per_fold else None,
            }
        )

    oof_upper = best_f1_over_grid(y, oof_va)
    aucs = [r["roc_auc"] for r in per_fold]
    aps = [r["pr_auc"] for r in per_fold]
    return {
        "feature_count_summary": sorted(set(feature_counts_per_fold)),
        "roc_auc": round(float(roc_auc_score(y, oof_va)), 6),
        "pr_auc": round(float(average_precision_score(y, oof_va)), 6),
        "brier": round(float(brier_score_loss(y, oof_va)), 6),
        "ece_10bin": round(compute_ece(y, oof_va), 6),
        "f1_fixed_050": round(float(f1_score(y, p50, zero_division=0)), 6),
        "prec_fixed_050": round(float(precision_score(y, p50, zero_division=0)), 6),
        "rec_fixed_050": round(float(recall_score(y, p50, zero_division=0)), 6),
        "f1_fixed_046": round(float(f1_score(y, p46, zero_division=0)), 6),
        "f1_fold_honest": round(float(f1_score(y, pred_fh, zero_division=0)), 6),
        "prec_fold_honest": round(float(precision_score(y, pred_fh, zero_division=0)), 6),
        "rec_fold_honest": round(float(recall_score(y, pred_fh, zero_division=0)), 6),
        "fold_honest_thresholds": fh_ths,
        "oof_opt_threshold_BIASED_UPPER_BOUND": oof_upper["best_threshold"],
        "f1_oof_tuned_BIASED_UPPER_BOUND": oof_upper["f1"],
        "fold_roc_auc_mean": round(float(np.mean(aucs)), 6),
        "fold_roc_auc_std": round(float(np.std(aucs, ddof=1)), 6),
        "fold_pr_auc_mean": round(float(np.mean(aps)), 6),
        "fold_pr_auc_std": round(float(np.std(aps, ddof=1)), 6),
        "per_fold": per_fold,
        "runtime_s": round(elapsed_s, 2),
    }


def _customer_cluster_bootstrap(
    y: np.ndarray,
    groups: np.ndarray,
    e0_prob: np.ndarray,
    candidates: Dict[str, np.ndarray],
    *,
    n_boot: int = 500,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Paired customer-cluster bootstrap CIs over leakage-free outer predictions."""
    rng = np.random.default_rng(seed)
    cust_codes, _ = pd.factorize(groups)
    n_cust = int(cust_codes.max() + 1)
    deltas = {k: {"auc": [], "ap": []} for k in candidates}
    for _ in range(n_boot):
        drawn = rng.integers(0, n_cust, size=n_cust)
        mult = np.bincount(drawn, minlength=n_cust)
        rw = mult[cust_codes]
        nz = rw > 0
        yw, ww = y[nz], rw[nz]
        auc0 = roc_auc_score(yw, e0_prob[nz], sample_weight=ww)
        ap0 = average_precision_score(yw, e0_prob[nz], sample_weight=ww)
        for k, pk in candidates.items():
            deltas[k]["auc"].append(float(roc_auc_score(yw, pk[nz], sample_weight=ww) - auc0))
            deltas[k]["ap"].append(float(average_precision_score(yw, pk[nz], sample_weight=ww) - ap0))

    summary = {}
    for k, d in deltas.items():
        da = np.asarray(d["auc"])
        dp = np.asarray(d["ap"])
        summary[k] = {
            "n_boot": int(n_boot),
            "n_customer_clusters": int(n_cust),
            "delta_auc_mean": round(float(da.mean()), 6),
            "delta_auc_ci95": [round(float(np.percentile(da, 2.5)), 6), round(float(np.percentile(da, 97.5)), 6)],
            "bootstrap_prop_auc_gt_e0": round(float((da > 0).mean()), 4),
            "delta_ap_mean": round(float(dp.mean()), 6),
            "delta_ap_ci95": [round(float(np.percentile(dp, 2.5)), 6), round(float(np.percentile(dp, 97.5)), 6)],
            "bootstrap_prop_ap_gt_e0": round(float((dp > 0).mean()), 4),
            "methodology_note": "Customer-cluster bootstrap confidence interval & empirical exceedance proportion (NOT a parametric p-value).",
        }
    return summary


def run_nested_pilot_v3(*, max_outer_folds: int = N_SPLITS, n_boot: int = 500) -> Dict[str, Any]:
    """
    Execute the strictly nested, leakage-eliminated R0 validation on the 5,000-account group-aware cohort.
    Never modifies historical Protocol A outputs or runs Protocol B / Optuna.
    """
    ensure_v3_dirs()
    t_start = time.perf_counter()
    proc = psutil.Process()
    peak_rss_gib = proc.memory_info().rss / (1024 ** 3)

    pilot_cohort = pd.read_parquet(RESEARCH_OUTPUT_DIR / "pilot_5000_cohort.parquet")[["account_id", "customer_id", "is_mule", "fold_id"]]
    static_df = pd.read_parquet(V5_FEATURES_DIR / "pilot_candidate_matrix_pa.parquet")
    v4_df = pd.read_parquet(LEGACY_V4_FEATURES_PATH)
    clean_128 = joblib.load(LEGACY_MODELS_DIR / "feature_cols.pkl")
    eval_v2 = pd.read_parquet(EVAL_V2_OOF_PATH)[["account_id", "temporal_transformer_score"]]

    accts_meta = pd.read_parquet(ACCOUNTS_PATH, columns=["account_id", "branch_code", "product_code", "product_family"])
    accts_add = pd.read_parquet(ACCOUNTS_ADD_PATH, columns=["account_id", "scheme_code"])

    base = (
        pilot_cohort.merge(static_df, on="account_id", how="inner")
        .merge(v4_df[["account_id"] + clean_128], on="account_id", how="inner")
        .merge(accts_meta, on="account_id", how="left")
        .merge(accts_add, on="account_id", how="left")
        .merge(eval_v2, on="account_id", how="left")
        .sort_values("account_id")
        .reset_index(drop=True)
    )

    con = duckdb.connect()
    edges_p = (GRAPH_V1_DIR / "edges.parquet").as_posix()
    edges_df = con.execute(f"SELECT account_id, counterparty_id, gross_amount::DOUBLE AS vol FROM read_parquet('{edges_p}')").df()
    con.close()
    edges_df = edges_df[edges_df["account_id"].isin(set(base["account_id"]))].copy()

    y = base["is_mule"].to_numpy(dtype=np.int32)
    fold_arr = base["fold_id"].to_numpy(dtype=np.int32)
    groups = base["customer_id"].astype(str).to_numpy()
    assert int((base.groupby("customer_id")["fold_id"].nunique() > 1).sum()) == 0, "Customer group overlap across folds!"

    all_v5_static = [c for c in static_df.columns if c != "account_id"]
    grp_txn = [c for c in all_v5_static if c.startswith(("ma_", "mc_", "me_"))]
    grp_tmp = [c for c in all_v5_static if c.startswith("mb_")]
    grp_phys = [c for c in all_v5_static if c.startswith(("md_", "mi_", "mj_", "mk_"))]
    cols_e3 = list(clean_128) + grp_txn + grp_tmp + grp_phys
    cols_e4a = list(clean_128) + all_v5_static
    num_cols_for_n = [c for c in all_v5_static if pd.api.types.is_numeric_dtype(base[c])]

    model_keys = [
        "E0_nested_128_lgb",
        "E3_nested_flow_ch_geo_bal",
        "E4a_nested_static_graph",
        "E4a_plus_modN_nested_lgb",
        "E4b_nested_static_plus_NO",
        "E5a_nested_pruned_lgb",
        "E5d_nested_cleanlab_lgb",
        "E6_nested_pruned_xgb",
        "E7_nested_pruned_cb",
        "E8_nested_pruned_et",
        "E9a_nested_pruned_mlp",
        "E9b_conserved_transformer_ref",
        "E10_nested_tabular_stack",
        "E10b_nested_plus_conserved_tx",
        "E12_isotonic_nested_lgb",
        "E12b_platt_nested_stack",
    ]
    oof_preds: Dict[str, np.ndarray] = {k: np.zeros(len(y), dtype=np.float64) for k in model_keys}
    tr_inner_oofs: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]] = {
        k: {} for k in ["E5a_nested_pruned_lgb", "E6_nested_pruned_xgb", "E7_nested_pruned_cb", "E8_nested_pruned_et", "E9a_nested_pruned_mlp", "E10_nested_tabular_stack"]
    }
    feat_counts: Dict[str, List[int]] = {k: [] for k in model_keys}
    best_iters: Dict[str, List[int]] = {"E0": [], "E5a": [], "E5d": [], "E6": [], "E7": []}
    timings: Dict[str, float] = {k: 0.0 for k in model_keys}

    no_manifests: List[Dict[str, Any]] = []
    pruning_manifests: List[Dict[str, Any]] = []
    cleanlab_manifests: List[Dict[str, Any]] = []
    stack_meta_weights: List[Dict[str, Any]] = []
    trained_bundle: Dict[str, Any] = {"fold_lgb_e5a": [], "fold_meta": [], "fold_kept_cols": {}}

    oof_preds["E9b_conserved_transformer_ref"][:] = base["temporal_transformer_score"].fillna(0.0).to_numpy(dtype=np.float64)
    feat_counts["E9b_conserved_transformer_ref"] = [1] * N_SPLITS

    fold_ids = sorted(np.unique(fold_arr).tolist())[:max_outer_folds]

    for fold in fold_ids:
        tr_m = fold_arr != fold
        va_m = fold_arr == fold
        y_tr, g_tr = y[tr_m], groups[tr_m]

        # 1. E0, E3, E4a strictly isolated
        for eid, cols in [("E0_nested_128_lgb", clean_128), ("E3_nested_flow_ch_geo_bal", cols_e3), ("E4a_nested_static_graph", cols_e4a)]:
            t0 = time.perf_counter()
            X_tr_c = base.loc[tr_m, cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            X_va_c = base.loc[va_m, cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            vp, _, n_it = fit_predict_lgb_nested(X_tr_c, y_tr, g_tr, X_va_c, seed=RANDOM_SEED)
            oof_preds[eid][va_m] = vp
            feat_counts[eid].append(len(cols))
            timings[eid] += time.perf_counter() - t0
            if eid == "E0_nested_128_lgb":
                best_iters["E0"].append(n_it)

        # 2. Outer-Fold Module N & O strictly fitted on tr_m ONLY
        t_no = time.perf_counter()
        no_tr, no_va, no_prov = build_fold_no_split(base, num_cols_for_n, edges_df, tr_m, va_m, y_tr, g_tr, seed=RANDOM_SEED)
        no_prov["outer_fold"] = int(fold)
        no_manifests.append(no_prov)
        no_all = pd.concat([no_tr, no_va], ignore_index=True)
        no_all.to_parquet(V3_FOLD_NO_DIR / f"fold_{fold}.parquet", index=False)

        n_cols = no_prov["n_cols"]
        o_cols = no_prov["o_cols"]
        no_tr_idx = no_tr.set_index("account_id").loc[base.loc[tr_m, "account_id"]]
        no_va_idx = no_va.set_index("account_id").loc[base.loc[va_m, "account_id"]]

        tr_full_df = pd.concat([base.loc[tr_m, cols_e4a].reset_index(drop=True), no_tr_idx.reset_index(drop=True)], axis=1)
        va_full_df = pd.concat([base.loc[va_m, cols_e4a].reset_index(drop=True), no_va_idx.reset_index(drop=True)], axis=1)

        # Evaluate E4a + Module N only vs E4b (+N+O)
        t0 = time.perf_counter()
        cols_en = cols_e4a + n_cols
        vp_en, _, _ = fit_predict_lgb_nested(
            tr_full_df[cols_en].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32),
            y_tr,
            g_tr,
            va_full_df[cols_en].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32),
            seed=RANDOM_SEED,
        )
        oof_preds["E4a_plus_modN_nested_lgb"][va_m] = vp_en
        feat_counts["E4a_plus_modN_nested_lgb"].append(len(cols_en))
        timings["E4a_plus_modN_nested_lgb"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        cols_e4b = cols_e4a + n_cols + o_cols
        vp_4b, _, _ = fit_predict_lgb_nested(
            tr_full_df[cols_e4b].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32),
            y_tr,
            g_tr,
            va_full_df[cols_e4b].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32),
            seed=RANDOM_SEED,
        )
        oof_preds["E4b_nested_static_plus_NO"][va_m] = vp_4b
        feat_counts["E4b_nested_static_plus_NO"].append(len(cols_e4b))
        timings["E4b_nested_static_plus_NO"] += (time.perf_counter() - t0) + (time.perf_counter() - t_no)

        # 3. Outer Fold-Strict Pruning (strictly on tr_full_df)
        pr_info = fold_strict_prune(tr_full_df, cols_e4b, protected_cols=clean_128, corr_threshold=0.992, seed=RANDOM_SEED)
        pr_info["outer_fold"] = int(fold)
        pruning_manifests.append(pr_info)
        kept = pr_info["kept_cols"]
        trained_bundle["fold_kept_cols"][int(fold)] = kept

        X_tr_p = tr_full_df[kept].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        X_va_p = va_full_df[kept].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)

        # 4. Train outer base estimators strictly on tr_m -> va_m
        t0 = time.perf_counter()
        va_lgb, m_lgb, it_lgb = fit_predict_lgb_nested(X_tr_p, y_tr, g_tr, X_va_p, seed=RANDOM_SEED)
        timings["E5a_nested_pruned_lgb"] += time.perf_counter() - t0
        oof_preds["E5a_nested_pruned_lgb"][va_m] = va_lgb
        feat_counts["E5a_nested_pruned_lgb"].append(len(kept))
        best_iters["E5a"].append(it_lgb)
        trained_bundle["fold_lgb_e5a"].append(m_lgb)

        t0 = time.perf_counter()
        va_xgb, _, it_xgb = fit_predict_xgb_nested(X_tr_p, y_tr, g_tr, X_va_p, seed=RANDOM_SEED)
        timings["E6_nested_pruned_xgb"] += time.perf_counter() - t0
        oof_preds["E6_nested_pruned_xgb"][va_m] = va_xgb
        feat_counts["E6_nested_pruned_xgb"].append(len(kept))
        best_iters["E6"].append(it_xgb)

        t0 = time.perf_counter()
        va_cb, _, it_cb = fit_predict_cb_nested(X_tr_p, y_tr, g_tr, X_va_p, seed=RANDOM_SEED)
        timings["E7_nested_pruned_cb"] += time.perf_counter() - t0
        oof_preds["E7_nested_pruned_cb"][va_m] = va_cb
        feat_counts["E7_nested_pruned_cb"].append(len(kept))
        best_iters["E7"].append(it_cb)

        t0 = time.perf_counter()
        va_et, _, _ = fit_predict_et_nested(X_tr_p, y_tr, X_va_p, seed=RANDOM_SEED)
        timings["E8_nested_pruned_et"] += time.perf_counter() - t0
        oof_preds["E8_nested_pruned_et"][va_m] = va_et
        feat_counts["E8_nested_pruned_et"].append(len(kept))

        t0 = time.perf_counter()
        va_mlp, _, _ = fit_predict_mlp_nested(X_tr_p, y_tr, X_va_p, seed=RANDOM_SEED)
        timings["E9a_nested_pruned_mlp"] += time.perf_counter() - t0
        oof_preds["E9a_nested_pruned_mlp"][va_m] = va_mlp
        feat_counts["E9a_nested_pruned_mlp"].append(len(kept))

        # 5. Inner 4-Fold Customer-Grouped Cross-Fitting strictly inside outer tr_m
        # Feeds: (a) E10 nested meta-features Z_inner, (b) E5d inner Cleanlab, (c) E12 calibration & honest thresholds
        t_in = time.perf_counter()
        tr_base_sub = base.loc[tr_m].reset_index(drop=True)
        inner_splits = _safe_inner_group_splits(y_tr, g_tr, desired_splits=4, seed=RANDOM_SEED)
        in_oof_lgb = np.zeros(len(y_tr), dtype=np.float64)
        in_oof_xgb = np.zeros(len(y_tr), dtype=np.float64)
        in_oof_cb = np.zeros(len(y_tr), dtype=np.float64)
        in_oof_et = np.zeros(len(y_tr), dtype=np.float64)
        in_oof_mlp = np.zeros(len(y_tr), dtype=np.float64)

        for itr, iva in inner_splits:
            itr_mask = np.zeros(len(y_tr), dtype=bool)
            iva_mask = np.zeros(len(y_tr), dtype=bool)
            itr_mask[itr] = True
            iva_mask[iva] = True
            ino_tr, ino_va, _ = build_fold_no_split(
                tr_base_sub, num_cols_for_n, edges_df, itr_mask, iva_mask, y_tr[itr], g_tr[itr], seed=RANDOM_SEED
            )
            itr_aids = tr_base_sub.loc[itr_mask, "account_id"]
            iva_aids = tr_base_sub.loc[iva_mask, "account_id"]
            df_itr = pd.concat([tr_base_sub.loc[itr_mask, cols_e4a].reset_index(drop=True), ino_tr.set_index("account_id").loc[itr_aids].reset_index(drop=True)], axis=1)
            df_iva = pd.concat([tr_base_sub.loc[iva_mask, cols_e4a].reset_index(drop=True), ino_va.set_index("account_id").loc[iva_aids].reset_index(drop=True)], axis=1)
            in_pr = fold_strict_prune(df_itr, cols_e4b, protected_cols=clean_128, corr_threshold=0.992, seed=RANDOM_SEED)
            in_kept = in_pr["kept_cols"]

            Xi_tr = df_itr[in_kept].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            Xi_va = df_iva[in_kept].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            yi_tr, gi_tr = y_tr[itr], g_tr[itr]

            in_oof_lgb[iva], _, _ = fit_predict_lgb_nested(Xi_tr, yi_tr, gi_tr, Xi_va, seed=RANDOM_SEED)
            in_oof_xgb[iva], _, _ = fit_predict_xgb_nested(Xi_tr, yi_tr, gi_tr, Xi_va, seed=RANDOM_SEED)
            in_oof_cb[iva], _, _ = fit_predict_cb_nested(Xi_tr, yi_tr, gi_tr, Xi_va, seed=RANDOM_SEED)
            in_oof_et[iva], _, _ = fit_predict_et_nested(Xi_tr, yi_tr, Xi_va, seed=RANDOM_SEED)
            in_oof_mlp[iva], _, _ = fit_predict_mlp_nested(Xi_tr, yi_tr, Xi_va, seed=RANDOM_SEED)

        tr_inner_oofs["E5a_nested_pruned_lgb"][fold] = (y_tr, in_oof_lgb)
        tr_inner_oofs["E6_nested_pruned_xgb"][fold] = (y_tr, in_oof_xgb)
        tr_inner_oofs["E7_nested_pruned_cb"][fold] = (y_tr, in_oof_cb)
        tr_inner_oofs["E8_nested_pruned_et"][fold] = (y_tr, in_oof_et)
        tr_inner_oofs["E9a_nested_pruned_mlp"][fold] = (y_tr, in_oof_mlp)

        # 6. Corrected E5d Cleanlab (strictly inside tr_m inner-OOF, ZERO post-cutoff weight!)
        t0 = time.perf_counter()
        cl_probs = np.column_stack([1.0 - in_oof_lgb, in_oof_lgb])
        cl_tr_flags = find_label_issues(labels=y_tr, pred_probs=cl_probs, return_indices_ranked_by=None, n_jobs=1)
        sw_tr = np.where(cl_tr_flags, 0.35, 1.0).astype(np.float32)
        va_sw, _, it_sw = fit_predict_lgb_nested(X_tr_p, y_tr, g_tr, X_va_p, sample_weight_tr=sw_tr, seed=RANDOM_SEED)
        oof_preds["E5d_nested_cleanlab_lgb"][va_m] = va_sw
        feat_counts["E5d_nested_cleanlab_lgb"].append(len(kept))
        best_iters["E5d"].append(it_sw)
        timings["E5d_nested_cleanlab_lgb"] += time.perf_counter() - t0
        cleanlab_manifests.append(
            {
                "outer_fold": int(fold),
                "tr_rows": int(len(y_tr)),
                "cleanlab_tr_flagged_count": int(cl_tr_flags.sum()),
                "cleanlab_tr_pos_flagged": int((cl_tr_flags & (y_tr == 1)).sum()),
                "cleanlab_tr_neg_flagged": int((cl_tr_flags & (y_tr == 0)).sum()),
                "post_cutoff_weighting_applied": False,
                "va_labels_touched": False,
            }
        )

        # 7. E10 2-Level Nested Tabular Stack over Calibrated Log-Odds with GroupKFold(3)
        Z_tr = np.column_stack([_to_logit(in_oof_lgb), _to_logit(in_oof_xgb), _to_logit(in_oof_cb), _to_logit(in_oof_et), _to_logit(in_oof_mlp)])
        Z_va = np.column_stack([_to_logit(va_lgb), _to_logit(va_xgb), _to_logit(va_cb), _to_logit(va_et), _to_logit(va_mlp)])

        gkf_meta = list(GroupKFold(n_splits=3).split(Z_tr, y_tr, groups=g_tr))
        meta = LogisticRegressionCV(Cs=10, cv=gkf_meta, max_iter=500, random_state=RANDOM_SEED)
        meta.fit(Z_tr, y_tr)
        oof_preds["E10_nested_tabular_stack"][va_m] = meta.predict_proba(Z_va)[:, 1]
        feat_counts["E10_nested_tabular_stack"].append(5)
        timings["E10_nested_tabular_stack"] += time.perf_counter() - t_in
        trained_bundle["fold_meta"].append(meta)

        # Honest inner meta-OOF for E10 threshold/Platt calibration without fitting on Z_tr in-sample
        in_meta_oof = np.zeros(len(y_tr), dtype=np.float64)
        for mitr, miva in gkf_meta:
            sub_m = LogisticRegression(C=float(meta.C_[0]), max_iter=500)
            sub_m.fit(Z_tr[mitr], y_tr[mitr])
            in_meta_oof[miva] = sub_m.predict_proba(Z_tr[miva])[:, 1]
        tr_inner_oofs["E10_nested_tabular_stack"][fold] = (y_tr, in_meta_oof)

        stack_meta_weights.append(
            {
                "outer_fold": int(fold),
                "chosen_C": float(meta.C_[0]),
                "intercept": round(float(meta.intercept_[0]), 5),
                "coefs_lgb_xgb_cb_et_mlp": [round(float(c), 5) for c in meta.coef_[0]],
            }
        )

        # E10b exploratory + conserved Transformer reference
        Z_tr_b = np.column_stack([Z_tr, _to_logit(tr_base_sub["temporal_transformer_score"].fillna(0.0).to_numpy())])
        Z_va_b = np.column_stack([Z_va, _to_logit(oof_preds["E9b_conserved_transformer_ref"][va_m])])
        meta_b = LogisticRegressionCV(Cs=10, cv=gkf_meta, max_iter=500, random_state=RANDOM_SEED).fit(Z_tr_b, y_tr)
        oof_preds["E10b_nested_plus_conserved_tx"][va_m] = meta_b.predict_proba(Z_va_b)[:, 1]
        feat_counts["E10b_nested_plus_conserved_tx"].append(6)

        # 8. Strictly Inner-OOF-Fitted Calibration -> Outer va_m (E12 Isotonic on LGB, E12b Platt on E10)
        iso = IsotonicRegression(out_of_bounds="clip").fit(in_oof_lgb, y_tr)
        oof_preds["E12_isotonic_nested_lgb"][va_m] = iso.transform(va_lgb)
        feat_counts["E12_isotonic_nested_lgb"].append(1)

        platt = LogisticRegression(C=1.0, max_iter=300).fit(_to_logit(in_meta_oof).reshape(-1, 1), y_tr)
        oof_preds["E12b_platt_nested_stack"][va_m] = platt.predict_proba(_to_logit(oof_preds["E10_nested_tabular_stack"][va_m]).reshape(-1, 1))[:, 1]
        feat_counts["E12b_platt_nested_stack"].append(1)

        peak_rss_gib = max(peak_rss_gib, proc.memory_info().rss / (1024 ** 3))
        gc.collect()

    # Aggregate results across all outer folds
    results = []
    for k in model_keys:
        iters = best_iters.get("E0" if k.startswith("E0") else ("E5a" if k.startswith("E5a") else ("E5d" if k.startswith("E5d") else ("E6" if k.startswith("E6") else ("E7" if k.startswith("E7") else "")))))
        m = _summarize_nested_predictions(
            y,
            oof_preds[k],
            fold_arr,
            tr_inner_oofs.get(k),
            timings[k],
            feature_counts_per_fold=feat_counts[k],
            best_iters_per_fold=iters if iters else None,
        )
        m["experiment_id"] = k
        results.append(m)

    # Bootstrapping vs E0_nested_128_lgb over leakage-free outer predictions
    boot_targets = {k: oof_preds[k] for k in ["E3_nested_flow_ch_geo_bal", "E4a_nested_static_graph", "E4b_nested_static_plus_NO", "E5a_nested_pruned_lgb", "E5d_nested_cleanlab_lgb", "E7_nested_pruned_cb", "E10_nested_tabular_stack", "E10b_nested_plus_conserved_tx"]}
    boot_res = _customer_cluster_bootstrap(y, groups, oof_preds["E0_nested_128_lgb"], boot_targets, n_boot=n_boot, seed=RANDOM_SEED)

    # Save isolated artifacts
    oof_out = base[["account_id", "customer_id", "fold_id", "is_mule"]].copy()
    for k, arr in oof_preds.items():
        oof_out[k] = arr
    oof_out.to_parquet(V3_OUTPUT_DIR / "oof_v3_pilot.parquet", index=False)

    (V3_MANIFEST_DIR / "no_provenance_manifest.json").write_text(json.dumps(no_manifests, indent=2), encoding="utf-8")
    (V3_MANIFEST_DIR / "pruning_manifest_v3.json").write_text(json.dumps(pruning_manifests, indent=2), encoding="utf-8")
    (V3_MANIFEST_DIR / "cleanlab_manifest_v3.json").write_text(json.dumps(cleanlab_manifests, indent=2), encoding="utf-8")
    (V3_OUTPUT_DIR / "bootstrap_v3_pilot.json").write_text(json.dumps(boot_res, indent=2), encoding="utf-8")
    joblib.dump(trained_bundle, V3_MODELS_DIR / "nested_v3_pilot_bundle.joblib")

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cohort_size": int(len(base)),
        "positives_total": int(y.sum()),
        "positive_prevalence_pct": round(float(y.mean()) * 100.0, 4),
        "unique_customers": int(base["customer_id"].nunique()),
        "outer_folds": int(len(fold_ids)),
        "positives_per_fold": {int(f): int(y[fold_arr == f].sum()) for f in fold_ids},
        "e11_rank_averaging_status": "EXCLUDED_FROM_STANDARD_DEPLOYMENT_COMPARISON_DUE_TO_TRANSDUCTIVE_COHORT_DEPENDENCE",
        "peak_rss_gib": round(peak_rss_gib, 3),
        "total_runtime_s": round(time.perf_counter() - t_start, 2),
        "stack_meta_coefficients": stack_meta_weights,
        "experiments": results,
    }
    (V3_OUTPUT_DIR / "metrics_v3_pilot.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = run_nested_pilot_v3()
    print(json.dumps({"runtime_s": s["total_runtime_s"], "peak_rss_gib": s["peak_rss_gib"], "experiments_run": len(s["experiments"])}, indent=2))
