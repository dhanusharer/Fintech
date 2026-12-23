"""
src/research_engine/nested_v3/threshold_remediation_r2.py
R1 Threshold Leakage Remediation (R2):
Resolves F1_FH cross-fold threshold dependency flagged in R1_FINAL_METHODOLOGY_AUDIT.md
WITHOUT altering or overwriting any existing R1 checkpoints, OOF predictions, or protected artifacts.

For each outer fold m in 1..5:
  - Preserves existing strictly nested inner-OOF arrays (`in__*`) for E5a, E6, E7, E8, E9a, E10.
  - Generates strictly nested inner-OOF predictions purely inside `tr_m` for:
      E0, E3, E4a, E4a+N, E4b, E5d (Cleanlab weighted inside `itr`), E12 (Isotonic CV inside `tr_m`), E12b (Platt CV inside `tr_m`).
  - Tunes `th_tr = best_f1_over_grid(y_tr, in_oof_m)` strictly on `tr_m` inner-OOFs (NEVER `p[tr_m]`).
  - Evaluates untouched `va_m` predictions from R1 `outer_oof_predictions.parquet` / `fold_{m}.npz`.
  - Keeps E10b excluded (`EXCLUDED_NON_NESTED_TRANSFORMER_META`) and retains E9b standalone ranking / F1_050 only
    with F1_FH marked `N/A_FROZEN_1LEVEL_OOF` (since Transformer retraining is prohibited).
"""
from __future__ import annotations

from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

from cleanlab.filter import find_label_issues
import duckdb
import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from src.research_engine.audit.baseline_and_forensics import best_f1_over_grid, compute_ece
from src.research_engine.config import TEST_ACCOUNTS_PATH, check_resource_guardrails
from src.research_engine.nested_v3.base_estimators import fit_predict_lgb_nested
from src.research_engine.nested_v3.config_v3 import (
    ACCOUNTS_ADD_PATH,
    ACCOUNTS_PATH,
    GRAPH_V1_DIR,
    LEGACY_MODELS_DIR,
    LEGACY_V4_FEATURES_PATH,
    RANDOM_SEED,
    RESEARCH_OUTPUT_DIR,
    V3_OUTPUT_DIR,
    V5_FEATURES_DIR,
)
from src.research_engine.nested_v3.fold_ops import (
    _safe_inner_group_splits,
    build_fold_no_split,
    fold_strict_prune,
)

R1_OUT_DIR = V3_OUTPUT_DIR / "full_protocol_a"
R1_CKPT_DIR = R1_OUT_DIR / "checkpoints"
R2_OUT_DIR = V3_OUTPUT_DIR / "threshold_remediation_v1"
R2_CKPT_DIR = R2_OUT_DIR / "checkpoints"

PRESERVED_INNER_OOF_MODELS = [
    "E5a_nested_pruned_lgb",
    "E6_nested_pruned_xgb",
    "E7_nested_pruned_cb",
    "E8_nested_pruned_et",
    "E9a_nested_pruned_mlp",
    "E10_nested_tabular_stack",
]

REMEDIATED_TABULAR_MODELS = [
    "E0_nested_128_lgb",
    "E3_nested_flow_ch_geo_bal",
    "E4a_nested_static_graph",
    "E4a_plus_modN_nested_lgb",
    "E4b_nested_static_plus_NO",
    "E5d_nested_cleanlab_lgb",
    "E12_isotonic_nested_lgb",
    "E12b_platt_nested_stack",
]

ALL_REPORTED_NESTED_MODELS = [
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
    "E10_nested_tabular_stack",
    "E12_isotonic_nested_lgb",
    "E12b_platt_nested_stack",
]


def _to_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5))


def _cm_dict(y: np.ndarray, pred: np.ndarray) -> Dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def compute_inner_oof_isotonic(
    in_oof_scores: np.ndarray,
    y_tr: np.ndarray,
    inner_splits: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Strictly inner-OOF Isotonic calibration inside `tr_m` so zero calibration rows match eval rows."""
    out = np.zeros(len(y_tr), dtype=np.float64)
    for itr, iva in inner_splits:
        iso = IsotonicRegression(out_of_bounds="clip").fit(in_oof_scores[itr], y_tr[itr])
        out[iva] = iso.transform(in_oof_scores[iva])
    return out


def compute_inner_oof_platt(
    in_meta_oof: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    *,
    n_splits: int = 3,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """Strictly inner-OOF Platt scaling inside `tr_m` along StratifiedGroupKFold splits."""
    pos_groups = len(set(groups_tr[y_tr == 1]))
    neg_groups = len(set(groups_tr[y_tr == 0]))
    k = max(2, min(n_splits, pos_groups, neg_groups))
    sgkf = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(len(y_tr)), y_tr, groups=groups_tr))
    logits_tr = _to_logit(in_meta_oof).reshape(-1, 1)
    out = np.zeros(len(y_tr), dtype=np.float64)
    for mitr, miva in sgkf:
        platt = LogisticRegression(C=1.0, max_iter=300).fit(logits_tr[mitr], y_tr[mitr])
        out[miva] = platt.predict_proba(logits_tr[miva])[:, 1]
    return out


def compute_inner_cleanlab_lgb_prediction(
    X_itr: np.ndarray,
    y_itr: np.ndarray,
    g_itr: np.ndarray,
    X_iva: np.ndarray,
    *,
    max_estimators: int = 500,
    num_leaves: int = 127,
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, int]:
    """
    Generate Cleanlab-weighted prediction strictly inside `(itr -> iva)` without seeing `iva` labels:
      1. Run 3-split customer-grouped unweighted LGB OOF purely inside `itr`.
      2. Detect noisy labels via `cleanlab.filter.find_label_issues(y_itr, cl_probs)`.
      3. Assign 0.35 sample weight on flagged `itr` rows only; fit weighted LGB (`_inner_es_split` inside `itr`).
      4. Score untouched `X_iva`.
    """
    sub_splits = _safe_inner_group_splits(y_itr, g_itr, desired_splits=3, seed=seed)
    in2_oof = np.zeros(len(y_itr), dtype=np.float64)
    for jtr, jva in sub_splits:
        in2_oof[jva], _, _ = fit_predict_lgb_nested(
            X_itr[jtr],
            y_itr[jtr],
            g_itr[jtr],
            X_itr[jva],
            max_estimators=max_estimators,
            params={"num_leaves": num_leaves},
            seed=seed,
        )
    cl_flags = find_label_issues(
        labels=y_itr,
        pred_probs=np.column_stack([1.0 - in2_oof, in2_oof]),
        return_indices_ranked_by=None,
        n_jobs=1,
    )
    sw_itr = np.where(cl_flags, 0.35, 1.0).astype(np.float32)
    p_iva, _, _ = fit_predict_lgb_nested(
        X_itr,
        y_itr,
        g_itr,
        X_iva,
        sample_weight_tr=sw_itr,
        max_estimators=max_estimators,
        params={"num_leaves": num_leaves},
        seed=seed,
    )
    return p_iva, int(cl_flags.sum())


def select_inner_threshold_and_eval_fold(
    y_tr: np.ndarray,
    in_oof_tr: np.ndarray,
    y_va: np.ndarray,
    p_va: np.ndarray,
) -> Dict[str, Any]:
    """Select threshold exclusively from `(y_tr, in_oof_tr)` and apply once to untouched `(y_va, p_va)`."""
    th = float(best_f1_over_grid(y_tr, in_oof_tr)["best_threshold"])
    va_pred_fh = (p_va >= th).astype(np.int32)
    va_pred_050 = (p_va >= 0.50).astype(np.int32)
    cm_fh = _cm_dict(y_va, va_pred_fh)
    cm_050 = _cm_dict(y_va, va_pred_050)
    return {
        "threshold": round(th, 2),
        "va_pred_fh": va_pred_fh,
        "f1_fh": round(float(f1_score(y_va, va_pred_fh, zero_division=0)), 6),
        "prec_fh": round(float(precision_score(y_va, va_pred_fh, zero_division=0)), 6),
        "rec_fh": round(float(recall_score(y_va, va_pred_fh, zero_division=0)), 6),
        "cm_fh": cm_fh,
        "f1_050": round(float(f1_score(y_va, va_pred_050, zero_division=0)), 6),
        "prec_050": round(float(precision_score(y_va, va_pred_050, zero_division=0)), 6),
        "rec_050": round(float(recall_score(y_va, va_pred_050, zero_division=0)), 6),
        "cm_050": cm_050,
    }


def cluster_bootstrap_binary_f1(
    y: np.ndarray,
    groups: np.ndarray,
    e0_pred: np.ndarray,
    candidate_preds: Dict[str, np.ndarray],
    *,
    n_boot: int = 1000,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """
    Exact paired customer-cluster bootstrap (`B=1000`, `n_cust=95,820`) for micro-averaged F1 differences
    by pre-aggregating `(tp_c, fp_c, fn_c)` per unique `customer_id`.
    """
    rng = np.random.default_rng(seed)
    cust_codes, _ = pd.factorize(groups)
    n_cust = int(cust_codes.max() + 1)

    def _cust_counts(pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        tp = ((y == 1) & (pred == 1)).astype(np.int64)
        fp = ((y == 0) & (pred == 1)).astype(np.int64)
        fn = ((y == 1) & (pred == 0)).astype(np.int64)
        return (
            np.bincount(cust_codes, weights=tp, minlength=n_cust),
            np.bincount(cust_codes, weights=fp, minlength=n_cust),
            np.bincount(cust_codes, weights=fn, minlength=n_cust),
        )

    tp0, fp0, fn0 = _cust_counts(e0_pred)
    cand_cnt = {k: _cust_counts(p) for k, p in candidate_preds.items()}
    deltas: Dict[str, List[float]] = {k: [] for k in candidate_preds}

    for _ in range(n_boot):
        drawn = rng.integers(0, n_cust, size=n_cust)
        mult = np.bincount(drawn, minlength=n_cust).astype(np.float64)
        t0 = float(np.dot(mult, tp0))
        f0p = float(np.dot(mult, fp0))
        f0n = float(np.dot(mult, fn0))
        f1_0 = (2.0 * t0) / max(2.0 * t0 + f0p + f0n, 1e-12)
        for k, (tpc, fpc, fnc) in cand_cnt.items():
            tk = float(np.dot(mult, tpc))
            fpk = float(np.dot(mult, fpc))
            fnk = float(np.dot(mult, fnc))
            f1_k = (2.0 * tk) / max(2.0 * tk + fpk + fnk, 1e-12)
            deltas[k].append(f1_k - f1_0)

    out: Dict[str, Any] = {}
    for k, arr_l in deltas.items():
        da = np.asarray(arr_l, dtype=np.float64)
        out[k] = {
            "n_boot": int(n_boot),
            "n_customer_clusters": int(n_cust),
            "delta_f1_mean": round(float(da.mean()), 6),
            "delta_f1_ci95": [round(float(np.percentile(da, 2.5)), 6), round(float(np.percentile(da, 97.5)), 6)],
            "bootstrap_prop_f1_gt_e0": round(float((da > 0).mean()), 4),
            "methodology_note": "Paired customer-cluster bootstrap CI & empirical exceedance proportion (NOT a parametric p-value).",
        }
    return out


def run_r2_threshold_remediation(*, resume: bool = True, n_boot: int = 1000) -> Dict[str, Any]:
    for d in (R2_OUT_DIR, R2_CKPT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    res0 = check_resource_guardrails("r2_start")
    peak_rss_gib = res0["python_rss_gib"]
    min_free_gib = res0["free_disk_gib"]

    def _track_res(tag: str) -> Dict[str, Any]:
        nonlocal peak_rss_gib, min_free_gib
        r = check_resource_guardrails(tag)
        peak_rss_gib = max(peak_rss_gib, r["python_rss_gib"])
        min_free_gib = min(min_free_gib, r["free_disk_gib"])
        return r

    # 1. Load preserved R1 outputs and static inputs read-only
    r1_oof_df = pd.read_parquet(R1_OUT_DIR / "outer_oof_predictions.parquet")
    r1_agg = json.loads((R1_OUT_DIR / "aggregate_metrics.json").read_text(encoding="utf-8"))
    r1_agg_map = {e["experiment_id"]: e for e in r1_agg["experiments"]}

    folds_df = pd.read_parquet(RESEARCH_OUTPUT_DIR / "canonical_folds.parquet")
    test_accts = pd.read_parquet(TEST_ACCOUNTS_PATH)
    assert len(set(folds_df["account_id"]).intersection(set(test_accts["account_id"]))) == 0
    assert int((folds_df.groupby("customer_id")["fold_id"].nunique() > 1).sum()) == 0

    static_df = pd.read_parquet(V5_FEATURES_DIR / "full_candidate_matrix_pa.parquet")
    v4_df = pd.read_parquet(LEGACY_V4_FEATURES_PATH)
    clean_128 = joblib.load(LEGACY_MODELS_DIR / "feature_cols.pkl")
    accts_meta = pd.read_parquet(ACCOUNTS_PATH, columns=["account_id", "branch_code", "product_code", "product_family"])
    accts_add = pd.read_parquet(ACCOUNTS_ADD_PATH, columns=["account_id", "scheme_code"])

    base = (
        folds_df[["account_id", "customer_id", "is_mule", "fold_id"]]
        .merge(static_df, on="account_id", how="inner")
        .merge(v4_df[["account_id"] + clean_128], on="account_id", how="inner")
        .merge(accts_meta, on="account_id", how="left")
        .merge(accts_add, on="account_id", how="left")
        .sort_values("account_id")
        .reset_index(drop=True)
    )
    r1_oof_sorted = r1_oof_df.sort_values("account_id").reset_index(drop=True)
    assert np.array_equal(base["account_id"].to_numpy(), r1_oof_sorted["account_id"].to_numpy())
    assert len(base) == 96091

    train_aid_set = set(base["account_id"].tolist())
    del static_df, v4_df, accts_meta, accts_add
    gc.collect()

    con = duckdb.connect()
    edges_p = (GRAPH_V1_DIR / "edges.parquet").as_posix()
    edges_df = con.execute(f"SELECT account_id, counterparty_id, gross_amount::DOUBLE AS vol FROM read_parquet('{edges_p}')").df()
    con.close()
    edges_df = edges_df[edges_df["account_id"].isin(train_aid_set)].copy()
    gc.collect()
    _track_res("r2_inputs_loaded")

    y = base["is_mule"].to_numpy(dtype=np.int32)
    fold_arr = base["fold_id"].to_numpy(dtype=np.int32)
    groups = base["customer_id"].astype(str).to_numpy()

    v5_static_cols = [c for c in base.columns if c.startswith(("ma_", "mb_", "mc_", "md_", "me_", "mf_", "mg_", "mh_", "mi_", "mj_", "mk_", "ml_", "mm_", "mp_"))]
    grp_txn = [c for c in v5_static_cols if c.startswith(("ma_", "mc_", "me_"))]
    grp_tmp = [c for c in v5_static_cols if c.startswith("mb_")]
    grp_phys = [c for c in v5_static_cols if c.startswith(("md_", "mi_", "mj_", "mk_"))]
    cols_e3 = list(clean_128) + grp_txn + grp_tmp + grp_phys
    cols_e4a = list(clean_128) + v5_static_cols
    num_cols_for_n = [c for c in v5_static_cols if pd.api.types.is_numeric_dtype(base[c])]

    fold_inner_oofs: Dict[str, Dict[int, np.ndarray]] = {m: {} for m in ALL_REPORTED_NESTED_MODELS}
    fold_runtimes: List[Dict[str, Any]] = []
    provenance_records: List[Dict[str, Any]] = []

    for fold in sorted(np.unique(fold_arr).tolist()):
        ckpt_npz = R2_CKPT_DIR / f"fold_{fold}_inner_oofs.npz"
        ckpt_prov = R2_CKPT_DIR / f"fold_{fold}_prov.json"
        r1_ckpt = np.load(R1_CKPT_DIR / f"fold_{fold}.npz")

        va_m = fold_arr == fold
        tr_m = fold_arr != fold
        y_tr, g_tr = y[tr_m], groups[tr_m]

        # Preserve valid R1 inner-OOF arrays cleanly for E5a, E6, E7, E8, E9a, E10
        for pm in PRESERVED_INNER_OOF_MODELS:
            fold_inner_oofs[pm][fold] = r1_ckpt[f"in__{pm}"].copy()

        if resume and ckpt_npz.exists() and ckpt_prov.exists():
            d_r2 = np.load(ckpt_npz)
            p_j = json.loads(ckpt_prov.read_text(encoding="utf-8"))
            for rm in REMEDIATED_TABULAR_MODELS:
                fold_inner_oofs[rm][fold] = d_r2[f"in__{rm}"].copy()
            d_r2.close()
            r1_ckpt.close()
            fold_runtimes.append(p_j["telemetry"])
            provenance_records.append(p_j)
            continue

        t_fold = time.perf_counter()
        tr_base_sub = base.loc[tr_m].reset_index(drop=True)
        inner_splits = _safe_inner_group_splits(y_tr, g_tr, desired_splits=4, seed=RANDOM_SEED)

        in_e0 = np.zeros(len(y_tr), dtype=np.float64)
        in_e3 = np.zeros(len(y_tr), dtype=np.float64)
        in_e4a = np.zeros(len(y_tr), dtype=np.float64)
        in_e4an = np.zeros(len(y_tr), dtype=np.float64)
        in_e4b = np.zeros(len(y_tr), dtype=np.float64)
        in_e5d = np.zeros(len(y_tr), dtype=np.float64)
        inner_split_audits: List[Dict[str, Any]] = []

        for s_idx, (itr, iva) in enumerate(inner_splits):
            assert len(set(g_tr[itr]) & set(g_tr[iva])) == 0
            itr_mask = np.zeros(len(y_tr), dtype=bool)
            iva_mask = np.zeros(len(y_tr), dtype=bool)
            itr_mask[itr] = True
            iva_mask[iva] = True
            yi_tr, gi_tr = y_tr[itr], g_tr[itr]

            # 1) E0, E3, E4a inner-OOF predictions
            for eid, cols, dst in [
                ("E0_nested_128_lgb", clean_128, in_e0),
                ("E3_nested_flow_ch_geo_bal", cols_e3, in_e3),
                ("E4a_nested_static_graph", cols_e4a, in_e4a),
            ]:
                Xi_tr_c = tr_base_sub.loc[itr_mask, cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
                Xi_va_c = tr_base_sub.loc[iva_mask, cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
                dst[iva], _, _ = fit_predict_lgb_nested(Xi_tr_c, yi_tr, gi_tr, Xi_va_c, max_estimators=500, params={"num_leaves": 127}, seed=RANDOM_SEED)
                del Xi_tr_c, Xi_va_c

            # 2) Inner-fold Module N & Module O strictly inside `itr -> iva`
            ino_tr, ino_va, ino_prov = build_fold_no_split(
                tr_base_sub, num_cols_for_n, edges_df, itr_mask, iva_mask, yi_tr, gi_tr, seed=RANDOM_SEED
            )
            n_cols, o_cols = ino_prov["n_cols"], ino_prov["o_cols"]
            itr_aids = tr_base_sub.loc[itr_mask, "account_id"]
            iva_aids = tr_base_sub.loc[iva_mask, "account_id"]
            df_itr = pd.concat([tr_base_sub.loc[itr_mask, cols_e4a].reset_index(drop=True), ino_tr.set_index("account_id").loc[itr_aids].reset_index(drop=True)], axis=1)
            df_iva = pd.concat([tr_base_sub.loc[iva_mask, cols_e4a].reset_index(drop=True), ino_va.set_index("account_id").loc[iva_aids].reset_index(drop=True)], axis=1)
            del ino_tr, ino_va

            # E4a + Module N
            cols_en = cols_e4a + n_cols
            Xi_tr_en = df_itr[cols_en].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            Xi_va_en = df_iva[cols_en].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            in_e4an[iva], _, _ = fit_predict_lgb_nested(Xi_tr_en, yi_tr, gi_tr, Xi_va_en, max_estimators=500, params={"num_leaves": 127}, seed=RANDOM_SEED)
            del Xi_tr_en, Xi_va_en

            # E4b (+ Module N + Module O)
            cols_e4b = cols_e4a + n_cols + o_cols
            Xi_tr_4b = df_itr[cols_e4b].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            Xi_va_4b = df_iva[cols_e4b].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            in_e4b[iva], _, _ = fit_predict_lgb_nested(Xi_tr_4b, yi_tr, gi_tr, Xi_va_4b, max_estimators=500, params={"num_leaves": 127}, seed=RANDOM_SEED)
            del Xi_tr_4b, Xi_va_4b

            # E5d (Inner pruning + inner Cleanlab purely inside `itr` -> predict untouched `iva`)
            in_pr = fold_strict_prune(df_itr, cols_e4b, protected_cols=clean_128, corr_threshold=0.992, seed=RANDOM_SEED)
            in_kept = in_pr["kept_cols"]
            Xi_tr_p = df_itr[in_kept].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            Xi_va_p = df_iva[in_kept].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            in_e5d[iva], n_cl_itr = compute_inner_cleanlab_lgb_prediction(
                Xi_tr_p, yi_tr, gi_tr, Xi_va_p, max_estimators=500, num_leaves=127, seed=RANDOM_SEED
            )
            inner_split_audits.append({
                "inner_split": int(s_idx + 1),
                "itr_rows": int(len(itr)),
                "iva_rows": int(len(iva)),
                "itr_cleanlab_flagged": int(n_cl_itr),
                "inner_kept_features": int(len(in_kept)),
                "customer_group_overlap": 0,
            })
            del df_itr, df_iva, Xi_tr_p, Xi_va_p
            gc.collect()

        # 3) Inner-OOF calibration inside `tr_m` for E12 (Isotonic on E5a inner OOF) and E12b (Platt on E10 inner meta OOF)
        in_e5a = fold_inner_oofs["E5a_nested_pruned_lgb"][fold]
        in_e10 = fold_inner_oofs["E10_nested_tabular_stack"][fold]
        in_e12 = compute_inner_oof_isotonic(in_e5a, y_tr, inner_splits)
        in_e12b = compute_inner_oof_platt(in_e10, y_tr, g_tr, n_splits=3, seed=RANDOM_SEED)

        fold_inner_oofs["E0_nested_128_lgb"][fold] = in_e0
        fold_inner_oofs["E3_nested_flow_ch_geo_bal"][fold] = in_e3
        fold_inner_oofs["E4a_nested_static_graph"][fold] = in_e4a
        fold_inner_oofs["E4a_plus_modN_nested_lgb"][fold] = in_e4an
        fold_inner_oofs["E4b_nested_static_plus_NO"][fold] = in_e4b
        fold_inner_oofs["E5d_nested_cleanlab_lgb"][fold] = in_e5d
        fold_inner_oofs["E12_isotonic_nested_lgb"][fold] = in_e12
        fold_inner_oofs["E12b_platt_nested_stack"][fold] = in_e12b
        r1_ckpt.close()

        r_f = _track_res(f"r2_outer_fold_{fold}_done")
        r_f["fold_duration_s"] = round(time.perf_counter() - t_fold, 2)
        fold_runtimes.append({"outer_fold": int(fold), **r_f})

        tmp_npz = ckpt_npz.with_suffix(".tmp.npz")
        np.savez(
            tmp_npz,
            in__E0_nested_128_lgb=in_e0,
            in__E3_nested_flow_ch_geo_bal=in_e3,
            in__E4a_nested_static_graph=in_e4a,
            in__E4a_plus_modN_nested_lgb=in_e4an,
            in__E4b_nested_static_plus_NO=in_e4b,
            in__E5d_nested_cleanlab_lgb=in_e5d,
            in__E12_isotonic_nested_lgb=in_e12,
            in__E12b_platt_nested_stack=in_e12b,
        )
        tmp_npz.replace(ckpt_npz)

        prov_rec = {
            "outer_fold": int(fold),
            "tr_rows": int(len(y_tr)),
            "va_rows": int(va_m.sum()),
            "va_labels_accessed": False,
            "outer_oof_p_tr_m_used": False,
            "inner_splits": inner_split_audits,
            "telemetry": fold_runtimes[-1],
        }
        tmp_p = ckpt_prov.with_suffix(".tmp.json")
        tmp_p.write_text(json.dumps(prov_rec, indent=2), encoding="utf-8")
        tmp_p.replace(ckpt_prov)
        provenance_records.append(prov_rec)
        gc.collect()

    # 2. Compute strictly inner-OOF thresholds, per-fold metrics, and aggregate micro-F1
    corr_fold_rows: List[Dict[str, Any]] = []
    corr_agg_exps: List[Dict[str, Any]] = []
    pred_fh_vectors: Dict[str, np.ndarray] = {}
    pred_050_vectors: Dict[str, np.ndarray] = {}

    for k in ALL_REPORTED_NESTED_MODELS:
        p = r1_oof_sorted[k].to_numpy(dtype=np.float64)
        p50 = (p >= 0.50).astype(np.int32)
        pred_fh = np.zeros(len(y), dtype=np.int32)
        fh_ths: List[float] = []
        provenance_tag = (
            "PRESERVED_R1_STRICT_INNER_OOF" if k in PRESERVED_INNER_OOF_MODELS else "REMEDIATED_R2_STRICT_INNER_OOF"
        )

        for f_id in sorted(np.unique(fold_arr).tolist()):
            tr_m = fold_arr != f_id
            va_m = fold_arr == f_id
            in_oof_tr = fold_inner_oofs[k][f_id]
            res_f = select_inner_threshold_and_eval_fold(y[tr_m], in_oof_tr, y[va_m], p[va_m])
            pred_fh[va_m] = res_f["va_pred_fh"]
            fh_ths.append(res_f["threshold"])
            cm_fh, cm_050 = res_f["cm_fh"], res_f["cm_050"]

            corr_fold_rows.append({
                "experiment_id": k,
                "fold_id": int(f_id),
                "threshold_provenance": provenance_tag,
                "va_n": int(va_m.sum()),
                "va_pos": int(y[va_m].sum()),
                "roc_auc": round(float(roc_auc_score(y[va_m], p[va_m])), 6),
                "pr_auc": round(float(average_precision_score(y[va_m], p[va_m])), 6),
                "brier": round(float(brier_score_loss(y[va_m], p[va_m])), 6),
                "ece_10bin": round(compute_ece(y[va_m], p[va_m]), 6),
                "corrected_inner_threshold": res_f["threshold"],
                "corrected_f1_fh": res_f["f1_fh"],
                "corrected_prec_fh": res_f["prec_fh"],
                "corrected_rec_fh": res_f["rec_fh"],
                "tp_fh": cm_fh["tp"], "fp_fh": cm_fh["fp"], "fn_fh": cm_fh["fn"], "tn_fh": cm_fh["tn"],
                "f1_fixed_050": res_f["f1_050"],
                "prec_050": res_f["prec_050"],
                "rec_050": res_f["rec_050"],
                "tp_050": cm_050["tp"], "fp_050": cm_050["fp"], "fn_050": cm_050["fn"], "tn_050": cm_050["tn"],
            })

        pred_fh_vectors[k] = pred_fh
        pred_050_vectors[k] = p50

        prev_r1 = r1_agg_map[k]
        corr_f1_fh = round(float(f1_score(y, pred_fh, zero_division=0)), 6)
        corr_agg_exps.append({
            "experiment_id": k,
            "threshold_provenance": provenance_tag,
            "status": "VALID_STRICTLY_NESTED",
            "roc_auc_unchanged": prev_r1["roc_auc"],
            "pr_auc_unchanged": prev_r1["pr_auc"],
            "brier_unchanged": prev_r1["brier"],
            "ece_10bin_unchanged": prev_r1["ece_10bin"],
            "f1_fixed_050_unchanged": prev_r1["f1_fixed_050"],
            "prec_fixed_050_unchanged": prev_r1["prec_fixed_050"],
            "rec_fixed_050_unchanged": prev_r1["rec_fixed_050"],
            "confusion_matrix_fixed_050": prev_r1["confusion_matrix_fixed_050"],
            "previously_reported_thresholds": prev_r1["fold_honest_thresholds"],
            "previously_reported_f1_fh": prev_r1["f1_fold_honest"],
            "corrected_fold_honest_thresholds": fh_ths,
            "corrected_f1_fh": corr_f1_fh,
            "delta_corrected_vs_prev_f1_fh": round(corr_f1_fh - float(prev_r1["f1_fold_honest"]), 6),
            "corrected_prec_fh": round(float(precision_score(y, pred_fh, zero_division=0)), 6),
            "corrected_rec_fh": round(float(recall_score(y, pred_fh, zero_division=0)), 6),
            "corrected_confusion_matrix_fh": _cm_dict(y, pred_fh),
        })

    # Record explicit exclusion / status for E9b (frozen 1-level ref) and E10b (excluded non-nested meta)
    e9b_r1 = r1_agg_map["E9b_conserved_transformer_ref"]
    e10b_r1 = r1_agg_map["E10b_nested_plus_conserved_tx"]
    reference_status_records = {
        "E9b_conserved_transformer_ref": {
            "status": "STANDALONE_1LEVEL_FROZEN_REF_RANKING_AND_F1_050_ONLY",
            "reason": "Frozen Transformer cannot be retrained across 20 inner splits; outer-OOF p[tr_m] threshold tuning disallowed under R2.",
            "roc_auc_unchanged": e9b_r1["roc_auc"],
            "pr_auc_unchanged": e9b_r1["pr_auc"],
            "f1_fixed_050_unchanged": e9b_r1["f1_fixed_050"],
            "corrected_f1_fh": None,
        },
        "E10b_nested_plus_conserved_tx": {
            "status": "EXCLUDED_NON_NESTED_TRANSFORMER_META",
            "reason": "Z_tr_b uses 1-level outer OOF temporal_transformer_score whose fold models trained on va_m; excluded pending 2-level nested Transformer.",
            "previously_reported_f1_fh_exploratory": e10b_r1["f1_fold_honest"],
        },
    }

    # 3. Paired customer-cluster bootstrap (B=1000) for corrected F1_FH and F1_050 vs E0
    boot_cands_fh = {k: pred_fh_vectors[k] for k in ALL_REPORTED_NESTED_MODELS if k != "E0_nested_128_lgb"}
    boot_cands_050 = {k: pred_050_vectors[k] for k in ALL_REPORTED_NESTED_MODELS if k != "E0_nested_128_lgb"}
    boot_fh = cluster_bootstrap_binary_f1(y, groups, pred_fh_vectors["E0_nested_128_lgb"], boot_cands_fh, n_boot=n_boot, seed=RANDOM_SEED)
    boot_050 = cluster_bootstrap_binary_f1(y, groups, pred_050_vectors["E0_nested_128_lgb"], boot_cands_050, n_boot=n_boot, seed=RANDOM_SEED)

    r_end = _track_res("r2_end")
    tmp_bytes = sum(f.stat().st_size for f in R2_CKPT_DIR.rglob("*") if f.is_file())

    pd.DataFrame(corr_fold_rows).to_csv(R2_OUT_DIR / "corrected_fold_metrics.csv", index=False)

    agg_out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cohort_accounts": int(len(y)),
        "positives": int(y.sum()),
        "true_prevalence_pct": round(float(y.mean()) * 100.0, 4),
        "unique_customers": int(len(np.unique(groups))),
        "remediated_models": REMEDIATED_TABULAR_MODELS,
        "preserved_models": PRESERVED_INNER_OOF_MODELS,
        "reference_and_excluded_models": reference_status_records,
        "experiments": corr_agg_exps,
    }
    (R2_OUT_DIR / "corrected_aggregate_metrics.json").write_text(json.dumps(agg_out, indent=2), encoding="utf-8")

    f1_boot_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "baseline": "E0_nested_128_lgb",
        "delta_corrected_f1_fh_vs_e0": boot_fh,
        "delta_f1_fixed_050_vs_e0": boot_050,
    }
    (R2_OUT_DIR / "f1_bootstrap_results.json").write_text(json.dumps(f1_boot_payload, indent=2), encoding="utf-8")

    manifest_out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "remediation_stage": "R2_THRESHOLD_LEAKAGE_REMEDIATION",
        "protocol_b_enabled": False,
        "optuna_enabled": False,
        "test_predictions_generated": False,
        "frozen_transformer_retrained": False,
        "r1_outputs_overwritten": False,
        "outer_p_tr_m_used_for_thresholds": False,
        "per_fold_provenance": provenance_records,
    }
    (R2_OUT_DIR / "remediation_manifest.json").write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")

    telem_out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_s": round(time.perf_counter() - t_start, 2),
        "peak_python_rss_gib": round(peak_rss_gib, 3),
        "min_free_disk_gib": round(min_free_gib, 3),
        "end_free_disk_gib": r_end["free_disk_gib"],
        "checkpoint_dir_mb": round(tmp_bytes / (1024 ** 2), 2),
        "per_outer_fold_telemetry": fold_runtimes,
    }
    (R2_OUT_DIR / "resource_telemetry.json").write_text(json.dumps(telem_out, indent=2), encoding="utf-8")

    return {"aggregate": agg_out, "bootstrap": f1_boot_payload, "telemetry": telem_out}


if __name__ == "__main__":
    out = run_r2_threshold_remediation(resume=True, n_boot=1000)
    print("R2_REMEDIATION_OK | runtime_s:", out["telemetry"]["total_runtime_s"], "| peak_python_rss_gib:", out["telemetry"]["peak_python_rss_gib"])
