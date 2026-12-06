"""
src/research_engine/protocol_b/pb_nested_runner.py
R3 Protocol B — Stage 4: Strictly 2-Level Nested Evaluation + R2 Inner-OOF Thresholding
+ Full-Population & Exact Common-Cohort Protocol A vs. Protocol B Statistical Comparison.

Strict Guarantees:
  - Evaluates all 13 target models (`E0, E3, E4a, E4b, E5a, E5d, E6, E7, E8, E9a, E10, E12, E12b`)
    on the `95,876` eligible Protocol B pre-alert accounts across canonical 5-fold `StratifiedGroupKFold(customer_id)`.
  - Uses ONLY pre-cutoff features (`full_candidate_matrix_pb.parquet`) and pre-cutoff bipartite graph
    (`edges_pb.parquet`) — NEVER touches `data/graph_v1/` or `features/all_features_v4.parquet`.
  - Eliminates ALL `p[tr_m]` threshold leakage by computing strictly isolated inner-OOF predictions
    inside `tr_m` for EVERY ONE of all 13 experiments (zero outer `va_m` contamination).
  - Atomic per-outer-fold checkpoints under `output/research_v3_nested/full_protocol_b/checkpoints/`.
  - Keeps `E10b` excluded and does NOT retrain the frozen Phase 2D2 Transformer or modify R1/R2/protected outputs.
"""
from __future__ import annotations

from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

from cleanlab.filter import find_label_issues
import duckdb
import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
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
from src.research_engine.config import (
    ACCOUNTS_ADD_PATH,
    ACCOUNTS_PATH,
    EVAL_V2_OOF_PATH,
    RANDOM_SEED,
    TEST_ACCOUNTS_PATH,
    check_resource_guardrails,
)
from src.research_engine.nested_v3.base_estimators import (
    fit_predict_cb_nested,
    fit_predict_et_nested,
    fit_predict_lgb_nested,
    fit_predict_xgb_nested,
)
from src.research_engine.nested_v3.fold_ops import (
    _safe_inner_group_splits,
    build_fold_no_split,
    fold_strict_prune,
)
from src.research_engine.nested_v3.full_r1_runner import _decile_calibration, _fit_predict_mlp_batch_cuda
from src.research_engine.nested_v3.threshold_remediation_r2 import (
    cluster_bootstrap_binary_f1,
    compute_inner_cleanlab_lgb_prediction,
    compute_inner_oof_isotonic,
    compute_inner_oof_platt,
)
from src.research_engine.protocol_b.cutoff_and_audit import (
    PB_CUTOFF_PATH,
    PB_MOD_OUT_DIR,
    PB_OUT_DIR,
    verify_protected_artifacts,
)
from src.research_engine.protocol_b.pb_features import (
    PB_EDGES_PATH,
    PB_MATRIX_PATH,
    select_e0_pb_baseline_cols,
)

R1_OUT_DIR = PB_OUT_DIR.parent / "full_protocol_a"
R2_OUT_DIR = PB_OUT_DIR.parent / "threshold_remediation_v1"

PB_MODEL_KEYS = [
    "E0_pb_baseline",
    "E3_pb_flow_ch_geo_bal",
    "E4a_pb_static_graph",
    "E4b_pb_full_plus_NO",
    "E5a_pb_pruned_lgb",
    "E5d_pb_cleanlab_lgb",
    "E6_pb_pruned_xgb",
    "E7_pb_pruned_cb",
    "E8_pb_pruned_et",
    "E9a_pb_pruned_mlp",
    "E10_pb_nested_tabular_stack",
    "E12_pb_isotonic_lgb",
    "E12b_pb_platt_stack",
]

PA_TO_PB_MAP = {
    "E0_pb_baseline": "E0_nested_128_lgb",
    "E3_pb_flow_ch_geo_bal": "E3_nested_flow_ch_geo_bal",
    "E4a_pb_static_graph": "E4a_nested_static_graph",
    "E4b_pb_full_plus_NO": "E4b_nested_static_plus_NO",
    "E5a_pb_pruned_lgb": "E5a_nested_pruned_lgb",
    "E5d_pb_cleanlab_lgb": "E5d_nested_cleanlab_lgb",
    "E6_pb_pruned_xgb": "E6_nested_pruned_xgb",
    "E7_pb_pruned_cb": "E7_nested_pruned_cb",
    "E8_pb_pruned_et": "E8_nested_pruned_et",
    "E9a_pb_pruned_mlp": "E9a_nested_pruned_mlp",
    "E10_pb_nested_tabular_stack": "E10_nested_tabular_stack",
    "E12_pb_isotonic_lgb": "E12_isotonic_nested_lgb",
    "E12b_pb_platt_stack": "E12b_platt_nested_stack",
}


def _to_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5))


def _cm_dict(y: np.ndarray, pred: np.ndarray) -> Dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _cluster_bootstrap_auc_ap(
    y: np.ndarray,
    groups: np.ndarray,
    ref_prob: np.ndarray,
    cand_probs: Dict[str, np.ndarray],
    *,
    n_boot: int = 1000,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    cust_codes, _ = pd.factorize(groups)
    n_cust = int(cust_codes.max() + 1)
    deltas = {k: {"auc": [], "ap": []} for k in cand_probs}
    for _ in range(n_boot):
        drawn = rng.integers(0, n_cust, size=n_cust)
        mult = np.bincount(drawn, minlength=n_cust)
        rw = mult[cust_codes]
        nz = rw > 0
        yw, ww = y[nz], rw[nz]
        auc0 = roc_auc_score(yw, ref_prob[nz], sample_weight=ww)
        ap0 = average_precision_score(yw, ref_prob[nz], sample_weight=ww)
        for k, pk in cand_probs.items():
            deltas[k]["auc"].append(float(roc_auc_score(yw, pk[nz], sample_weight=ww) - auc0))
            deltas[k]["ap"].append(float(average_precision_score(yw, pk[nz], sample_weight=ww) - ap0))

    summary = {}
    for k, d in deltas.items():
        da, dp = np.asarray(d["auc"]), np.asarray(d["ap"])
        summary[k] = {
            "n_boot": int(n_boot),
            "n_customer_clusters": int(n_cust),
            "delta_auc_mean": round(float(da.mean()), 6),
            "delta_auc_ci95": [round(float(np.percentile(da, 2.5)), 6), round(float(np.percentile(da, 97.5)), 6)],
            "bootstrap_prop_auc_gt_ref": round(float((da > 0).mean()), 4),
            "delta_ap_mean": round(float(dp.mean()), 6),
            "delta_ap_ci95": [round(float(np.percentile(dp, 2.5)), 6), round(float(np.percentile(dp, 97.5)), 6)],
            "bootstrap_prop_ap_gt_ref": round(float((dp > 0).mean()), 4),
            "methodology_note": "Paired customer-cluster bootstrap CI & empirical exceedance proportion (NOT a parametric p-value).",
        }
    return summary


def _paired_pa_vs_pb_bootstrap(
    y: np.ndarray,
    groups: np.ndarray,
    pa_probs: Dict[str, np.ndarray],
    pb_probs: Dict[str, np.ndarray],
    pa_fh_preds: Dict[str, np.ndarray],
    pb_fh_preds: Dict[str, np.ndarray],
    *,
    n_boot: int = 1000,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Paired customer-cluster bootstrap (PB minus Common-Cohort PA) across identical eligible accounts."""
    rng = np.random.default_rng(seed)
    cust_codes, _ = pd.factorize(groups)
    n_cust = int(cust_codes.max() + 1)
    models = list(pb_probs.keys())

    def _cust_cnts(pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.bincount(cust_codes, weights=((y == 1) & (pred == 1)).astype(np.int64), minlength=n_cust),
            np.bincount(cust_codes, weights=((y == 0) & (pred == 1)).astype(np.int64), minlength=n_cust),
            np.bincount(cust_codes, weights=((y == 1) & (pred == 0)).astype(np.int64), minlength=n_cust),
        )

    pa_cnt = {m: _cust_cnts(pa_fh_preds[m]) for m in models}
    pb_cnt = {m: _cust_cnts(pb_fh_preds[m]) for m in models}
    deltas = {m: {"auc": [], "ap": [], "f1_fh": []} for m in models}

    for _ in range(n_boot):
        drawn = rng.integers(0, n_cust, size=n_cust)
        mult = np.bincount(drawn, minlength=n_cust)
        rw = mult[cust_codes]
        nz = rw > 0
        yw, ww = y[nz], rw[nz]
        mf = mult.astype(np.float64)
        for m in models:
            da = float(roc_auc_score(yw, pb_probs[m][nz], sample_weight=ww) - roc_auc_score(yw, pa_probs[m][nz], sample_weight=ww))
            dp = float(average_precision_score(yw, pb_probs[m][nz], sample_weight=ww) - average_precision_score(yw, pa_probs[m][nz], sample_weight=ww))
            tp_a, fp_a, fn_a = (float(np.dot(mf, c)) for c in pa_cnt[m])
            tp_b, fp_b, fn_b = (float(np.dot(mf, c)) for c in pb_cnt[m])
            f1_a = (2.0 * tp_a) / max(2.0 * tp_a + fp_a + fn_a, 1e-12)
            f1_b = (2.0 * tp_b) / max(2.0 * tp_b + fp_b + fn_b, 1e-12)
            deltas[m]["auc"].append(da)
            deltas[m]["ap"].append(dp)
            deltas[m]["f1_fh"].append(f1_b - f1_a)

    out = {}
    for m in models:
        a, p, f = np.asarray(deltas[m]["auc"]), np.asarray(deltas[m]["ap"]), np.asarray(deltas[m]["f1_fh"])
        out[m] = {
            "n_boot": int(n_boot),
            "n_customer_clusters": int(n_cust),
            "delta_pb_minus_pa_auc_mean": round(float(a.mean()), 6),
            "delta_pb_minus_pa_auc_ci95": [round(float(np.percentile(a, 2.5)), 6), round(float(np.percentile(a, 97.5)), 6)],
            "delta_pb_minus_pa_ap_mean": round(float(p.mean()), 6),
            "delta_pb_minus_pa_ap_ci95": [round(float(np.percentile(p, 2.5)), 6), round(float(np.percentile(p, 97.5)), 6)],
            "delta_pb_minus_pa_f1_fh_mean": round(float(f.mean()), 6),
            "delta_pb_minus_pa_f1_fh_ci95": [round(float(np.percentile(f, 2.5)), 6), round(float(np.percentile(f, 97.5)), 6)],
        }
    return out


def run_pb_nested_evaluation(*, resume: bool = True, n_boot: int = 1000) -> Dict[str, Any]:
    ckpt_dir = PB_OUT_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    PB_MOD_OUT_DIR.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    res0 = check_resource_guardrails("pb_nested_start")
    peak_rss_gib = res0["python_rss_gib"]
    min_free_gib = res0["free_disk_gib"]

    def _track_res(tag: str) -> Dict[str, Any]:
        nonlocal peak_rss_gib, min_free_gib
        r = check_resource_guardrails(tag)
        peak_rss_gib = max(peak_rss_gib, r["python_rss_gib"])
        min_free_gib = min(min_free_gib, r["free_disk_gib"])
        return r

    prot0 = verify_protected_artifacts()
    assert prot0["all_matched"]

    cut_df = pd.read_parquet(PB_CUTOFF_PATH)
    elig = cut_df[cut_df["pb_eligible"]][["account_id", "customer_id", "fold_id", "is_mule"]].copy()
    test_accts = pd.read_parquet(TEST_ACCOUNTS_PATH, columns=["account_id"])
    assert len(set(elig["account_id"]).intersection(set(test_accts["account_id"]))) == 0
    assert int((elig.groupby("customer_id")["fold_id"].nunique() > 1).sum()) == 0

    mat_df = pd.read_parquet(PB_MATRIX_PATH)
    accts_meta = pd.read_parquet(ACCOUNTS_PATH, columns=["account_id", "branch_code", "product_code", "product_family"])
    accts_add = pd.read_parquet(ACCOUNTS_ADD_PATH, columns=["account_id", "scheme_code"])

    base = (
        elig.merge(mat_df, on="account_id", how="inner")
        .merge(accts_meta, on="account_id", how="left")
        .merge(accts_add, on="account_id", how="left")
        .sort_values("account_id")
        .reset_index(drop=True)
    )
    assert len(base) == len(elig) and base["account_id"].is_unique
    train_aid_set = set(base["account_id"].tolist())
    del mat_df, accts_meta, accts_add
    gc.collect()

    con = duckdb.connect()
    edges_df = con.execute(
        f"SELECT account_id, counterparty_id, gross_amount::DOUBLE AS vol FROM read_parquet('{PB_EDGES_PATH.as_posix()}')"
    ).df()
    con.close()
    edges_df = edges_df[edges_df["account_id"].isin(train_aid_set)].copy()
    gc.collect()
    _track_res("pb_inputs_loaded")

    y = base["is_mule"].to_numpy(dtype=np.int32)
    fold_arr = base["fold_id"].to_numpy(dtype=np.int32)
    groups = base["customer_id"].astype(str).to_numpy()

    all_static_cols = [c for c in base.columns if c.startswith(("ma_", "mb_", "mc_", "md_", "me_", "mf_", "mg_", "mh_", "mi_", "mj_", "mk_", "ml_", "mm_", "mp_"))]
    cols_e0 = select_e0_pb_baseline_cols(all_static_cols)
    cols_e3_add = [c for c in all_static_cols if c.startswith(("ma_", "mb_", "mc_", "md_", "me_", "mi_", "mj_", "mk_"))]
    cols_e3 = list(dict.fromkeys(cols_e0 + cols_e3_add))
    cols_e4a = list(all_static_cols)
    num_cols_for_n = [c for c in all_static_cols if pd.api.types.is_numeric_dtype(base[c])]

    oof_preds: Dict[str, np.ndarray] = {k: np.zeros(len(y), dtype=np.float64) for k in PB_MODEL_KEYS}
    tr_inner_oofs: Dict[str, Dict[int, np.ndarray]] = {k: {} for k in PB_MODEL_KEYS}
    timings: Dict[str, float] = {k: 0.0 for k in PB_MODEL_KEYS}
    feat_counts_per_fold: Dict[str, List[int]] = {k: [] for k in PB_MODEL_KEYS}
    best_iters: Dict[str, List[int]] = {"E0": [], "E5a": [], "E5d": [], "E6": [], "E7": []}

    no_manifests, pruning_manifests, cleanlab_manifests, stack_meta_records, fold_resource_log = [], [], [], [], []
    saved_bundle: Dict[str, Any] = {"fold_kept_cols": {}, "fold_e5a_lgb": [], "fold_meta": []}

    for fold in sorted(np.unique(fold_arr).tolist()):
        ckpt_npz = ckpt_dir / f"fold_{fold}.npz"
        ckpt_meta = ckpt_dir / f"fold_{fold}_meta.json"
        va_m = fold_arr == fold
        tr_m = fold_arr != fold
        y_tr, g_tr = y[tr_m], groups[tr_m]

        if resume and ckpt_npz.exists() and ckpt_meta.exists():
            d_npz = np.load(ckpt_npz)
            meta_j = json.loads(ckpt_meta.read_text(encoding="utf-8"))
            for k in PB_MODEL_KEYS:
                oof_preds[k][va_m] = d_npz[f"va__{k}"]
                tr_inner_oofs[k][fold] = d_npz[f"in__{k}"].copy()
                feat_counts_per_fold[k].append(int(meta_j["feat_counts"][k]))
                timings[k] += float(meta_j["timings"][k])
            for bk in best_iters:
                best_iters[bk].append(int(meta_j["best_iters"][bk]))
            no_manifests.append(meta_j["no_manifest"])
            pruning_manifests.append(meta_j["pruning_manifest"])
            cleanlab_manifests.append(meta_j["cleanlab_manifest"])
            stack_meta_records.append(meta_j["stack_meta"])
            fold_resource_log.append(meta_j["resource_telemetry"])
            d_npz.close()
            continue

        t_fold = time.perf_counter()
        f_timings: Dict[str, float] = {k: 0.0 for k in PB_MODEL_KEYS}
        f_counts: Dict[str, int] = {}
        f_iters: Dict[str, int] = {}
        va_fold_preds: Dict[str, np.ndarray] = {}

        # A. Outer E0, E3, E4a strictly tr_m -> va_m
        for eid, cols in [("E0_pb_baseline", cols_e0), ("E3_pb_flow_ch_geo_bal", cols_e3), ("E4a_pb_static_graph", cols_e4a)]:
            t0 = time.perf_counter()
            X_tr_c = base.loc[tr_m, cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            X_va_c = base.loc[va_m, cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            vp, _, nit = fit_predict_lgb_nested(X_tr_c, y_tr, g_tr, X_va_c, max_estimators=500, params={"num_leaves": 127}, seed=RANDOM_SEED)
            va_fold_preds[eid] = vp
            f_counts[eid] = len(cols)
            f_timings[eid] = time.perf_counter() - t0
            if eid == "E0_pb_baseline":
                f_iters["E0"] = nit
            del X_tr_c, X_va_c
        gc.collect()

        # B. Outer Module N/O strictly inside tr_m (using edges_pb ONLY!)
        t_no = time.perf_counter()
        no_tr, no_va, no_prov = build_fold_no_split(base, num_cols_for_n, edges_df, tr_m, va_m, y_tr, g_tr, seed=RANDOM_SEED)
        no_prov["outer_fold"] = int(fold)
        no_prov["edges_source"] = str(PB_EDGES_PATH)
        n_cols, o_cols = no_prov["n_cols"], no_prov["o_cols"]

        no_tr_idx = no_tr.set_index("account_id").loc[base.loc[tr_m, "account_id"]]
        no_va_idx = no_va.set_index("account_id").loc[base.loc[va_m, "account_id"]]
        tr_full_df = pd.concat([base.loc[tr_m, cols_e4a].reset_index(drop=True), no_tr_idx.reset_index(drop=True)], axis=1)
        va_full_df = pd.concat([base.loc[va_m, cols_e4a].reset_index(drop=True), no_va_idx.reset_index(drop=True)], axis=1)
        del no_tr, no_va, no_tr_idx, no_va_idx
        gc.collect()

        t0 = time.perf_counter()
        cols_e4b = cols_e4a + n_cols + o_cols
        X_tr_4b = tr_full_df[cols_e4b].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        X_va_4b = va_full_df[cols_e4b].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        va_fold_preds["E4b_pb_full_plus_NO"], _, _ = fit_predict_lgb_nested(
            X_tr_4b, y_tr, g_tr, X_va_4b, max_estimators=500, params={"num_leaves": 127}, seed=RANDOM_SEED
        )
        f_counts["E4b_pb_full_plus_NO"] = len(cols_e4b)
        f_timings["E4b_pb_full_plus_NO"] = (time.perf_counter() - t0) + (time.perf_counter() - t_no)
        del X_tr_4b, X_va_4b
        gc.collect()

        # C. Fold-Strict Pruning (purely on tr_m, protecting cols_e0)
        pr_info = fold_strict_prune(tr_full_df, cols_e4b, protected_cols=cols_e0, corr_threshold=0.992, seed=RANDOM_SEED)
        pr_info["outer_fold"] = int(fold)
        kept = pr_info["kept_cols"]
        saved_bundle["fold_kept_cols"][int(fold)] = kept

        X_tr_p = tr_full_df[kept].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        X_va_p = va_full_df[kept].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        del tr_full_df, va_full_df
        gc.collect()

        # D. Outer base learners (E5a, E6, E7, E8)
        t0 = time.perf_counter()
        va_lgb, m_lgb, it_lgb = fit_predict_lgb_nested(X_tr_p, y_tr, g_tr, X_va_p, max_estimators=500, params={"num_leaves": 127}, seed=RANDOM_SEED)
        f_timings["E5a_pb_pruned_lgb"] = time.perf_counter() - t0
        va_fold_preds["E5a_pb_pruned_lgb"] = va_lgb
        f_counts["E5a_pb_pruned_lgb"] = len(kept)
        f_iters["E5a"] = it_lgb
        saved_bundle["fold_e5a_lgb"].append(m_lgb)

        t0 = time.perf_counter()
        va_xgb, _, it_xgb = fit_predict_xgb_nested(X_tr_p, y_tr, g_tr, X_va_p, max_estimators=300, seed=RANDOM_SEED)
        f_timings["E6_pb_pruned_xgb"] = time.perf_counter() - t0
        va_fold_preds["E6_pb_pruned_xgb"] = va_xgb
        f_counts["E6_pb_pruned_xgb"] = len(kept)
        f_iters["E6"] = it_xgb

        t0 = time.perf_counter()
        va_cb, _, it_cb = fit_predict_cb_nested(X_tr_p, y_tr, g_tr, X_va_p, max_iterations=400, seed=RANDOM_SEED)
        f_timings["E7_pb_pruned_cb"] = time.perf_counter() - t0
        va_fold_preds["E7_pb_pruned_cb"] = va_cb
        f_counts["E7_pb_pruned_cb"] = len(kept)
        f_iters["E7"] = it_cb

        t0 = time.perf_counter()
        va_et, _, _ = fit_predict_et_nested(X_tr_p, y_tr, X_va_p, seed=RANDOM_SEED)
        f_timings["E8_pb_pruned_et"] = time.perf_counter() - t0
        va_fold_preds["E8_pb_pruned_et"] = va_et
        f_counts["E8_pb_pruned_et"] = len(kept)

        # E. Inner 4-Fold Customer-Grouped Cross-Fitting inside tr_m ONLY for ALL models
        # (Feeds E5d Cleanlab, E10 Stack, E12/E12b calibration, AND R2 strict inner thresholds for ALL 13 models!)
        t_in = time.perf_counter()
        tr_base_sub = base.loc[tr_m].reset_index(drop=True)
        inner_splits = _safe_inner_group_splits(y_tr, g_tr, desired_splits=4, seed=RANDOM_SEED)

        in_oof_e0 = np.zeros(len(y_tr), dtype=np.float64)
        in_oof_e3 = np.zeros(len(y_tr), dtype=np.float64)
        in_oof_e4a = np.zeros(len(y_tr), dtype=np.float64)
        in_oof_e4b = np.zeros(len(y_tr), dtype=np.float64)
        in_oof_lgb = np.zeros(len(y_tr), dtype=np.float64)
        in_oof_e5d = np.zeros(len(y_tr), dtype=np.float64)
        in_oof_xgb = np.zeros(len(y_tr), dtype=np.float64)
        in_oof_cb = np.zeros(len(y_tr), dtype=np.float64)
        in_oof_et = np.zeros(len(y_tr), dtype=np.float64)
        in_oof_mlp = np.zeros(len(y_tr), dtype=np.float64)

        mlp_payload: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = [("outer", X_tr_p, y_tr, X_va_p)]
        inner_iva_idx: Dict[str, np.ndarray] = {}

        for s_idx, (itr, iva) in enumerate(inner_splits):
            assert len(set(g_tr[itr]) & set(g_tr[iva])) == 0
            itr_mask = np.zeros(len(y_tr), dtype=bool)
            iva_mask = np.zeros(len(y_tr), dtype=bool)
            itr_mask[itr] = True
            iva_mask[iva] = True
            yi_tr, gi_tr = y_tr[itr], g_tr[itr]

            for cols_sub, dst_arr in [(cols_e0, in_oof_e0), (cols_e3, in_oof_e3), (cols_e4a, in_oof_e4a)]:
                Xi_t = tr_base_sub.loc[itr_mask, cols_sub].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
                Xi_v = tr_base_sub.loc[iva_mask, cols_sub].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
                dst_arr[iva], _, _ = fit_predict_lgb_nested(Xi_t, yi_tr, gi_tr, Xi_v, max_estimators=500, params={"num_leaves": 127}, seed=RANDOM_SEED)
                del Xi_t, Xi_v

            ino_tr, ino_va, _ = build_fold_no_split(tr_base_sub, num_cols_for_n, edges_df, itr_mask, iva_mask, yi_tr, gi_tr, seed=RANDOM_SEED)
            itr_aids = tr_base_sub.loc[itr_mask, "account_id"]
            iva_aids = tr_base_sub.loc[iva_mask, "account_id"]
            df_itr = pd.concat([tr_base_sub.loc[itr_mask, cols_e4a].reset_index(drop=True), ino_tr.set_index("account_id").loc[itr_aids].reset_index(drop=True)], axis=1)
            df_iva = pd.concat([tr_base_sub.loc[iva_mask, cols_e4a].reset_index(drop=True), ino_va.set_index("account_id").loc[iva_aids].reset_index(drop=True)], axis=1)
            del ino_tr, ino_va

            Xi_tr_4b = df_itr[cols_e4b].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            Xi_va_4b = df_iva[cols_e4b].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            in_oof_e4b[iva], _, _ = fit_predict_lgb_nested(Xi_tr_4b, yi_tr, gi_tr, Xi_va_4b, max_estimators=500, params={"num_leaves": 127}, seed=RANDOM_SEED)
            del Xi_tr_4b, Xi_va_4b

            in_pr = fold_strict_prune(df_itr, cols_e4b, protected_cols=cols_e0, corr_threshold=0.992, seed=RANDOM_SEED)
            in_kept = in_pr["kept_cols"]
            Xi_tr = df_itr[in_kept].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            Xi_va = df_iva[in_kept].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)

            in_oof_lgb[iva], _, _ = fit_predict_lgb_nested(Xi_tr, yi_tr, gi_tr, Xi_va, max_estimators=500, params={"num_leaves": 127}, seed=RANDOM_SEED)
            in_oof_e5d[iva], _ = compute_inner_cleanlab_lgb_prediction(Xi_tr, yi_tr, gi_tr, Xi_va, max_estimators=500, num_leaves=127, seed=RANDOM_SEED)
            in_oof_xgb[iva], _, _ = fit_predict_xgb_nested(Xi_tr, yi_tr, gi_tr, Xi_va, max_estimators=300, seed=RANDOM_SEED)
            in_oof_cb[iva], _, _ = fit_predict_cb_nested(Xi_tr, yi_tr, gi_tr, Xi_va, max_iterations=400, seed=RANDOM_SEED)
            in_oof_et[iva], _, _ = fit_predict_et_nested(Xi_tr, yi_tr, Xi_va, seed=RANDOM_SEED)

            tag = f"in_{s_idx}"
            mlp_payload.append((tag, Xi_tr, yi_tr, Xi_va))
            inner_iva_idx[tag] = iva

            del df_itr, df_iva, Xi_tr, Xi_va
            gc.collect()

        t_mlp = time.perf_counter()
        mlp_res = _fit_predict_mlp_batch_cuda(mlp_payload, ckpt_dir / f"mlp_fold_{fold}")
        f_timings["E9a_pb_pruned_mlp"] = time.perf_counter() - t_mlp
        va_mlp = mlp_res["outer"]
        va_fold_preds["E9a_pb_pruned_mlp"] = va_mlp
        f_counts["E9a_pb_pruned_mlp"] = len(kept)
        for tag, iva_arr in inner_iva_idx.items():
            in_oof_mlp[iva_arr] = mlp_res[tag]
        del mlp_payload, mlp_res
        gc.collect()

        # F. Outer E5d Cleanlab strictly inside tr_m (using outer-tr inner-OOF in_oof_lgb -> va_m)
        t0 = time.perf_counter()
        cl_probs = np.column_stack([1.0 - in_oof_lgb, in_oof_lgb])
        cl_tr_flags = find_label_issues(labels=y_tr, pred_probs=cl_probs, return_indices_ranked_by=None, n_jobs=1)
        sw_tr = np.where(cl_tr_flags, 0.35, 1.0).astype(np.float32)
        va_sw, _, it_sw = fit_predict_lgb_nested(
            X_tr_p, y_tr, g_tr, X_va_p, sample_weight_tr=sw_tr, max_estimators=500, params={"num_leaves": 127}, seed=RANDOM_SEED
        )
        va_fold_preds["E5d_pb_cleanlab_lgb"] = va_sw
        f_counts["E5d_pb_cleanlab_lgb"] = len(kept)
        f_iters["E5d"] = it_sw
        f_timings["E5d_pb_cleanlab_lgb"] = time.perf_counter() - t0
        cl_rec = {
            "outer_fold": int(fold),
            "tr_rows": int(len(y_tr)),
            "cleanlab_tr_flagged_count": int(cl_tr_flags.sum()),
            "cleanlab_tr_pos_flagged": int((cl_tr_flags & (y_tr == 1)).sum()),
            "cleanlab_tr_neg_flagged": int((cl_tr_flags & (y_tr == 0)).sum()),
            "post_cutoff_weighting_applied": False,
            "va_labels_touched": False,
        }
        del X_tr_p, X_va_p
        gc.collect()

        # G. E10 2-Level Nested Tabular Stack via StratifiedGroupKFold(3) inside tr_m
        Z_tr = np.column_stack([_to_logit(in_oof_lgb), _to_logit(in_oof_xgb), _to_logit(in_oof_cb), _to_logit(in_oof_et), _to_logit(in_oof_mlp)])
        Z_va = np.column_stack([_to_logit(va_lgb), _to_logit(va_xgb), _to_logit(va_cb), _to_logit(va_et), _to_logit(va_mlp)])
        sgkf_meta = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED).split(Z_tr, y_tr, groups=g_tr))
        meta = LogisticRegressionCV(Cs=10, cv=sgkf_meta, max_iter=500, random_state=RANDOM_SEED).fit(Z_tr, y_tr)
        va_stack = meta.predict_proba(Z_va)[:, 1]
        va_fold_preds["E10_pb_nested_tabular_stack"] = va_stack
        f_counts["E10_pb_nested_tabular_stack"] = 5
        f_timings["E10_pb_nested_tabular_stack"] = time.perf_counter() - t_in
        saved_bundle["fold_meta"].append(meta)

        in_meta_oof = np.zeros(len(y_tr), dtype=np.float64)
        for mitr, miva in sgkf_meta:
            sub_m = LogisticRegression(C=float(meta.C_[0]), max_iter=500).fit(Z_tr[mitr], y_tr[mitr])
            in_meta_oof[miva] = sub_m.predict_proba(Z_tr[miva])[:, 1]

        stack_rec = {
            "outer_fold": int(fold),
            "meta_cv_type": "StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)",
            "chosen_C": float(meta.C_[0]),
            "intercept": round(float(meta.intercept_[0]), 5),
            "coefs_lgb_xgb_cb_et_mlp": [round(float(c), 5) for c in meta.coef_[0]],
        }

        # H. Nested Calibration (tr_m inner-OOF -> va_m) + R2 Strictly Out-of-Sample Inner-OOF Calibration
        iso = IsotonicRegression(out_of_bounds="clip").fit(in_oof_lgb, y_tr)
        va_fold_preds["E12_pb_isotonic_lgb"] = iso.transform(va_lgb)
        f_counts["E12_pb_isotonic_lgb"] = 1
        in_oof_e12 = compute_inner_oof_isotonic(in_oof_lgb, y_tr, inner_splits)

        platt = LogisticRegression(C=1.0, max_iter=300).fit(_to_logit(in_meta_oof).reshape(-1, 1), y_tr)
        va_fold_preds["E12b_pb_platt_stack"] = platt.predict_proba(_to_logit(va_stack).reshape(-1, 1))[:, 1]
        f_counts["E12b_pb_platt_stack"] = 1
        in_oof_e12b = compute_inner_oof_platt(in_meta_oof, y_tr, g_tr, n_splits=3, seed=RANDOM_SEED)

        fold_in_map = {
            "E0_pb_baseline": in_oof_e0,
            "E3_pb_flow_ch_geo_bal": in_oof_e3,
            "E4a_pb_static_graph": in_oof_e4a,
            "E4b_pb_full_plus_NO": in_oof_e4b,
            "E5a_pb_pruned_lgb": in_oof_lgb,
            "E5d_pb_cleanlab_lgb": in_oof_e5d,
            "E6_pb_pruned_xgb": in_oof_xgb,
            "E7_pb_pruned_cb": in_oof_cb,
            "E8_pb_pruned_et": in_oof_et,
            "E9a_pb_pruned_mlp": in_oof_mlp,
            "E10_pb_nested_tabular_stack": in_meta_oof,
            "E12_pb_isotonic_lgb": in_oof_e12,
            "E12b_pb_platt_stack": in_oof_e12b,
        }

        for k in PB_MODEL_KEYS:
            oof_preds[k][va_m] = va_fold_preds[k]
            tr_inner_oofs[k][fold] = fold_in_map[k]
            feat_counts_per_fold[k].append(int(f_counts[k]))
            timings[k] += float(f_timings[k])
        for bk in best_iters:
            best_iters[bk].append(int(f_iters[bk]))

        r_fold = _track_res(f"pb_outer_fold_{fold}_done")
        r_fold["fold_duration_s"] = round(time.perf_counter() - t_fold, 2)
        fold_res_rec = {"outer_fold": int(fold), **r_fold}
        no_manifests.append(no_prov)
        pruning_manifests.append({k: v for k, v in pr_info.items() if k != "kept_cols"} | {"kept_count": len(kept)})
        cleanlab_manifests.append(cl_rec)
        stack_meta_records.append(stack_rec)
        fold_resource_log.append(fold_res_rec)

        save_arrs = {f"va__{k}": va_fold_preds[k] for k in PB_MODEL_KEYS} | {f"in__{k}": fold_in_map[k] for k in PB_MODEL_KEYS}
        tmp_npz = ckpt_npz.with_suffix(".tmp.npz")
        np.savez(tmp_npz, **save_arrs)
        tmp_npz.replace(ckpt_npz)

        meta_payload = {
            "outer_fold": int(fold),
            "feat_counts": f_counts,
            "timings": f_timings,
            "best_iters": f_iters,
            "no_manifest": no_prov,
            "pruning_manifest": pruning_manifests[-1],
            "cleanlab_manifest": cl_rec,
            "stack_meta": stack_rec,
            "resource_telemetry": fold_res_rec,
        }
        tmp_js = ckpt_meta.with_suffix(".tmp.json")
        tmp_js.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
        tmp_js.replace(ckpt_meta)
        gc.collect()

    # Aggregate Protocol B metrics across all 13 strictly nested models (using strict inner-OOF thresholds ONLY!)
    fold_metric_rows: List[Dict[str, Any]] = []
    agg_experiments: List[Dict[str, Any]] = []
    calib_summary: Dict[str, Any] = {}
    pb_fh_binary: Dict[str, np.ndarray] = {}
    pb_050_binary: Dict[str, np.ndarray] = {}

    for k in PB_MODEL_KEYS:
        p = oof_preds[k]
        p50 = (p >= 0.50).astype(np.int32)
        pred_fh = np.zeros(len(y), dtype=np.int32)
        fh_ths: List[float] = []
        aucs_f, aps_f = [], []

        for idx_f, f_id in enumerate(sorted(np.unique(fold_arr).tolist())):
            tr_m = fold_arr != f_id
            va_m = fold_arr == f_id
            th_tr = float(best_f1_over_grid(y[tr_m], tr_inner_oofs[k][f_id])["best_threshold"])
            fh_ths.append(round(th_tr, 2))
            va_p_fh = (p[va_m] >= th_tr).astype(np.int32)
            va_p_50 = (p[va_m] >= 0.50).astype(np.int32)
            pred_fh[va_m] = va_p_fh

            auc_v = round(float(roc_auc_score(y[va_m], p[va_m])), 6)
            ap_v = round(float(average_precision_score(y[va_m], p[va_m])), 6)
            aucs_f.append(auc_v)
            aps_f.append(ap_v)
            cm50 = _cm_dict(y[va_m], va_p_50)
            cmfh = _cm_dict(y[va_m], va_p_fh)
            fold_metric_rows.append({
                "experiment_id": k,
                "fold_id": int(f_id),
                "va_n": int(va_m.sum()),
                "va_pos": int(y[va_m].sum()),
                "va_prevalence": round(float(y[va_m].mean()), 6),
                "feature_count": int(feat_counts_per_fold[k][idx_f]),
                "roc_auc": auc_v,
                "pr_auc": ap_v,
                "brier": round(float(brier_score_loss(y[va_m], p[va_m])), 6),
                "ece_10bin": round(compute_ece(y[va_m], p[va_m]), 6),
                "inner_oof_threshold": round(th_tr, 2),
                "f1_fold_honest": round(float(f1_score(y[va_m], va_p_fh, zero_division=0)), 6),
                "prec_fh": round(float(precision_score(y[va_m], va_p_fh, zero_division=0)), 6),
                "rec_fh": round(float(recall_score(y[va_m], va_p_fh, zero_division=0)), 6),
                "f1_fixed_050": round(float(f1_score(y[va_m], va_p_50, zero_division=0)), 6),
                "prec_050": round(float(precision_score(y[va_m], va_p_50, zero_division=0)), 6),
                "rec_050": round(float(recall_score(y[va_m], va_p_50, zero_division=0)), 6),
                "tp_fh": cmfh["tp"], "fp_fh": cmfh["fp"], "fn_fh": cmfh["fn"], "tn_fh": cmfh["tn"],
                "tp_050": cm50["tp"], "fp_050": cm50["fp"], "fn_050": cm50["fn"], "tn_050": cm50["tn"],
            })

        pb_fh_binary[k] = pred_fh
        pb_050_binary[k] = p50
        agg_rec = {
            "experiment_id": k,
            "feature_counts_per_fold": feat_counts_per_fold[k],
            "roc_auc": round(float(roc_auc_score(y, p)), 6),
            "pr_auc": round(float(average_precision_score(y, p)), 6),
            "brier": round(float(brier_score_loss(y, p)), 6),
            "ece_10bin": round(compute_ece(y, p), 6),
            "f1_fold_honest": round(float(f1_score(y, pred_fh, zero_division=0)), 6),
            "prec_fold_honest": round(float(precision_score(y, pred_fh, zero_division=0)), 6),
            "rec_fold_honest": round(float(recall_score(y, pred_fh, zero_division=0)), 6),
            "confusion_matrix_fold_honest": _cm_dict(y, pred_fh),
            "fold_honest_thresholds": fh_ths,
            "f1_fixed_050": round(float(f1_score(y, p50, zero_division=0)), 6),
            "prec_fixed_050": round(float(precision_score(y, p50, zero_division=0)), 6),
            "rec_fixed_050": round(float(recall_score(y, p50, zero_division=0)), 6),
            "confusion_matrix_fixed_050": _cm_dict(y, p50),
            "fold_roc_auc_mean": round(float(np.mean(aucs_f)), 6),
            "fold_roc_auc_std": round(float(np.std(aucs_f, ddof=1)), 6),
            "fold_pr_auc_mean": round(float(np.mean(aps_f)), 6),
            "fold_pr_auc_std": round(float(np.std(aps_f, ddof=1)), 6),
            "runtime_s": round(timings[k], 2),
        }
        agg_experiments.append(agg_rec)
        calib_summary[k] = {
            "mean_pred_prob": round(float(p.mean()), 6),
            "true_prevalence": round(float(y.mean()), 6),
            "brier": agg_rec["brier"],
            "ece_10bin": agg_rec["ece_10bin"],
            "deciles": _decile_calibration(y, p, 10),
        }

    # Within-Protocol-B paired customer-cluster bootstrap vs E0_pb_baseline (AUC, PR-AUC, F1_FH, F1_050)
    cand_keys = [k for k in PB_MODEL_KEYS if k != "E0_pb_baseline"]
    boot_auc_ap = _cluster_bootstrap_auc_ap(y, groups, oof_preds["E0_pb_baseline"], {k: oof_preds[k] for k in cand_keys}, n_boot=n_boot, seed=RANDOM_SEED)
    boot_f1_fh = cluster_bootstrap_binary_f1(y, groups, pb_fh_binary["E0_pb_baseline"], {k: pb_fh_binary[k] for k in cand_keys}, n_boot=n_boot, seed=RANDOM_SEED)
    boot_f1_050 = cluster_bootstrap_binary_f1(y, groups, pb_050_binary["E0_pb_baseline"], {k: pb_050_binary[k] for k in cand_keys}, n_boot=n_boot, seed=RANDOM_SEED)

    # Full & Common-Cohort Protocol A vs Protocol B Comparison (read-only R1 & R2 files)
    pa_oof = pd.read_parquet(R1_OUT_DIR / "outer_oof_predictions.parquet").sort_values("account_id").reset_index(drop=True)
    r2_agg = json.loads((R2_OUT_DIR / "corrected_aggregate_metrics.json").read_text(encoding="utf-8"))
    r2_map = {e["experiment_id"]: e for e in r2_agg["experiments"]}

    # Extract exact common cohort (`account_id` in base == 95,876 eligible accounts)
    pa_common = base[["account_id", "fold_id", "is_mule"]].merge(pa_oof.drop(columns=["fold_id", "is_mule"], errors="ignore"), on="account_id", how="inner")
    assert len(pa_common) == len(base) and np.array_equal(pa_common["account_id"].to_numpy(), base["account_id"].to_numpy())

    # Separately compute Frozen 1-level Protocol A Transformer reference metrics ONLY as un-censored caveat
    eval_v2 = pd.read_parquet(EVAL_V2_OOF_PATH)[["account_id", "temporal_transformer_score"]]
    tx_common = base[["account_id", "is_mule"]].merge(eval_v2, on="account_id", how="inner")
    e9b_tx_ref = {
        "status": "FROZEN_PROTOCOL_A_ONLY_NOT_RETRAINED_FOR_PROTOCOL_B",
        "common_cohort_roc_auc_uncensored_ref": round(float(roc_auc_score(tx_common["is_mule"], tx_common["temporal_transformer_score"])), 6),
        "common_cohort_pr_auc_uncensored_ref": round(float(average_precision_score(tx_common["is_mule"], tx_common["temporal_transformer_score"])), 6),
        "common_cohort_f1_050_uncensored_ref": round(float(f1_score(tx_common["is_mule"], (tx_common["temporal_transformer_score"] >= 0.50).astype(int), zero_division=0)), 6),
    }

    pa_common_probs: Dict[str, np.ndarray] = {}
    pa_common_fh_preds: Dict[str, np.ndarray] = {}
    pa_vs_pb_rows: List[Dict[str, Any]] = []
    pb_agg_map = {e["experiment_id"]: e for e in agg_experiments}

    for pb_k, pa_k in PA_TO_PB_MAP.items():
        pa_r2 = r2_map[pa_k]
        pa_p = pa_common[pa_k].to_numpy(dtype=np.float64)
        pa_common_probs[pb_k] = pa_p
        # Recompute R2 fold-honest binary predictions cleanly on common cohort using exact R2 inner thresholds
        ths_r2 = pa_r2["corrected_fold_honest_thresholds"]
        pa_pred_fh = np.zeros(len(y), dtype=np.int32)
        for f_id in sorted(np.unique(fold_arr).tolist()):
            m_f = fold_arr == f_id
            pa_pred_fh[m_f] = (pa_p[m_f] >= float(ths_r2[int(f_id) - 1])).astype(np.int32)
        pa_common_fh_preds[pb_k] = pa_pred_fh
        pa_pred_050 = (pa_p >= 0.50).astype(np.int32)

        pb_rec = pb_agg_map[pb_k]
        pa_comm_auc = round(float(roc_auc_score(y, pa_p)), 6)
        pa_comm_ap = round(float(average_precision_score(y, pa_p)), 6)
        pa_comm_f1_fh = round(float(f1_score(y, pa_pred_fh, zero_division=0)), 6)
        pa_comm_f1_050 = round(float(f1_score(y, pa_pred_050, zero_division=0)), 6)

        pa_vs_pb_rows.append({
            "pb_experiment_id": pb_k,
            "pa_experiment_id": pa_k,
            "pa_full_96091": {
                "roc_auc": pa_r2["roc_auc_unchanged"],
                "pr_auc": pa_r2["pr_auc_unchanged"],
                "f1_fh_r2": pa_r2["corrected_f1_fh"],
                "f1_050": pa_r2["f1_fixed_050_unchanged"],
                "brier": pa_r2["brier_unchanged"],
                "ece": pa_r2["ece_10bin_unchanged"],
            },
            "pa_common_95876": {
                "roc_auc": pa_comm_auc,
                "pr_auc": pa_comm_ap,
                "f1_fh_r2": pa_comm_f1_fh,
                "prec_fh_r2": round(float(precision_score(y, pa_pred_fh, zero_division=0)), 6),
                "rec_fh_r2": round(float(recall_score(y, pa_pred_fh, zero_division=0)), 6),
                "f1_050": pa_comm_f1_050,
                "brier": round(float(brier_score_loss(y, pa_p)), 6),
                "ece": round(compute_ece(y, pa_p), 6),
                "cm_fh": _cm_dict(y, pa_pred_fh),
            },
            "pb_eligible_95876": {
                "roc_auc": pb_rec["roc_auc"],
                "pr_auc": pb_rec["pr_auc"],
                "f1_fh": pb_rec["f1_fold_honest"],
                "prec_fh": pb_rec["prec_fold_honest"],
                "rec_fh": pb_rec["rec_fold_honest"],
                "f1_050": pb_rec["f1_fixed_050"],
                "brier": pb_rec["brier"],
                "ece": pb_rec["ece_10bin"],
                "cm_fh": pb_rec["confusion_matrix_fold_honest"],
            },
            "delta_pb_minus_pa_common": {
                "roc_auc": round(pb_rec["roc_auc"] - pa_comm_auc, 6),
                "pr_auc": round(pb_rec["pr_auc"] - pa_comm_ap, 6),
                "f1_fh": round(pb_rec["f1_fold_honest"] - pa_comm_f1_fh, 6),
                "f1_050": round(pb_rec["f1_fixed_050"] - pa_comm_f1_050, 6),
            },
        })

    paired_pa_pb_boot = _paired_pa_vs_pb_bootstrap(
        y, groups, pa_common_probs, oof_preds, pa_common_fh_preds, pb_fh_binary, n_boot=n_boot, seed=RANDOM_SEED
    )

    # Error shift analysis on top strictly nested stack E10 & Cleanlab E5d over identical 95,876 accounts
    error_shift_analysis = {}
    for pb_k in ("E10_pb_nested_tabular_stack", "E5d_pb_cleanlab_lgb"):
        a_hit = pa_common_fh_preds[pb_k] == 1
        b_hit = pb_fh_binary[pb_k] == 1
        pos_mask = y == 1
        neg_mask = y == 0
        error_shift_analysis[pb_k] = {
            "tp_both_pa_and_pb": int((pos_mask & a_hit & b_hit).sum()),
            "tp_pa_only_missed_in_pb": int((pos_mask & a_hit & ~b_hit).sum()),
            "tp_pb_only_missed_in_pa": int((pos_mask & ~a_hit & b_hit).sum()),
            "fn_missed_by_both": int((pos_mask & ~a_hit & ~b_hit).sum()),
            "fp_both_pa_and_pb": int((neg_mask & a_hit & b_hit).sum()),
            "fp_pa_only": int((neg_mask & a_hit & ~b_hit).sum()),
            "fp_pb_only": int((neg_mask & ~a_hit & b_hit).sum()),
        }

    # Save machine-readable artifacts
    oof_out = base[["account_id", "customer_id", "fold_id", "is_mule"]].copy()
    for k in PB_MODEL_KEYS:
        oof_out[k] = oof_preds[k]
    oof_out.to_parquet(PB_OUT_DIR / "pb_outer_oof_predictions.parquet", index=False)
    pd.DataFrame(fold_metric_rows).to_csv(PB_OUT_DIR / "pb_fold_metrics.csv", index=False)

    res_end = _track_res("pb_nested_end")
    tmp_bytes = sum(f.stat().st_size for f in ckpt_dir.rglob("*") if f.is_file())

    agg_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "B_PRE_ALERT_STRICT_NESTED",
        "eligible_accounts": int(len(base)),
        "positives": int(y.sum()),
        "true_prevalence_pct": round(float(y.mean()) * 100.0, 4),
        "unique_customers": int(base["customer_id"].nunique()),
        "e10b_status": "EXCLUDED_NON_NESTED_TRANSFORMER_META",
        "e9b_transformer_ref_note": e9b_tx_ref,
        "experiments": agg_experiments,
    }
    (PB_OUT_DIR / "pb_aggregate_metrics.json").write_text(json.dumps(agg_payload, indent=2), encoding="utf-8")
    (PB_OUT_DIR / "pb_calibration_metrics.json").write_text(json.dumps(calib_summary, indent=2), encoding="utf-8")
    (PB_OUT_DIR / "pb_bootstrap_results.json").write_text(
        json.dumps({"delta_auc_ap_vs_e0": boot_auc_ap, "delta_f1_fh_vs_e0": boot_f1_fh, "delta_f1_050_vs_e0": boot_f1_050}, indent=2),
        encoding="utf-8",
    )
    (PB_OUT_DIR / "pa_vs_pb_comparison.json").write_text(
        json.dumps({"common_cohort_accounts": int(len(base)), "rows": pa_vs_pb_rows, "paired_pa_vs_pb_bootstrap": paired_pa_pb_boot, "error_shift_analysis": error_shift_analysis, "e9b_uncensored_ref": e9b_tx_ref}, indent=2),
        encoding="utf-8",
    )
    manifest_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "nested_validation_protocol": "2-level nested StratifiedGroupKFold (5 outer x 4 inner) + StratifiedGroupKFold(3) meta-CV + ALL-13 R2 inner-OOF thresholds",
        "optuna_enabled": False,
        "test_predictions_generated": False,
        "frozen_transformer_retrained": False,
        "edges_source": str(PB_EDGES_PATH),
        "matrix_source": str(PB_MATRIX_PATH),
        "e0_pb_feature_count": len(cols_e0),
        "no_provenance_manifests": no_manifests,
        "pruning_manifests": pruning_manifests,
        "cleanlab_manifests": cleanlab_manifests,
        "stack_meta_coefficients": stack_meta_records,
    }
    (PB_OUT_DIR / "pb_experiment_manifest.json").write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    telem_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_s": round(time.perf_counter() - t_start, 2),
        "peak_python_rss_gib": round(peak_rss_gib, 3),
        "min_free_disk_gib": round(min_free_gib, 3),
        "end_free_disk_gib": res_end["free_disk_gib"],
        "checkpoint_dir_mb": round(tmp_bytes / (1024 ** 2), 2),
        "per_experiment_runtime_s": {k: round(v, 2) for k, v in timings.items()},
        "per_outer_fold_telemetry": fold_resource_log,
    }
    (PB_OUT_DIR / "pb_resource_telemetry.json").write_text(json.dumps(telem_payload, indent=2), encoding="utf-8")

    if saved_bundle["fold_e5a_lgb"]:
        joblib.dump(saved_bundle, PB_MOD_OUT_DIR / "pb_nested_bundle.joblib")

    return {"aggregate": agg_payload, "telemetry": telem_payload}


if __name__ == "__main__":
    out = run_pb_nested_evaluation(resume=True, n_boot=1000)
    print("PB_NESTED_COMPLETE_OK | runtime_s:", out["telemetry"]["total_runtime_s"], "| peak_python_rss_gib:", out["telemetry"]["peak_python_rss_gib"])
