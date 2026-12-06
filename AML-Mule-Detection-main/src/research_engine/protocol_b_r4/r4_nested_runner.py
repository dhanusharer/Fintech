"""
src/research_engine/protocol_b_r4/r4_nested_runner.py
R4: Full-Corpus Strictly 2-Level Nested Optuna Hyperparameter Tuning & Calibration Study
for Protocol B (95,876 eligible pre-alert accounts).

Absolute Guarantees:
  - Preserves ALL R1, R2, R3 Protocol B outputs, frozen Transformer, and all 11 protected artifacts.
  - Zero outer validation (`va_m`) exposure during Optuna HPO, pruning, Module N/O, Cleanlab, stacking,
    calibration, or R2 threshold optimization.
  - Atomic per-outer-fold checkpoints under `output/research_v3_nested/r4_optuna_pb/checkpoints/`.
  - Runs paired customer-cluster bootstrap (`B=1000`, `95,607` clusters) both vs `E0_pb_baseline`
    AND directly paired against untuned R3 Protocol B counterparts.
  - CLI modes: `--smoke` (fast 402-row smoke gate) and `--full` (resumable 5-fold corpus run).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

import duckdb
import joblib
import numpy as np
import optuna
import pandas as pd
import psutil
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
    RANDOM_SEED,
    ROOT_DIR,
    TEST_ACCOUNTS_PATH,
    check_resource_guardrails,
)
from src.research_engine.nested_v3.base_estimators import fit_predict_mlp_nested
from src.research_engine.nested_v3.fold_ops import (
    _safe_inner_group_splits,
    build_fold_no_split,
    fold_strict_prune,
)
from src.research_engine.nested_v3.full_r1_runner import _decile_calibration
from src.research_engine.nested_v3.threshold_remediation_r2 import cluster_bootstrap_binary_f1
from src.research_engine.protocol_b.cutoff_and_audit import PB_CUTOFF_PATH, verify_protected_artifacts
from src.research_engine.protocol_b.pb_features import PB_EDGES_PATH, PB_MATRIX_PATH, select_e0_pb_baseline_cols
from src.research_engine.protocol_b.pb_nested_runner import _cluster_bootstrap_auc_ap
from src.research_engine.protocol_b_r4.calibration_suite import (
    compute_inner_oof_calibrated,
    fit_apply_calibrator,
    to_logit,
)
from src.research_engine.protocol_b_r4.optuna_tuner import (
    InnerFoldSlice,
    tune_catboost_nested,
    tune_cleanlab_lgbm_nested,
    tune_et_nested,
    tune_lgbm_nested,
    tune_simplex_meta_blend,
    tune_xgb_nested,
)

R3_OUT_DIR = ROOT_DIR / "output" / "research_v3_nested" / "full_protocol_b"
R4_OUT_DIR = ROOT_DIR / "output" / "research_v3_nested" / "r4_optuna_pb"
R4_CKPT_DIR = R4_OUT_DIR / "checkpoints"
R4_MOD_DIR = ROOT_DIR / "models" / "research_v3_nested" / "r4_optuna_pb"
R4_REP_DIR = ROOT_DIR / "reports" / "remediation_r1" / "protocol_b_r4"

R4_MODEL_KEYS = [
    "E5a_r4_opt_lgb",
    "E5d_r4_opt_cleanlab_lgb",
    "E6_r4_opt_xgb",
    "E7_r4_opt_cb",
    "E8_r4_opt_et",
    "E9a_r3_anchor_mlp",
    "E10_r4_opt_5fam_stack",
    "E10_r4_opt_6fam_stack",
    "E10_r4_opt_elastic_stack",
    "E10_r4_opt_simplex_blend",
    "E12a_r4_iso_opt_lgb",
    "E12b_r4_platt_5fam_stack",
    "E12c_r4_temp_5fam_stack",
    "E12d_r4_beta_5fam_stack",
    "E12e_r4_iso_5fam_stack",
    "E12f_r4_beta_6fam_stack",
    "E12g_r4_platt_6fam_stack",
]

R4_TO_R3_PAIR = {
    "E5a_r4_opt_lgb": "E5a_pb_pruned_lgb",
    "E5d_r4_opt_cleanlab_lgb": "E5d_pb_cleanlab_lgb",
    "E6_r4_opt_xgb": "E6_pb_pruned_xgb",
    "E7_r4_opt_cb": "E7_pb_pruned_cb",
    "E8_r4_opt_et": "E8_pb_pruned_et",
    "E9a_r3_anchor_mlp": "E9a_pb_pruned_mlp",
    "E10_r4_opt_5fam_stack": "E10_pb_nested_tabular_stack",
    "E10_r4_opt_6fam_stack": "E10_pb_nested_tabular_stack",
    "E10_r4_opt_elastic_stack": "E10_pb_nested_tabular_stack",
    "E10_r4_opt_simplex_blend": "E10_pb_nested_tabular_stack",
    "E12a_r4_iso_opt_lgb": "E12_pb_isotonic_lgb",
    "E12b_r4_platt_5fam_stack": "E12b_pb_platt_stack",
    "E12c_r4_temp_5fam_stack": "E12b_pb_platt_stack",
    "E12d_r4_beta_5fam_stack": "E12b_pb_platt_stack",
    "E12e_r4_iso_5fam_stack": "E12b_pb_platt_stack",
    "E12f_r4_beta_6fam_stack": "E12b_pb_platt_stack",
    "E12g_r4_platt_6fam_stack": "E12b_pb_platt_stack",
}


def ensure_r4_dirs() -> None:
    for d in (R4_OUT_DIR, R4_CKPT_DIR, R4_MOD_DIR, R4_REP_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _cm_dict(y: np.ndarray, pred: np.ndarray) -> Dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _track_res(stage: str) -> Dict[str, Any]:
    g = check_resource_guardrails(stage)
    rss = psutil.Process().memory_info().rss / (1024 ** 3)
    return {"stage": stage, "free_disk_gib": round(float(g["free_disk_gib"]), 3), "python_rss_gib": round(float(rss), 3)}


def _tune_elastic_stack_nested(
    outer_fold: int,
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    Z_va: np.ndarray,
    *,
    n_trials: int = 20,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Optuna search over C + l1_ratio + penalty for ElasticNet LogisticRegression strictly on inner 3-fold CV."""
    pos_g = len(set(g_tr[y_tr == 1]))
    neg_g = len(set(g_tr[y_tr == 0]))
    k = max(2, min(3, pos_g, neg_g))
    sgkf = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(Z_tr, y_tr, groups=g_tr))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed + 100 * outer_fold + 7))

    def _obj(trial: optuna.Trial) -> float:
        c_val = trial.suggest_float("C", 1e-3, 10.0, log=True)
        l1_r = trial.suggest_float("l1_ratio", 0.0, 1.0)
        in_p = np.zeros(len(y_tr), dtype=np.float64)
        for mitr, miva in sgkf:
            clf = LogisticRegression(C=c_val, l1_ratio=l1_r, penalty="elasticnet", solver="saga", tol=1e-3, max_iter=1000, random_state=seed)
            clf.fit(Z_tr[mitr], y_tr[mitr])
            in_p[miva] = clf.predict_proba(Z_tr[miva])[:, 1]
        return float(average_precision_score(y_tr, in_p)) - 0.15 * float(brier_score_loss(y_tr, in_p))

    study.optimize(_obj, n_trials=n_trials, show_progress_bar=False)
    bp = dict(study.best_trial.params)
    in_best = np.zeros(len(y_tr), dtype=np.float64)
    for mitr, miva in sgkf:
        clf = LogisticRegression(C=float(bp["C"]), l1_ratio=float(bp["l1_ratio"]), penalty="elasticnet", solver="saga", tol=1e-3, max_iter=1000, random_state=seed)
        clf.fit(Z_tr[mitr], y_tr[mitr])
        in_best[miva] = clf.predict_proba(Z_tr[miva])[:, 1]

    final_clf = LogisticRegression(C=float(bp["C"]), l1_ratio=float(bp["l1_ratio"]), penalty="elasticnet", solver="saga", tol=1e-3, max_iter=1000, random_state=seed)
    final_clf.fit(Z_tr, y_tr)
    va_p = final_clf.predict_proba(Z_va)[:, 1].astype(np.float64)
    return {
        "va_pred": va_p,
        "in_oof": in_best,
        "model": final_clf,
        "best_params": {"C": round(float(bp["C"]), 6), "l1_ratio": round(float(bp["l1_ratio"]), 4)},
        "coefs": [round(float(x), 5) for x in final_clf.coef_[0]],
        "intercept": round(float(final_clf.intercept_[0]), 5),
    }


def _fit_logreg_cv_stack(
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    Z_va: np.ndarray,
    *,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    pos_g = len(set(g_tr[y_tr == 1]))
    neg_g = len(set(g_tr[y_tr == 0]))
    k = max(2, min(3, pos_g, neg_g))
    sgkf = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(Z_tr, y_tr, groups=g_tr))
    meta = LogisticRegressionCV(Cs=10, cv=sgkf, max_iter=500, random_state=seed).fit(Z_tr, y_tr)
    va_p = meta.predict_proba(Z_va)[:, 1].astype(np.float64)
    in_oof = np.zeros(len(y_tr), dtype=np.float64)
    for mitr, miva in sgkf:
        sub = LogisticRegression(C=float(meta.C_[0]), max_iter=500).fit(Z_tr[mitr], y_tr[mitr])
        in_oof[miva] = sub.predict_proba(Z_tr[miva])[:, 1]
    return {
        "va_pred": va_p,
        "in_oof": in_oof,
        "model": meta,
        "chosen_C": float(meta.C_[0]),
        "intercept": round(float(meta.intercept_[0]), 5),
        "coefs": [round(float(c), 5) for c in meta.coef_[0]],
    }


def run_r4_optuna_study(
    *,
    resume: bool = True,
    smoke: bool = False,
    n_boot: int = 1000,
    n_jobs: int = 8,
    use_gpu: bool = True,
) -> Dict[str, Any]:
    ensure_r4_dirs()
    prot = verify_protected_artifacts()
    assert prot["all_matched"], f"Protected artifact verification failed: {prot}"
    t_all = time.perf_counter()

    if smoke:
        smoke_dir = R4_OUT_DIR / "smoke"
        smoke_dir.mkdir(parents=True, exist_ok=True)
        # Load tiny Protocol B slice for fast end-to-end isolation + Optuna smoke check
        cut_df = pd.read_parquet(PB_CUTOFF_PATH)
        elig = cut_df[cut_df["pb_eligible"]][["account_id", "customer_id", "fold_id", "is_mule"]].copy()
        pos_df = elig[elig["is_mule"] == 1].head(100)
        neg_df = elig[elig["is_mule"] == 0].head(350)
        elig = pd.concat([pos_df, neg_df], axis=0).sort_values("account_id").reset_index(drop=True)
        trial_cfg = {"lgb": 4, "cl": 3, "xgb": 4, "cb": 4, "et": 3, "elastic": 5, "simplex": 12, "max_est": 80, "inner_splits": 2}
        folds_to_run = [1, 2]
        out_dir = smoke_dir
        ckpt_dir = smoke_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        use_r3_mlp = False
    else:
        cut_df = pd.read_parquet(PB_CUTOFF_PATH)
        elig = cut_df[cut_df["pb_eligible"]][["account_id", "customer_id", "fold_id", "is_mule"]].sort_values("account_id").reset_index(drop=True)
        trial_cfg = {"lgb": 10, "cl": 8, "xgb": 12, "cb": 10, "et": 5, "elastic": 20, "simplex": 80, "max_est": 360, "inner_splits": 3}
        folds_to_run = sorted(elig["fold_id"].unique().tolist())
        out_dir = R4_OUT_DIR
        ckpt_dir = R4_CKPT_DIR
        use_r3_mlp = True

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
    aid_set = set(base["account_id"].tolist())
    del mat_df, accts_meta, accts_add
    gc.collect()

    con = duckdb.connect()
    edges_df = con.execute(
        f"SELECT account_id, counterparty_id, gross_amount::DOUBLE AS vol FROM read_parquet('{PB_EDGES_PATH.as_posix()}')"
    ).df()
    con.close()
    edges_df = edges_df[edges_df["account_id"].isin(aid_set)].copy()
    gc.collect()

    # Verify R3 untuned Protocol B baseline & OOF dataframe if full run
    r3_oof = pd.read_parquet(R3_OUT_DIR / "pb_outer_oof_predictions.parquet").sort_values("account_id").reset_index(drop=True)
    if not smoke:
        assert np.array_equal(r3_oof["account_id"].to_numpy(), base["account_id"].to_numpy()), "R3 OOF account alignment mismatch!"

    y = base["is_mule"].to_numpy(dtype=np.int32)
    fold_arr = base["fold_id"].to_numpy(dtype=np.int32)
    groups = base["customer_id"].astype(str).to_numpy()
    all_static_cols = [c for c in base.columns if c.startswith(("ma_", "mb_", "mc_", "md_", "me_", "mf_", "mg_", "mh_", "mi_", "mj_", "mk_", "ml_", "mm_", "mp_"))]
    cols_e0 = select_e0_pb_baseline_cols(all_static_cols)
    cols_e4a = list(all_static_cols)
    num_cols_for_n = [c for c in all_static_cols if pd.api.types.is_numeric_dtype(base[c])]
    for c in num_cols_for_n:
        base[c] = base[c].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    gc.collect()

    oof_preds: Dict[str, np.ndarray] = {k: np.zeros(len(y), dtype=np.float64) for k in R4_MODEL_KEYS}
    tr_inner_oofs: Dict[str, Dict[int, np.ndarray]] = {k: {} for k in R4_MODEL_KEYS}
    timings: Dict[str, float] = {k: 0.0 for k in R4_MODEL_KEYS}
    fold_manifests: List[Dict[str, Any]] = []
    fold_res_logs: List[Dict[str, Any]] = []
    saved_bundle: Dict[str, Any] = {"fold_kept_cols": {}, "fold_models": {}, "fold_best_params": {}}

    for fold in folds_to_run:
        ckpt_npz = ckpt_dir / f"fold_{fold}.npz"
        ckpt_meta = ckpt_dir / f"fold_{fold}_meta.json"
        va_m = fold_arr == fold
        tr_m = ~va_m if smoke else (fold_arr != fold)
        y_tr, g_tr = y[tr_m], groups[tr_m]

        if resume and ckpt_npz.exists() and ckpt_meta.exists():
            npz = np.load(ckpt_npz)
            meta_j = json.loads(ckpt_meta.read_text(encoding="utf-8"))
            for k in R4_MODEL_KEYS:
                oof_preds[k][va_m] = npz[f"va__{k}"]
                tr_inner_oofs[k][fold] = npz[f"in__{k}"].copy()
                timings[k] += float(meta_j["timings"].get(k, 0.0))
            fold_manifests.append(meta_j["fold_manifest"])
            fold_res_logs.append(meta_j["resource_telemetry"])
            npz.close()
            continue

        t_fold = time.perf_counter()
        f_timings: Dict[str, float] = {k: 0.0 for k in R4_MODEL_KEYS}

        # 1. Precompute Outer `tr_m -> va_m` Module N/O & Strict Pruning (strictly on tr_m)
        no_tr, no_va, no_prov = build_fold_no_split(base, num_cols_for_n, edges_df, tr_m, va_m, y_tr, g_tr, seed=RANDOM_SEED)
        no_tr_idx = no_tr.set_index("account_id").loc[base.loc[tr_m, "account_id"]]
        no_va_idx = no_va.set_index("account_id").loc[base.loc[va_m, "account_id"]]
        tr_full_df = pd.concat([base.loc[tr_m, cols_e4a].reset_index(drop=True), no_tr_idx.reset_index(drop=True)], axis=1)
        va_full_df = pd.concat([base.loc[va_m, cols_e4a].reset_index(drop=True), no_va_idx.reset_index(drop=True)], axis=1)
        cols_e4b = cols_e4a + no_prov["n_cols"] + no_prov["o_cols"]
        pr_out = fold_strict_prune(tr_full_df, cols_e4b, protected_cols=cols_e0, corr_threshold=0.992, seed=RANDOM_SEED)
        kept_out = pr_out["kept_cols"]
        X_tr_out = tr_full_df[kept_out].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        X_va_out = va_full_df[kept_out].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        saved_bundle["fold_kept_cols"][int(fold)] = kept_out
        del no_tr, no_va, no_tr_idx, no_va_idx, tr_full_df, va_full_df
        gc.collect()

        # 2. Precompute Inner `(itr_s -> iva_s)` Module N/O & Strict Pruning ONCE per inner fold!
        tr_base_sub = base.loc[tr_m].reset_index(drop=True)
        inner_splits = _safe_inner_group_splits(y_tr, g_tr, desired_splits=trial_cfg["inner_splits"], seed=RANDOM_SEED)
        inner_slices: List[InnerFoldSlice] = []
        for s_idx, (itr, iva) in enumerate(inner_splits):
            assert len(set(g_tr[itr]) & set(g_tr[iva])) == 0
            itr_mask = np.zeros(len(y_tr), dtype=bool)
            iva_mask = np.zeros(len(y_tr), dtype=bool)
            itr_mask[itr] = True
            iva_mask[iva] = True
            yi_tr, gi_tr = y_tr[itr], g_tr[itr]
            ino_tr, ino_va, _ = build_fold_no_split(tr_base_sub, num_cols_for_n, edges_df, itr_mask, iva_mask, yi_tr, gi_tr, seed=RANDOM_SEED)
            itr_aids = tr_base_sub.loc[itr_mask, "account_id"]
            iva_aids = tr_base_sub.loc[iva_mask, "account_id"]
            df_itr = pd.concat([tr_base_sub.loc[itr_mask, cols_e4a].reset_index(drop=True), ino_tr.set_index("account_id").loc[itr_aids].reset_index(drop=True)], axis=1)
            df_iva = pd.concat([tr_base_sub.loc[iva_mask, cols_e4a].reset_index(drop=True), ino_va.set_index("account_id").loc[iva_aids].reset_index(drop=True)], axis=1)
            in_pr = fold_strict_prune(df_itr, cols_e4b, protected_cols=cols_e0, corr_threshold=0.992, seed=RANDOM_SEED)
            in_kept = in_pr["kept_cols"]
            Xi_tr = df_itr[in_kept].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            Xi_va = df_iva[in_kept].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            inner_slices.append(
                InnerFoldSlice(
                    split_idx=s_idx,
                    itr=itr,
                    iva=iva,
                    X_itr=Xi_tr,
                    y_itr=yi_tr,
                    g_itr=gi_tr,
                    X_iva=Xi_va,
                    y_iva=y_tr[iva],
                )
            )
            del ino_tr, ino_va, df_itr, df_iva
        del tr_base_sub
        gc.collect()
        print(f"[R4 Fold {fold}] inner slices precomputed ({len(inner_slices)} splits, kept={len(kept_out)})", flush=True)

        # 3. Strictly Nested Per-Fold Optuna Studies
        t0 = time.perf_counter()
        res_lgb = tune_lgbm_nested(fold, inner_slices, X_tr_out, y_tr, g_tr, X_va_out, n_trials=trial_cfg["lgb"], max_estimators=trial_cfg["max_est"], n_jobs=n_jobs, seed=RANDOM_SEED)
        f_timings["E5a_r4_opt_lgb"] = time.perf_counter() - t0
        print(f"[R4 Fold {fold}] LGBM done ({f_timings['E5a_r4_opt_lgb']:.1f}s inner_ap={res_lgb['best_inner_ap']})", flush=True)

        t0 = time.perf_counter()
        res_cl = tune_cleanlab_lgbm_nested(fold, inner_slices, res_lgb["in_oof"], X_tr_out, y_tr, g_tr, X_va_out, n_trials=trial_cfg["cl"], max_estimators=trial_cfg["max_est"], n_jobs=n_jobs, seed=RANDOM_SEED)
        f_timings["E5d_r4_opt_cleanlab_lgb"] = time.perf_counter() - t0
        print(f"[R4 Fold {fold}] Cleanlab-LGBM done ({f_timings['E5d_r4_opt_cleanlab_lgb']:.1f}s inner_ap={res_cl['best_inner_ap']})", flush=True)

        t0 = time.perf_counter()
        res_xgb = tune_xgb_nested(fold, inner_slices, X_tr_out, y_tr, g_tr, X_va_out, n_trials=trial_cfg["xgb"], max_estimators=min(450, trial_cfg["max_est"]), use_gpu=use_gpu, n_jobs=n_jobs, seed=RANDOM_SEED)
        f_timings["E6_r4_opt_xgb"] = time.perf_counter() - t0
        print(f"[R4 Fold {fold}] XGBoost done ({f_timings['E6_r4_opt_xgb']:.1f}s inner_ap={res_xgb['best_inner_ap']})", flush=True)

        t0 = time.perf_counter()
        res_cb = tune_catboost_nested(fold, inner_slices, X_tr_out, y_tr, g_tr, X_va_out, n_trials=trial_cfg["cb"], max_iterations=trial_cfg["max_est"], use_gpu=use_gpu, n_jobs=n_jobs, seed=RANDOM_SEED)
        f_timings["E7_r4_opt_cb"] = time.perf_counter() - t0
        print(f"[R4 Fold {fold}] CatBoost done ({f_timings['E7_r4_opt_cb']:.1f}s inner_ap={res_cb['best_inner_ap']})", flush=True)

        t0 = time.perf_counter()
        res_et = tune_et_nested(fold, inner_slices, X_tr_out, y_tr, X_va_out, n_trials=trial_cfg["et"], n_jobs=n_jobs, seed=RANDOM_SEED)
        f_timings["E8_r4_opt_et"] = time.perf_counter() - t0
        print(f"[R4 Fold {fold}] ExtraTrees done ({f_timings['E8_r4_opt_et']:.1f}s inner_ap={res_et['best_inner_ap']})", flush=True)

        # Free inner feature arrays right before stacking/calibration
        del inner_slices, X_tr_out, X_va_out
        gc.collect()

        # 4. E9a Anchor (verified exact R3 CUDA ResMLP from checkpoint in full run)
        if use_r3_mlp:
            r3_ckpt = np.load(R3_OUT_DIR / "checkpoints" / f"fold_{fold}.npz")
            va_mlp = r3_ckpt["va__E9a_pb_pruned_mlp"].astype(np.float64)
            in_mlp = r3_ckpt["in__E9a_pb_pruned_mlp"].astype(np.float64)
            r3_ckpt.close()
            assert np.allclose(va_mlp, r3_oof.loc[va_m, "E9a_pb_pruned_mlp"].to_numpy(dtype=np.float64), atol=1e-7)
        else:
            # Tiny smoke fallback
            va_mlp, _, _ = fit_predict_mlp_nested(res_lgb["in_oof"].reshape(-1, 1), y_tr, res_lgb["va_pred"].reshape(-1, 1), seed=RANDOM_SEED)
            in_mlp = np.full(len(y_tr), float(y_tr.mean()), dtype=np.float64)

        # 5. Stacking Variants (5-family, 6-family w/ Cleanlab, ElasticNet Optuna, Simplex Optuna Blend)
        t0 = time.perf_counter()
        Z5_tr = np.column_stack([to_logit(res_lgb["in_oof"]), to_logit(res_xgb["in_oof"]), to_logit(res_cb["in_oof"]), to_logit(res_et["in_oof"]), to_logit(in_mlp)])
        Z5_va = np.column_stack([to_logit(res_lgb["va_pred"]), to_logit(res_xgb["va_pred"]), to_logit(res_cb["va_pred"]), to_logit(res_et["va_pred"]), to_logit(va_mlp)])
        s5 = _fit_logreg_cv_stack(Z5_tr, y_tr, g_tr, Z5_va, seed=RANDOM_SEED)
        f_timings["E10_r4_opt_5fam_stack"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        Z6_tr = np.column_stack([Z5_tr, to_logit(res_cl["in_oof"])])
        Z6_va = np.column_stack([Z5_va, to_logit(res_cl["va_pred"])])
        s6 = _fit_logreg_cv_stack(Z6_tr, y_tr, g_tr, Z6_va, seed=RANDOM_SEED)
        f_timings["E10_r4_opt_6fam_stack"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        s_el = _tune_elastic_stack_nested(fold, Z6_tr, y_tr, g_tr, Z6_va, n_trials=trial_cfg["elastic"], seed=RANDOM_SEED)
        f_timings["E10_r4_opt_elastic_stack"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        P6_tr = np.column_stack([res_lgb["in_oof"], res_xgb["in_oof"], res_cb["in_oof"], res_et["in_oof"], in_mlp, res_cl["in_oof"]])
        P6_va = np.column_stack([res_lgb["va_pred"], res_xgb["va_pred"], res_cb["va_pred"], res_et["va_pred"], va_mlp, res_cl["va_pred"]])
        s_bl = tune_simplex_meta_blend(fold, P6_tr, y_tr, g_tr, P6_va, ["lgb", "xgb", "cb", "et", "mlp", "cl_lgb"], n_trials=trial_cfg["simplex"], seed=RANDOM_SEED)
        f_timings["E10_r4_opt_simplex_blend"] = time.perf_counter() - t0

        # 6. Systematic Strictly Out-of-Sample Calibration Suite (Isotonic, Platt, Temperature+Shift, Beta)
        cal_specs = [
            ("E12a_r4_iso_opt_lgb", "isotonic", res_lgb["in_oof"], res_lgb["va_pred"]),
            ("E12b_r4_platt_5fam_stack", "platt", s5["in_oof"], s5["va_pred"]),
            ("E12c_r4_temp_5fam_stack", "temperature_shift", s5["in_oof"], s5["va_pred"]),
            ("E12d_r4_beta_5fam_stack", "beta", s5["in_oof"], s5["va_pred"]),
            ("E12e_r4_iso_5fam_stack", "isotonic", s5["in_oof"], s5["va_pred"]),
            ("E12f_r4_beta_6fam_stack", "beta", s6["in_oof"], s6["va_pred"]),
            ("E12g_r4_platt_6fam_stack", "platt", s6["in_oof"], s6["va_pred"]),
        ]
        cal_res: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        cal_diag: Dict[str, Any] = {}
        for cid, method, src_in, src_va in cal_specs:
            tc = time.perf_counter()
            va_cal, cal_obj = fit_apply_calibrator(method, src_in, y_tr, src_va)
            in_cal = compute_inner_oof_calibrated(method, src_in, y_tr, g_tr, n_splits=min(3, trial_cfg["inner_splits"]), seed=RANDOM_SEED)
            cal_res[cid] = (va_cal, in_cal)
            f_timings[cid] = time.perf_counter() - tc
            if method == "beta":
                cal_diag[cid] = {"a": round(cal_obj.a, 4), "b": round(cal_obj.b, 4), "c": round(cal_obj.c, 4)}
            elif method == "temperature_shift":
                cal_diag[cid] = {"T": round(cal_obj.temperature, 4), "bias": round(cal_obj.bias, 4)}

        va_map = {
            "E5a_r4_opt_lgb": res_lgb["va_pred"],
            "E5d_r4_opt_cleanlab_lgb": res_cl["va_pred"],
            "E6_r4_opt_xgb": res_xgb["va_pred"],
            "E7_r4_opt_cb": res_cb["va_pred"],
            "E8_r4_opt_et": res_et["va_pred"],
            "E9a_r3_anchor_mlp": va_mlp,
            "E10_r4_opt_5fam_stack": s5["va_pred"],
            "E10_r4_opt_6fam_stack": s6["va_pred"],
            "E10_r4_opt_elastic_stack": s_el["va_pred"],
            "E10_r4_opt_simplex_blend": s_bl["va_pred"],
            **{cid: cal_res[cid][0] for cid in cal_res},
        }
        in_map = {
            "E5a_r4_opt_lgb": res_lgb["in_oof"],
            "E5d_r4_opt_cleanlab_lgb": res_cl["in_oof"],
            "E6_r4_opt_xgb": res_xgb["in_oof"],
            "E7_r4_opt_cb": res_cb["in_oof"],
            "E8_r4_opt_et": res_et["in_oof"],
            "E9a_r3_anchor_mlp": in_mlp,
            "E10_r4_opt_5fam_stack": s5["in_oof"],
            "E10_r4_opt_6fam_stack": s6["in_oof"],
            "E10_r4_opt_elastic_stack": s_el["in_oof"],
            "E10_r4_opt_simplex_blend": s_bl["in_oof"],
            **{cid: cal_res[cid][1] for cid in cal_res},
        }

        for k in R4_MODEL_KEYS:
            oof_preds[k][va_m] = va_map[k]
            tr_inner_oofs[k][fold] = in_map[k]
            timings[k] += float(f_timings[k])

        f_manifest = {
            "outer_fold": int(fold),
            "tr_rows": int(len(y_tr)),
            "va_rows": int(va_m.sum()),
            "kept_features": len(kept_out),
            "customer_overlap": 0,
            "optuna_studies": {
                "lgb": {k: res_lgb[k] for k in ("best_params", "best_inner_ap", "best_iter", "n_trials_total", "n_trials_pruned")},
                "cleanlab_lgb": {k: res_cl[k] for k in ("best_params", "best_inner_ap", "best_iter", "cleanlab_tr_flagged", "cleanlab_tr_pos_flagged", "cleanlab_tr_neg_flagged", "n_trials_total", "n_trials_pruned")},
                "xgb": {k: res_xgb[k] for k in ("best_params", "best_inner_ap", "best_iter", "n_trials_total", "n_trials_pruned")},
                "cb": {k: res_cb[k] for k in ("best_params", "best_inner_ap", "best_iter", "n_trials_total", "n_trials_pruned")},
                "et": {k: res_et[k] for k in ("best_params", "best_inner_ap", "best_iter", "n_trials_total", "n_trials_pruned")},
            },
            "meta_learners": {
                "stack_5fam": {"chosen_C": s5["chosen_C"], "intercept": s5["intercept"], "coefs_lgb_xgb_cb_et_mlp": s5["coefs"]},
                "stack_6fam": {"chosen_C": s6["chosen_C"], "intercept": s6["intercept"], "coefs_lgb_xgb_cb_et_mlp_cl": s6["coefs"]},
                "stack_elastic": {"best_params": s_el["best_params"], "intercept": s_el["intercept"], "coefs": s_el["coefs"]},
                "simplex_blend": s_bl["weights"],
            },
            "calibration_params": cal_diag,
        }
        r_fold = _track_res(f"r4_outer_fold_{fold}_done")
        r_fold["fold_duration_s"] = round(time.perf_counter() - t_fold, 2)
        f_res_rec = {"outer_fold": int(fold), **r_fold}
        fold_manifests.append(f_manifest)
        fold_res_logs.append(f_res_rec)

        if not smoke:
            saved_bundle["fold_best_params"][int(fold)] = f_manifest
            saved_bundle["fold_models"][int(fold)] = {
                "lgb": res_lgb["model"],
                "cl_lgb": res_cl["model"],
                "xgb": res_xgb["model"],
                "cb": res_cb["model"],
                "stack_5fam": s5["model"],
                "stack_6fam": s6["model"],
            }

        # Atomic checkpoint save
        arrs = {f"va__{k}": va_map[k] for k in R4_MODEL_KEYS} | {f"in__{k}": in_map[k] for k in R4_MODEL_KEYS}
        tmp_npz = ckpt_npz.with_suffix(".tmp.npz")
        np.savez(tmp_npz, **arrs)
        tmp_npz.replace(ckpt_npz)

        tmp_js = ckpt_meta.with_suffix(".tmp.json")
        tmp_js.write_text(
            json.dumps({"outer_fold": int(fold), "timings": f_timings, "fold_manifest": f_manifest, "resource_telemetry": f_res_rec}, indent=2),
            encoding="utf-8",
        )
        tmp_js.replace(ckpt_meta)
        print(f"[R4 Fold {fold}] checkpointed cleanly ({f_res_rec['fold_duration_s']}s, rss={f_res_rec['python_rss_gib']}GiB, free={f_res_rec['free_disk_gib']}GiB)", flush=True)
        gc.collect()

    if smoke:
        # Evaluate only on rows whose fold was in folds_to_run
        eval_m = np.isin(fold_arr, folds_to_run)
        smoke_metrics = {}
        for k in ("E5a_r4_opt_lgb", "E5d_r4_opt_cleanlab_lgb", "E6_r4_opt_xgb", "E7_r4_opt_cb", "E10_r4_opt_6fam_stack", "E12d_r4_beta_5fam_stack"):
            smoke_metrics[k] = {
                "roc_auc": round(float(roc_auc_score(y[eval_m], oof_preds[k][eval_m])), 6),
                "pr_auc": round(float(average_precision_score(y[eval_m], oof_preds[k][eval_m])), 6),
            }
        smoke_out = {"status": "PASS", "smoke_rows": int(eval_m.sum()), "metrics": smoke_metrics, "fold_manifests": fold_manifests}
        (out_dir / "r4_smoke_test.json").write_text(json.dumps(smoke_out, indent=2), encoding="utf-8")
        return smoke_out

    # Aggregate OOF & Fold Metrics across ALL 95,876 eligible accounts + R2 Inner-OOF Thresholding
    fold_rows: List[Dict[str, Any]] = []
    agg_rows: List[Dict[str, Any]] = []
    cal_summary: Dict[str, Any] = {}
    r4_fh_bin: Dict[str, np.ndarray] = {}

    for k in R4_MODEL_KEYS:
        p = oof_preds[k]
        p50 = (p >= 0.50).astype(np.int32)
        pred_fh = np.zeros(len(y), dtype=np.int32)
        fh_ths: List[float] = []
        aucs_f, aps_f = [], []
        for f_id in folds_to_run:
            tr_m = fold_arr != f_id
            va_m = fold_arr == f_id
            th_tr = float(best_f1_over_grid(y[tr_m], tr_inner_oofs[k][f_id])["best_threshold"])
            fh_ths.append(round(th_tr, 2))
            vp_fh = (p[va_m] >= th_tr).astype(np.int32)
            vp_50 = (p[va_m] >= 0.50).astype(np.int32)
            pred_fh[va_m] = vp_fh
            av = round(float(roc_auc_score(y[va_m], p[va_m])), 6)
            apv = round(float(average_precision_score(y[va_m], p[va_m])), 6)
            aucs_f.append(av)
            aps_f.append(apv)
            cmfh = _cm_dict(y[va_m], vp_fh)
            cm50 = _cm_dict(y[va_m], vp_50)
            fold_rows.append({
                "experiment_id": k, "fold_id": int(f_id), "va_n": int(va_m.sum()), "va_pos": int(y[va_m].sum()),
                "roc_auc": av, "pr_auc": apv,
                "brier": round(float(brier_score_loss(y[va_m], p[va_m])), 6),
                "ece_10bin": round(compute_ece(y[va_m], p[va_m]), 6),
                "inner_oof_threshold": round(th_tr, 2),
                "f1_fold_honest": round(float(f1_score(y[va_m], vp_fh, zero_division=0)), 6),
                "prec_fh": round(float(precision_score(y[va_m], vp_fh, zero_division=0)), 6),
                "rec_fh": round(float(recall_score(y[va_m], vp_fh, zero_division=0)), 6),
                "f1_fixed_050": round(float(f1_score(y[va_m], vp_50, zero_division=0)), 6),
                "tp_fh": cmfh["tp"], "fp_fh": cmfh["fp"], "fn_fh": cmfh["fn"], "tn_fh": cmfh["tn"],
                "tp_050": cm50["tp"], "fp_050": cm50["fp"], "fn_050": cm50["fn"], "tn_050": cm50["tn"],
            })

        r4_fh_bin[k] = pred_fh
        rec = {
            "experiment_id": k,
            "r3_baseline_pair": R4_TO_R3_PAIR[k],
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
            "confusion_matrix_fixed_050": _cm_dict(y, p50),
            "fold_roc_auc_mean": round(float(np.mean(aucs_f)), 6),
            "fold_roc_auc_std": round(float(np.std(aucs_f, ddof=1)), 6),
            "fold_pr_auc_mean": round(float(np.mean(aps_f)), 6),
            "fold_pr_auc_std": round(float(np.std(aps_f, ddof=1)), 6),
            "runtime_s": round(timings[k], 2),
        }
        agg_rows.append(rec)
        cal_summary[k] = {
            "mean_pred_prob": round(float(p.mean()), 6),
            "true_prevalence": round(float(y.mean()), 6),
            "brier": rec["brier"],
            "ece_10bin": rec["ece_10bin"],
            "deciles": _decile_calibration(y, p, 10),
        }

    # Bootstraps (B=1000 customer clusters):
    # 1) All R4 models vs R3 E0_pb_baseline
    r3_e0_p = r3_oof["E0_pb_baseline"].to_numpy(dtype=np.float64)
    r3_agg = json.loads((R3_OUT_DIR / "pb_aggregate_metrics.json").read_text(encoding="utf-8"))
    r3_map = {e["experiment_id"]: e for e in r3_agg["experiments"]}
    e0_ths = r3_map["E0_pb_baseline"]["fold_honest_thresholds"]
    e0_bin = np.zeros(len(y), dtype=np.int32)
    for f_id in folds_to_run:
        m_f = fold_arr == f_id
        e0_bin[m_f] = (r3_e0_p[m_f] >= float(e0_ths[int(f_id) - 1])).astype(np.int32)

    boot_vs_e0_auc_ap = _cluster_bootstrap_auc_ap(y, groups, r3_e0_p, oof_preds, n_boot=n_boot, seed=RANDOM_SEED)
    boot_vs_e0_f1 = cluster_bootstrap_binary_f1(y, groups, e0_bin, r4_fh_bin, n_boot=n_boot, seed=RANDOM_SEED)

    # 2) Paired R4 Optuna vs Exact R3 Untuned Counterpart (ΔAUC, ΔAP, ΔF1_FH)
    paired_vs_r3: Dict[str, Any] = {}
    r3_fh_cache: Dict[str, np.ndarray] = {}
    for r3_k in set(R4_TO_R3_PAIR.values()):
        ths_r3 = r3_map[r3_k]["fold_honest_thresholds"]
        rp = r3_oof[r3_k].to_numpy(dtype=np.float64)
        rb = np.zeros(len(y), dtype=np.int32)
        for f_id in folds_to_run:
            m_f = fold_arr == f_id
            rb[m_f] = (rp[m_f] >= float(ths_r3[int(f_id) - 1])).astype(np.int32)
        r3_fh_cache[r3_k] = rb

    for r4_k, r3_k in R4_TO_R3_PAIR.items():
        if r4_k == "E9a_r3_anchor_mlp":
            continue
        r3_p = r3_oof[r3_k].to_numpy(dtype=np.float64)
        b_aa = _cluster_bootstrap_auc_ap(y, groups, r3_p, {r4_k: oof_preds[r4_k]}, n_boot=n_boot, seed=RANDOM_SEED)[r4_k]
        b_f1 = cluster_bootstrap_binary_f1(y, groups, r3_fh_cache[r3_k], {r4_k: r4_fh_bin[r4_k]}, n_boot=n_boot, seed=RANDOM_SEED)[r4_k]
        r3_rec = r3_map[r3_k]
        r4_rec = next(x for x in agg_rows if x["experiment_id"] == r4_k)
        paired_vs_r3[r4_k] = {
            "r3_counterpart": r3_k,
            "r3_point": {"roc_auc": r3_rec["roc_auc"], "pr_auc": r3_rec["pr_auc"], "f1_fh": r3_rec["f1_fold_honest"], "brier": r3_rec["brier"], "ece": r3_rec["ece_10bin"]},
            "r4_point": {"roc_auc": r4_rec["roc_auc"], "pr_auc": r4_rec["pr_auc"], "f1_fh": r4_rec["f1_fold_honest"], "brier": r4_rec["brier"], "ece": r4_rec["ece_10bin"]},
            "point_delta_r4_minus_r3": {
                "roc_auc": round(r4_rec["roc_auc"] - r3_rec["roc_auc"], 6),
                "pr_auc": round(r4_rec["pr_auc"] - r3_rec["pr_auc"], 6),
                "f1_fh": round(r4_rec["f1_fold_honest"] - r3_rec["f1_fold_honest"], 6),
                "brier": round(r4_rec["brier"] - r3_rec["brier"], 6),
                "ece": round(r4_rec["ece_10bin"] - r3_rec["ece_10bin"], 6),
            },
            "bootstrap_95ci": {
                "delta_auc_mean": b_aa["delta_auc_mean"], "delta_auc_ci95": b_aa["delta_auc_ci95"], "p_auc_gt_0": b_aa["pct_auc_positive"],
                "delta_ap_mean": b_aa["delta_ap_mean"], "delta_ap_ci95": b_aa["delta_ap_ci95"], "p_ap_gt_0": b_aa["pct_ap_positive"],
                "delta_f1_mean": b_f1["delta_f1_mean"], "delta_f1_ci95": b_f1["delta_f1_ci95"], "p_f1_gt_0": b_f1["pct_f1_positive"],
            },
        }

    # Save all R4 outputs
    oof_out = base[["account_id", "customer_id", "fold_id", "is_mule"]].copy()
    for k in R4_MODEL_KEYS:
        oof_out[k] = oof_preds[k]
    oof_out.to_parquet(out_dir / "r4_outer_oof_predictions.parquet", index=False)
    pd.DataFrame(fold_rows).to_csv(out_dir / "r4_fold_metrics.csv", index=False)

    agg_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "R4_OPTUNA_STRICTLY_NESTED_PROTOCOL_B",
        "eligible_accounts": int(len(base)),
        "positives": int(y.sum()),
        "negatives": int((y == 0).sum()),
        "prevalence": round(float(y.mean()), 6),
        "customer_clusters": int(base["customer_id"].nunique()),
        "optuna_enabled": True,
        "test_predictions_generated": False,
        "frozen_transformer_retrained": False,
        "experiments": agg_rows,
    }
    (out_dir / "r4_aggregate_metrics.json").write_text(json.dumps(agg_payload, indent=2), encoding="utf-8")
    (out_dir / "r4_calibration_metrics.json").write_text(json.dumps(cal_summary, indent=2), encoding="utf-8")
    (out_dir / "r4_bootstrap_results.json").write_text(
        json.dumps({"vs_r3_e0_baseline": {"auc_ap": boot_vs_e0_auc_ap, "f1_fh": boot_vs_e0_f1}, "paired_vs_r3_untuned": paired_vs_r3}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "r4_experiment_manifest.json").write_text(
        json.dumps({"timestamp_utc": datetime.now(timezone.utc).isoformat(), "trial_cfg": trial_cfg, "fold_manifests": fold_manifests}, indent=2),
        encoding="utf-8",
    )

    total_s = round(time.perf_counter() - t_all, 2)
    end_res = _track_res("r4_complete")
    ckpt_bytes = sum(f.stat().st_size for f in ckpt_dir.glob("*") if f.is_file())
    telem = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_s": total_s,
        "peak_python_rss_gib": round(max([r["python_rss_gib"] for r in fold_res_logs] + [end_res["python_rss_gib"]]), 3),
        "min_free_disk_gib": round(min([r["free_disk_gib"] for r in fold_res_logs] + [end_res["free_disk_gib"]]), 3),
        "checkpoint_dir_mb": round(ckpt_bytes / (1024 ** 2), 2),
        "per_experiment_runtime_s": {k: round(timings[k], 2) for k in R4_MODEL_KEYS},
        "per_outer_fold_telemetry": fold_res_logs,
    }
    (out_dir / "r4_resource_telemetry.json").write_text(json.dumps(telem, indent=2), encoding="utf-8")
    joblib.dump(saved_bundle, R4_MOD_DIR / "r4_nested_bundle.joblib", compress=3)
    prot_end = verify_protected_artifacts()
    assert prot_end["all_matched"]
    print(f"R4_OPTUNA_COMPLETE_OK | runtime_s: {total_s} | peak_rss_gib: {telem['peak_python_rss_gib']}")
    return agg_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="MULE-X R4 Strictly Nested Optuna Protocol B Runner")
    parser.add_argument("--smoke", action="store_true", help="Run fast 2-fold smoke check on 450 Protocol B accounts")
    parser.add_argument("--full", action="store_true", help="Run full 95,876-account 5-fold strictly nested R4 Optuna study")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing R4 fold checkpoints")
    parser.add_argument("--no-gpu", action="store_true", help="Force CPU hist/CPU CatBoost instead of GPU")
    args = parser.parse_args()

    if args.smoke:
        run_r4_optuna_study(resume=False, smoke=True, use_gpu=not args.no_gpu)
    elif args.full:
        run_r4_optuna_study(resume=not args.no_resume, smoke=False, use_gpu=not args.no_gpu)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
