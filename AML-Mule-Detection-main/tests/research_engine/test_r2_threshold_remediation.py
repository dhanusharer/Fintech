"""
tests/research_engine/test_r2_threshold_remediation.py
Adversarial leakage & exact equivalence tests for R1 Threshold Leakage Remediation (R2).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from src.research_engine.audit.baseline_and_forensics import best_f1_over_grid
from src.research_engine.config import RANDOM_SEED
from src.research_engine.nested_v3.base_estimators import fit_predict_lgb_nested
from src.research_engine.nested_v3.fold_ops import _safe_inner_group_splits, build_fold_no_split, fold_strict_prune
from src.research_engine.nested_v3.threshold_remediation_r2 import (
    cluster_bootstrap_binary_f1,
    compute_inner_cleanlab_lgb_prediction,
    compute_inner_oof_isotonic,
    compute_inner_oof_platt,
    select_inner_threshold_and_eval_fold,
)


def _synthetic_r2_fixture(n: int = 360, n_feats: int = 20, seed: int = RANDOM_SEED):
    rng = np.random.default_rng(seed)
    cust_ids = np.array([f"CUST_{i // 2:04d}" for i in range(n)])
    acct_ids = np.array([f"ACCT_{i:05d}" for i in range(n)])
    X = rng.normal(0.0, 1.0, size=(n, n_feats)).astype(np.float32)
    z = 1.1 * X[:, 0] - 0.8 * X[:, 1] + 0.6 * X[:, 2] + rng.normal(0.0, 0.4, size=n)
    p = 1.0 / (1.0 + np.exp(-z))
    y = (p > np.quantile(p, 0.72)).astype(np.int32)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_id = np.zeros(n, dtype=np.int32)
    for f, (_, va_idx) in enumerate(sgkf.split(X, y, groups=cust_ids), 1):
        fold_id[va_idx] = f

    cols = [f"f_{j:02d}" for j in range(n_feats)]
    df = pd.DataFrame(X, columns=cols)
    df.insert(0, "account_id", acct_ids)
    df["customer_id"] = cust_ids
    df["fold_id"] = fold_id
    df["is_mule"] = y
    df["branch_code"] = rng.choice(["B1", "B2", "B3"], size=n)
    df["product_code"] = rng.choice(["P1", "P2"], size=n)
    df["scheme_code"] = rng.choice(["S1", "S2"], size=n)
    df["product_family"] = rng.choice(["F1", "F2"], size=n)
    cp_pool = np.array([f"CP_{k:03d}" for k in range(24)])
    edges_df = pd.DataFrame({
        "account_id": rng.choice(acct_ids, size=n * 3),
        "counterparty_id": rng.choice(cp_pool, size=n * 3),
        "vol": rng.uniform(50.0, 10000.0, size=n * 3),
    })
    return df, cols, edges_df


def test_inner_oof_threshold_invariant_to_outer_va_label_injection_and_feature_mutation():
    df_orig, cols, edges_df = _synthetic_r2_fixture()
    va_m = (df_orig["fold_id"] == 1).to_numpy()
    tr_m = ~va_m

    # Adversarially invert ALL outer validation labels AND perturb outer validation features
    df_mut = df_orig.copy()
    df_mut.loc[va_m, "is_mule"] = 1 - df_mut.loc[va_m, "is_mule"]
    df_mut.loc[va_m, cols] = df_mut.loc[va_m, cols] * 250.0 - 75.0

    def _run_inner_pipeline(df_in: pd.DataFrame):
        tr_df = df_in.loc[tr_m].reset_index(drop=True)
        y_tr = tr_df["is_mule"].to_numpy(dtype=np.int32)
        g_tr = tr_df["customer_id"].astype(str).to_numpy()
        splits = _safe_inner_group_splits(y_tr, g_tr, desired_splits=3, seed=RANDOM_SEED)

        in_e0 = np.zeros(len(y_tr), dtype=np.float64)
        in_e4b = np.zeros(len(y_tr), dtype=np.float64)
        in_e5d = np.zeros(len(y_tr), dtype=np.float64)
        for itr, iva in splits:
            assert len(set(g_tr[itr]) & set(g_tr[iva])) == 0
            itr_mask = np.zeros(len(y_tr), dtype=bool); itr_mask[itr] = True
            iva_mask = np.zeros(len(y_tr), dtype=bool); iva_mask[iva] = True
            Xi_tr = tr_df.loc[itr_mask, cols].to_numpy(dtype=np.float32)
            Xi_va = tr_df.loc[iva_mask, cols].to_numpy(dtype=np.float32)
            in_e0[iva], _, _ = fit_predict_lgb_nested(Xi_tr, y_tr[itr], g_tr[itr], Xi_va, max_estimators=80, seed=RANDOM_SEED)

            no_tr, no_va, prov = build_fold_no_split(tr_df, cols, edges_df, itr_mask, iva_mask, y_tr[itr], g_tr[itr], seed=RANDOM_SEED)
            feat_cols = [c for c in no_tr.columns if c != "account_id"]
            df_itr_4b = pd.concat([tr_df.loc[itr_mask, cols].reset_index(drop=True), no_tr[feat_cols].reset_index(drop=True)], axis=1)
            df_iva_4b = pd.concat([tr_df.loc[iva_mask, cols].reset_index(drop=True), no_va[feat_cols].reset_index(drop=True)], axis=1)
            all_4b = cols + feat_cols
            in_e4b[iva], _, _ = fit_predict_lgb_nested(
                df_itr_4b[all_4b].to_numpy(dtype=np.float32),
                y_tr[itr],
                g_tr[itr],
                df_iva_4b[all_4b].to_numpy(dtype=np.float32),
                max_estimators=80,
                seed=RANDOM_SEED,
            )
            pr = fold_strict_prune(df_itr_4b, all_4b, seed=RANDOM_SEED)
            kept = pr["kept_cols"]
            in_e5d[iva], _ = compute_inner_cleanlab_lgb_prediction(
                df_itr_4b[kept].to_numpy(dtype=np.float32),
                y_tr[itr],
                g_tr[itr],
                df_iva_4b[kept].to_numpy(dtype=np.float32),
                max_estimators=80,
                seed=RANDOM_SEED,
            )
            assert prov["va_labels_accessed"] is False

        in_e12 = compute_inner_oof_isotonic(in_e0, y_tr, splits)
        in_e12b = compute_inner_oof_platt(in_e0, y_tr, g_tr, n_splits=3, seed=RANDOM_SEED)

        ths = {
            name: float(best_f1_over_grid(y_tr, arr)["best_threshold"])
            for name, arr in [("E0", in_e0), ("E4b", in_e4b), ("E5d", in_e5d), ("E12", in_e12), ("E12b", in_e12b)]
        }
        return (in_e0, in_e4b, in_e5d, in_e12, in_e12b), ths

    arrs_1, ths_1 = _run_inner_pipeline(df_orig)
    arrs_2, ths_2 = _run_inner_pipeline(df_mut)

    for a1, a2 in zip(arrs_1, arrs_2):
        assert np.max(np.abs(a1 - a2)) == 0.0
    assert ths_1 == ths_2


def test_outer_va_labels_never_shift_selected_threshold():
    rng = np.random.default_rng(RANDOM_SEED)
    y_tr = rng.integers(0, 2, size=500, dtype=np.int32)
    in_oof = np.clip(0.25 + 0.45 * y_tr + rng.normal(0, 0.15, size=500), 0.01, 0.99)
    y_va_clean = rng.integers(0, 2, size=120, dtype=np.int32)
    y_va_flipped = 1 - y_va_clean
    p_va = rng.uniform(0.0, 1.0, size=120)

    r1 = select_inner_threshold_and_eval_fold(y_tr, in_oof, y_va_clean, p_va)
    r2 = select_inner_threshold_and_eval_fold(y_tr, in_oof, y_va_flipped, p_va)
    assert r1["threshold"] == r2["threshold"]


def test_cluster_bootstrap_binary_f1_matches_sklearn_weighted():
    rng = np.random.default_rng(RANDOM_SEED)
    n_cust = 180
    cust = np.repeat([f"C_{i}" for i in range(n_cust)], 2)
    cust = cust[:320]
    y = rng.integers(0, 2, size=len(cust), dtype=np.int32)
    e0_pred = rng.integers(0, 2, size=len(cust), dtype=np.int32)
    c_pred = rng.integers(0, 2, size=len(cust), dtype=np.int32)

    res = cluster_bootstrap_binary_f1(y, cust, e0_pred, {"cand": c_pred}, n_boot=25, seed=RANDOM_SEED)

    # Verify exact algebraic match with weighted sklearn f1_score across same draws
    rng2 = np.random.default_rng(RANDOM_SEED)
    codes, _ = pd.factorize(cust)
    nc = int(codes.max() + 1)
    diffs = []
    for _ in range(25):
        drawn = rng2.integers(0, nc, size=nc)
        mult = np.bincount(drawn, minlength=nc)
        rw = mult[codes]
        nz = rw > 0
        f0 = float(f1_score(y[nz], e0_pred[nz], sample_weight=rw[nz], zero_division=0))
        fk = float(f1_score(y[nz], c_pred[nz], sample_weight=rw[nz], zero_division=0))
        diffs.append(fk - f0)
    assert abs(res["cand"]["delta_f1_mean"] - round(float(np.mean(diffs)), 6)) <= 1e-6
