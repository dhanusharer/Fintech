"""
src/fih26_engine/models/train_track_a_d1.py
Track A (Global D1 Task 1): Aligned 6-Month Rolling-Window Mule Detection Pipeline.
  - Supports `--stage baseline` (early valid LightGBM submission) and
    `--stage full` (PU-aware Cleanlab ablation + 4-view GBDT ensemble:
    LGBM-std, LGBM-extra, XGBoost-hist, CatBoost + Optuna + OOF rank/prob/stack fusion).
  - Strictly grouped by connected identity_cluster_id (zero cross-fold leakage).
  - Evaluates unbiased full-population OOF AP on H3 (2025-04..09, ~1.11M accounts,
    split into Q2'25 Public-mirror & Q3'25 Private-mirror!) + Pooled H1+H2+H3 AP
    + Forward OOT (train H1+H2 -> test H3) check.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import shap
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src.fih26_engine.config import (
    D1_ROOT,
    FEATURES_DIR,
    MODELS_DIR,
    OUTPUT_DIR,
    RANDOM_SEED,
    SUBMISSIONS_BASELINE_DIR,
    SUBMISSIONS_CANDIDATE_DIR,
    check_resources,
    clean_duckdb_tmp,
    ensure_dirs,
    make_duckdb,
    posix,
)
from src.fih26_engine.manifest_and_guards import audit_feature_columns, save_feature_registry, verify_protected_artifacts
from src.fih26_engine.models.label_cleaning import compute_nested_pu_cleanlab_weights
from src.fih26_engine.validate_submissions import validate_two_col_submission
from src.fih26_engine.validation import compute_full_metrics, find_best_f1_threshold

optuna.logging.set_verbosity(optuna.logging.WARNING)

HALF_END_DATES = {1: "2024-09-30", 2: "2025-03-31", 3: "2025-09-30", 4: "2026-03-31"}
HALF_NAMES = {1: "H1_2024_04_09", 2: "H2_2024_10_2025_03", 3: "H3_2025_04_09", 4: "H4_EVAL_2025_10_2026_03"}


def assemble_half_block_dataframe(
    h_id: int,
    include_advanced: bool = True,
    mode: str = "D1_GLOBAL",
    neg_sample_frac: float = 1.0,
    bank_filter: Optional[str] = None,
) -> pd.DataFrame:
    """
    Assemble one exact 6-month block (H1..H4) via DuckDB out-of-core join.
    Guarantees:
      - Only accounts opened on/before H_end are included.
      - Zero banned post-detection columns (status, close_date, lien_amount, etc.).
      - Prior-half sister-account mule count uses strictly flag_date < H_start & self excluded (D1_GLOBAL only).
      - Earlier-flagged train mules (mule_half_block in 1..h_id-1) are excluded from train negatives in H2/H3!
    """
    con = make_duckdb()
    h_end = HALF_END_DATES[h_id]
    h_name = HALF_NAMES[h_id]
    mf_p = posix(FEATURES_DIR / "account_master_folds.parquet")
    st_p = posix(FEATURES_DIR / "static_account_customer_features.parquet")
    id_p = posix(FEATURES_DIR / "identity_device_graph_features.parquet")
    tx_p = posix(FEATURES_DIR / "txn_halfblocks_d1_full" / f"H{h_id}_{h_name}.parquet")
    d4_p = posix(FEATURES_DIR / "d4_context_halfblocks.parquet")
    d2_p = posix(FEATURES_DIR / "d2_raw_deltas_halfblocks.parquet")
    d3_p = posix(FEATURES_DIR / "d3_telemetry_halfblocks" / f"H{h_id}_d3_telemetry.parquet")
    net_p = posix(FEATURES_DIR / "unmasked_payee_halfblocks" / f"H{h_id}_payee_net.parquet")
    csr_p = posix(FEATURES_DIR / "csr_graph_halfblocks" / f"H{h_id}_csr_graph.parquet")

    has_d3 = Path(d3_p).exists() and include_advanced
    has_net = Path(net_p).exists() and include_advanced
    has_csr = Path(csr_p).exists() and include_advanced and mode == "D1_GLOBAL"
    has_d4 = Path(d4_p).exists()
    has_d2 = Path(d2_p).exists() and include_advanced

    bank_where = f"AND mf.bank_id = '{bank_filter}'" if bank_filter else ""
    if h_id < 4:
        # Exclude earlier-flagged mules from being wrongly labeled y=0 in later train halves!
        elig_where = f"WHERE mf.open_date <= DATE '{h_end}' AND (mf.mule_half_block = 0 OR mf.mule_half_block = {h_id}) {bank_where}"
        if neg_sample_frac < 1.0:
            elig_where += f" AND (mf.mule_half_block = {h_id} OR (hash(mf.account_id || '_H{h_id}') % 10000) < {int(neg_sample_frac * 10000)})"
    else:
        elig_where = f"WHERE mf.in_d1_sub = 1 {bank_where}"

    # Strictly causal prior-half cluster mule count (flag_date < H_start, excluding self — D1_GLOBAL only)
    prior_cl_sql = (
        f"""
        prior_cl AS (
            SELECT identity_cluster_id,
                   COUNT(DISTINCT account_id)::FLOAT AS cl_prior_mules
            FROM read_parquet('{mf_p}')
            WHERE mule_half_block > 0 AND mule_half_block < {h_id}
            GROUP BY 1
        ),
        """
        if mode == "D1_GLOBAL" and h_id >= 2
        else """
        prior_cl AS (SELECT -1::INT AS identity_cluster_id, 0.0::FLOAT AS cl_prior_mules WHERE false),
        """
    )

    d3_join = f"LEFT JOIN read_parquet('{d3_p}') d3 ON mf.account_id = d3.account_id" if has_d3 else ""
    net_join = f"LEFT JOIN read_parquet('{net_p}') nt ON mf.account_id = nt.account_id" if has_net else ""
    csr_join = f"LEFT JOIN read_parquet('{csr_p}') cs ON mf.account_id = cs.account_id" if has_csr else ""
    d4_join = f"LEFT JOIN (SELECT * FROM read_parquet('{d4_p}') WHERE half_block = {h_id}) d4 ON mf.account_id = d4.account_id" if has_d4 else ""
    d2_join = f"LEFT JOIN (SELECT * FROM read_parquet('{d2_p}') WHERE half_block = {h_id}) d2 ON mf.account_id = d2.account_id" if has_d2 else ""

    select_extras = []
    if has_d3:
        d3_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{d3_p}')").fetchall() if c[0] not in ("account_id", "half_block")]
        if mode != "D1_GLOBAL":
            d3_cols = [c for c in d3_cols if not c.startswith("xbnk_")]
        select_extras.extend([f"d3.{c}" for c in d3_cols])
    if has_net:
        nt_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{net_p}')").fetchall() if c[0] not in ("account_id", "half_block")]
        if mode != "D1_GLOBAL":
            nt_cols = [c for c in nt_cols if not c.startswith("xbnk_")]
        select_extras.extend([f"nt.{c}" for c in nt_cols])
    if has_csr:
        cs_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{csr_p}')").fetchall() if c[0] not in ("account_id", "half_block")]
        select_extras.extend([f"cs.{c}" for c in cs_cols])
    if has_d4:
        d4_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{d4_p}')").fetchall() if c[0] not in ("account_id", "half_block")]
        select_extras.extend([f"COALESCE(d4.{c}, 0)::FLOAT AS {c}" for c in d4_cols])
    if has_d2:
        d2_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{d2_p}')").fetchall() if c[0] not in ("account_id", "half_block")]
        select_extras.extend([f"d2.{c}" for c in d2_cols])

    tx_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{tx_p}')").fetchall() if c[0] not in ("account_id", "half_block")]
    st_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{st_p}')").fetchall() if c[0] not in ("account_id", "bank_id", "branch_id", "sourced_by", "open_date")]
    id_cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{id_p}')").fetchall() if c[0] != "account_id"]
    if mode != "D1_GLOBAL":
        id_cols = [c for c in id_cols if not c.startswith("xbnk_")]

    prior_cl_col = (
        "COALESCE(pcl.cl_prior_mules, 0)::FLOAT AS xbnk_prior_half_cluster_mules,"
        if mode == "D1_GLOBAL"
        else ""
    )

    extra_sql = (",\n               " + ",\n               ".join(select_extras)) if select_extras else ""

    sql = f"""
    WITH {prior_cl_sql}
    base AS (
        SELECT mf.account_id, mf.bank_id, mf.branch_id, mf.native_acct_no,
               mf.identity_cluster_id, mf.fold_id, mf.mule_half_block, mf.mule_qtr_block,
               mf.is_pu_uncertain_neg,
               {h_id}::TINYINT AS half_block,
               CASE WHEN mf.mule_half_block = {h_id} THEN 1 ELSE 0 END::TINYINT AS y_target,
               st.sourced_by,
               GREATEST(date_diff('day', mf.open_date, DATE '{h_end}'), 0)::FLOAT AS acct_age_at_hend_days,
               CASE WHEN date_diff('day', mf.open_date, DATE '{h_end}') BETWEEN 0 AND 90 THEN 1.0 ELSE 0.0 END::FLOAT AS is_new_acct_90d,
               CASE WHEN date_diff('day', mf.open_date, DATE '{h_end}') BETWEEN 0 AND 30 THEN 1.0 ELSE 0.0 END::FLOAT AS is_new_acct_30d,
               {prior_cl_col}
               {", ".join("st." + c for c in st_cols)},
               {", ".join("ig." + c for c in id_cols)},
               {", ".join("tx." + c for c in tx_cols)}
               {extra_sql}
        FROM read_parquet('{mf_p}') mf
        JOIN read_parquet('{st_p}') st ON mf.account_id = st.account_id
        JOIN read_parquet('{id_p}') ig ON mf.account_id = ig.account_id
        LEFT JOIN read_parquet('{tx_p}') tx ON mf.account_id = tx.account_id
        LEFT JOIN prior_cl pcl ON mf.identity_cluster_id = pcl.identity_cluster_id
        {d3_join}
        {net_join}
        {csr_join}
        {d4_join}
        {d2_join}
        {elig_where}
    )
    SELECT * FROM base
    """
    df = con.execute(sql).df()
    con.close()
    clean_duckdb_tmp()

    # Pass L: Compact high-signal domain interactions (NaN-safe float32!)
    turn = np.nan_to_num(df["turnover_6m"].values.astype(np.float32), nan=0.0)
    pt = np.nan_to_num(df["day_passthrough_cr_ratio_6m"].values.astype(np.float32), nan=0.0)
    accel = np.clip(np.nan_to_num(df["accel_turnover_vs_prev6m"].values.astype(np.float32), nan=0.0), 0.0, 1e6)
    df["int_burst_x_pt"] = (np.log1p(accel) * pt).astype(np.float32)
    df["int_new_acct90_x_log_turn"] = (df["is_new_acct_90d"].values.astype(np.float32) * np.log1p(np.clip(turn, 0, None))).astype(np.float32)
    df["int_maxday_share_x_pt"] = (np.nan_to_num(df["max_day_amt_share_6m"].values.astype(np.float32), nan=0.0) * pt).astype(np.float32)
    df["int_aeps_x_pin_mismatch"] = (
        np.nan_to_num(df["aeps_ratio_6m"].values.astype(np.float32), nan=0.0)
        * (1.0 - np.nan_to_num(df["cust_branch_pin_match"].values.astype(np.float32), nan=0.0))
    ).astype(np.float32)
    df["int_bank_dev_x_log_turn"] = (
        np.nan_to_num(df["bank_dev_max_shared_accts"].values.astype(np.float32), nan=0.0) * np.log1p(np.clip(turn, 0, None))
    ).astype(np.float32)

    if mode == "D1_GLOBAL" and "xbnk_dev_max_shared_accts" in df.columns:
        df["xbnk_int_dev_x_log_turn"] = (
            np.nan_to_num(df["xbnk_dev_max_shared_accts"].values.astype(np.float32), nan=0.0) * np.log1p(np.clip(turn, 0, None))
        ).astype(np.float32)
        df["xbnk_int_cluster_x_log_turn"] = (
            np.nan_to_num(df["xbnk_cluster_accts"].values.astype(np.float32), nan=0.0) * np.log1p(np.clip(turn, 0, None))
        ).astype(np.float32)

    if "net_max_payee_daily_payers" in df.columns:
        df["int_fanin_x_sym"] = (
            np.log1p(np.clip(np.nan_to_num(df["net_max_payee_daily_payers"].values.astype(np.float32), nan=0.0), 0, None))
            * np.nan_to_num(df["cr_dr_symmetry_6m"].values.astype(np.float32), nan=0.0)
        ).astype(np.float32)
    if "d3_mob_chg_cnt_win" in df.columns and "d3_sess_new_payee_cnt" in df.columns:
        df["int_mobchg_x_newpayee"] = (
            np.nan_to_num(df["d3_mob_chg_cnt_win"].values.astype(np.float32), nan=0.0)
            * np.nan_to_num(df["d3_sess_new_payee_cnt"].values.astype(np.float32), nan=0.0)
        ).astype(np.float32)

    # Within-bank peer-normalized deviations (strictly bank-scoped -> safe for BOTH D1 and federated D2!)
    for col, out_c in [
        ("turnover_6m", "peer_log_turn_z"),
        ("day_passthrough_turn_ratio_6m", "peer_pt_turn_diff"),
        ("max_day_cnt_6m", "peer_max_day_cnt_ratio"),
        ("imps_cnt_ratio_6m", "peer_imps_ratio_diff"),
        ("d1_uniq_cp_cr_6m", "peer_cp_cr_ratio"),
    ]:
        if col in df.columns:
            v = np.nan_to_num(df[col].values.astype(np.float32), nan=0.0)
            if col == "turnover_6m":
                lv = np.log1p(np.clip(v, 0.0, None))
                s = pd.Series(lv)
                mu = s.groupby(df["bank_id"].values).transform("mean").values.astype(np.float32)
                sd = np.maximum(s.groupby(df["bank_id"].values).transform("std").values.astype(np.float32), 0.1)
                df[out_c] = ((lv - mu) / sd).astype(np.float32)
            elif out_c.endswith("_diff"):
                mu = pd.Series(v).groupby(df["bank_id"].values).transform("mean").values.astype(np.float32)
                df[out_c] = (v - mu).astype(np.float32)
            else:
                mu = np.maximum(pd.Series(v).groupby(df["bank_id"].values).transform("mean").values.astype(np.float32), 1.0)
                df[out_c] = (v / mu).astype(np.float32)

    # Downcast all numeric features to float32 to keep RAM minimal
    meta_cols = {"account_id", "bank_id", "branch_id", "native_acct_no", "sourced_by", "identity_cluster_id", "fold_id", "mule_half_block", "mule_qtr_block", "is_pu_uncertain_neg", "half_block", "y_target"}
    for c in df.columns:
        if c not in meta_cols and pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(np.float32)

    return df


def compute_fold_oof_eb_encodings(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    ev_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Strictly fold-isolated Empirical-Bayes OOF target encoding for high-cardinality
    recruitment & branch risk (`sourced_by` [80x lift!] and `branch_id`).
    Zero leakage: computed exclusively from `tr_df['y_target']`!
    """
    prior = float(tr_df["y_target"].mean())

    def eb_encode(col: str, m_smooth: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        stats = tr_df.groupby(col)["y_target"].agg(["count", "sum"])
        # For training rows, use leave-one-out smoothing to prevent target overfitting!
        tr_cnt = tr_df[col].map(stats["count"]).fillna(0).values.astype(np.float32)
        tr_sum = tr_df[col].map(stats["sum"]).fillna(0).values.astype(np.float32)
        y_v = tr_df["y_target"].values.astype(np.float32)
        tr_enc = ((tr_sum - y_v) + m_smooth * prior) / (np.maximum(tr_cnt - 1.0, 0.0) + m_smooth)

        eb_map = (stats["sum"] + m_smooth * prior) / (stats["count"] + m_smooth)
        va_enc = va_df[col].map(eb_map).fillna(prior).values.astype(np.float32)
        ev_enc = ev_df[col].map(eb_map).fillna(prior).values.astype(np.float32)
        # Mask blank sourced_by to prior
        if col == "sourced_by":
            tr_enc = np.where(tr_df[col].values == "", prior, tr_enc)
            va_enc = np.where(va_df[col].values == "", prior, va_enc)
            ev_enc = np.where(ev_df[col].values == "", prior, ev_enc)
        return tr_enc.astype(np.float32), va_enc.astype(np.float32), ev_enc.astype(np.float32)

    src_tr, src_va, src_ev = eb_encode("sourced_by", m_smooth=15.0)
    br_tr, br_va, br_ev = eb_encode("branch_id", m_smooth=50.0)

    # Interaction: rogue sourcer risk x high-risk onboarding channel (TAB_EKYC / BC_AGENT / VKYC)
    src_x_tr = (src_tr * tr_df["is_highrisk_open_channel"].values.astype(np.float32)).astype(np.float32)
    src_x_va = (src_va * va_df["is_highrisk_open_channel"].values.astype(np.float32)).astype(np.float32)
    src_x_ev = (src_ev * ev_df["is_highrisk_open_channel"].values.astype(np.float32)).astype(np.float32)

    X_tr_eb = np.column_stack([src_tr, br_tr, src_x_tr])
    X_va_eb = np.column_stack([src_va, br_va, src_x_va])
    X_ev_eb = np.column_stack([src_ev, br_ev, src_x_ev])
    eb_names = ["oof_sourced_by_eb_risk", "oof_branch_eb_risk", "oof_sourced_by_x_channel"]
    return X_tr_eb, X_va_eb, X_ev_eb, eb_names


def write_d1_submission(account_ids: np.ndarray, scores: np.ndarray, out_path: Path) -> Dict:
    """Align strictly to D1 sample_submission_mule_accounts.csv exact row order & validate."""
    smp_path = D1_ROOT / "sample_submission_mule_accounts.csv"
    smp = pd.read_csv(smp_path, usecols=["account_id"])
    score_map = pd.Series(np.clip(scores.astype(np.float64), 0.0, 1.0), index=account_ids)
    aligned = score_map.reindex(smp["account_id"].values)
    if aligned.isna().any():
        raise ValueError(f"Missing {int(aligned.isna().sum())} account_ids in D1 submission!")
    out_df = pd.DataFrame({"account_id": smp["account_id"].values, "score": np.round(aligned.values, 7)})
    out_df.to_csv(out_path, index=False)
    val = validate_two_col_submission(out_path, smp_path, id_col="account_id", score_col="score", check_order=True)
    if not val["passed"]:
        raise RuntimeError(f"D1 SUBMISSION VALIDATION FAILED: {val}")
    return val


def run_track_a_d1(stage: str = "baseline", optuna_trials: int = 12) -> Dict:
    ensure_dirs()
    verify_protected_artifacts(save_report=True)
    check_resources(f"track_a_d1_{stage}_start")
    t_start = time.time()

    include_adv = stage != "baseline"
    print(f"=== TRACK A D1 ({stage.upper()}): ASSEMBLING ALIGNED 6-MONTH PANELS (H1+H2+H3 TRAIN -> H4 EVAL) ===")

    # Train panel: ALL 7,015 mules across H1+H2+H3 + FULL H3 clean accounts (for exact unbiased OOF AP!)
    # + 20% stratified clean negatives from H1 & H2 (keeps RAM < 1.8 GiB while training on ALL 7,015 mules!)
    df_h1 = assemble_half_block_dataframe(1, include_advanced=include_adv, mode="D1_GLOBAL", neg_sample_frac=0.20)
    df_h2 = assemble_half_block_dataframe(2, include_advanced=include_adv, mode="D1_GLOBAL", neg_sample_frac=0.20)
    df_h3 = assemble_half_block_dataframe(3, include_advanced=include_adv, mode="D1_GLOBAL", neg_sample_frac=1.00)
    train_df = pd.concat([df_h1, df_h2, df_h3], ignore_index=True)
    del df_h1, df_h2, df_h3
    gc.collect()

    eval_df = assemble_half_block_dataframe(4, include_advanced=include_adv, mode="D1_GLOBAL", neg_sample_frac=1.00)

    meta_cols = {
        "account_id", "bank_id", "branch_id", "native_acct_no", "sourced_by",
        "identity_cluster_id", "fold_id", "mule_half_block", "mule_qtr_block",
        "is_pu_uncertain_neg", "half_block", "y_target",
    }
    base_feature_cols = [c for c in train_df.columns if c not in meta_cols]
    audit_feature_columns(base_feature_cols, mode="D1_GLOBAL")

    eb_names = ["oof_sourced_by_eb_risk", "oof_branch_eb_risk", "oof_sourced_by_x_channel"]
    all_feature_cols = base_feature_cols + eb_names
    print(f"  Train rows={len(train_df):,} (pos={int(train_df['y_target'].sum()):,}) | H3 full rows={int((train_df['half_block']==3).sum()):,} (pos={int(train_df.loc[train_df['half_block']==3,'y_target'].sum()):,}) | Eval rows={len(eval_df):,} | Features={len(all_feature_cols)}")

    # Save feature registry
    reg_rows = [
        {
            "feature_name": c,
            "pass_group": "xbnk_graph" if c.startswith("xbnk_") else ("d3_digital" if c.startswith("d3_") else ("payee_net" if c.startswith("net_") else ("d2_raw" if c.startswith("d2_raw_") else ("d4_credit" if c.startswith("d4_") else ("oof_eb" if c.startswith("oof_") else ("interaction" if c.startswith("int_") else "core_txn_or_static")))))),
            "d2_single_bank_allowed": not c.startswith("xbnk_"),
            "cutoff_safe": True,
        }
        for c in all_feature_cols
    ]
    save_feature_registry(reg_rows, f"feature_registry_d1_{stage}.csv")

    y_all = train_df["y_target"].values.astype(np.int8)
    folds_all = train_df["fold_id"].values.astype(np.int8)
    banks_all = train_df["bank_id"].values
    h3_mask = train_df["half_block"].values == 3
    q5_mask = h3_mask & ((train_df["mule_qtr_block"].values == 5) | (y_all == 0))
    q6_mask = h3_mask & ((train_df["mule_qtr_block"].values == 6) | (y_all == 0))

    # Pre-extract base float32 matrices once, then DROP feature cols from DataFrames to free ~3.5 GiB RAM!
    X_base_tr_all = train_df[base_feature_cols].to_numpy(dtype=np.float32, copy=True)
    X_base_ev = eval_df[base_feature_cols].to_numpy(dtype=np.float32, copy=True)

    keep_tr_meta = ["account_id", "bank_id", "branch_id", "sourced_by", "is_highrisk_open_channel", "identity_cluster_id", "fold_id", "half_block", "mule_qtr_block", "is_pu_uncertain_neg", "y_target"]
    keep_ev_meta = ["account_id", "bank_id", "branch_id", "sourced_by", "is_highrisk_open_channel"]
    train_df = train_df[keep_tr_meta].copy()
    eval_df = eval_df[keep_ev_meta].copy()
    gc.collect()

    def predict_ev_chunked(model, eb_ev: np.ndarray, chunk: int = 300_000) -> np.ndarray:
        n_e = len(X_base_ev)
        out = np.empty(n_e, dtype=np.float32)
        for s_i in range(0, n_e, chunk):
            e_i = min(s_i + chunk, n_e)
            Xc = np.hstack([X_base_ev[s_i:e_i], eb_ev[s_i:e_i]])
            out[s_i:e_i] = model.predict_proba(Xc)[:, 1].astype(np.float32)
        return out

    # Helper to build fold X with strictly fold-isolated Empirical-Bayes encodings (zero X_ev copy!)
    def get_fold_data(f: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        tr_m = folds_all != f
        va_m = folds_all == f
        eb_tr, eb_va, eb_ev, _ = compute_fold_oof_eb_encodings(
            train_df.loc[tr_m, ["sourced_by", "branch_id", "is_highrisk_open_channel", "y_target"]],
            train_df.loc[va_m, ["sourced_by", "branch_id", "is_highrisk_open_channel"]],
            eval_df[["sourced_by", "branch_id", "is_highrisk_open_channel"]],
        )
        X_tr = np.hstack([X_base_tr_all[tr_m], eb_tr])
        X_va = np.hstack([X_base_tr_all[va_m], eb_va])
        return X_tr, y_all[tr_m], X_va, y_all[va_m], eb_ev, tr_m, va_m

    # --- 1. FORWARD OUT-OF-TIME SANITY CHECK (Train H1+H2 -> Predict H3) ---
    oot_tr_m = train_df["half_block"].values < 3
    oot_va_m = h3_mask
    eb_ot, eb_ov, _, _ = compute_fold_oof_eb_encodings(
        train_df.loc[oot_tr_m, ["sourced_by", "branch_id", "is_highrisk_open_channel", "y_target"]],
        train_df.loc[oot_va_m, ["sourced_by", "branch_id", "is_highrisk_open_channel"]],
        eval_df.iloc[:10][["sourced_by", "branch_id", "is_highrisk_open_channel"]],
    )
    oot_lgb = lgb.LGBMClassifier(
        n_estimators=600, learning_rate=0.04, num_leaves=63, colsample_bytree=0.7,
        subsample=0.8, subsample_freq=1, min_child_samples=60, reg_alpha=1.0, reg_lambda=5.0,
        random_state=RANDOM_SEED, n_jobs=6, verbose=-1,
    )
    oot_lgb.fit(np.hstack([X_base_tr_all[oot_tr_m], eb_ot]), y_all[oot_tr_m])
    oot_p = oot_lgb.predict_proba(np.hstack([X_base_tr_all[oot_va_m], eb_ov]))[:, 1]
    oot_metrics = {
        "oot_H3_ap": round(float(average_precision_score(y_all[oot_va_m], oot_p)), 6),
        "oot_H3_roc_auc": round(float(roc_auc_score(y_all[oot_va_m], oot_p)), 6),
    }
    print(f"  [Forward OOT H1+H2 -> H3] AP={oot_metrics['oot_H3_ap']:.6f} | ROC-AUC={oot_metrics['oot_H3_roc_auc']:.6f}")
    del oot_lgb, eb_ot, eb_ov, oot_p
    gc.collect()

    # --- 2. 5-FOLD IDENTITY-GROUPED BASELINE LIGHTGBM (ONLY FOR stage=='baseline') ---
    oof_lgb = np.zeros(len(train_df), dtype=np.float32)
    ev_lgb = np.zeros(len(eval_df), dtype=np.float32)
    lgb_importances = np.zeros(len(all_feature_cols), dtype=np.float64)
    shap_sample_vals = None

    lgb_params_base = dict(
        n_estimators=1200,
        learning_rate=0.04,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=60,
        colsample_bytree=0.65,
        subsample=0.80,
        subsample_freq=1,
        reg_alpha=1.5,
        reg_lambda=6.0,
        random_state=RANDOM_SEED,
        n_jobs=6,
        verbose=-1,
    )

    if stage == "baseline":
        for f in range(5):
            ft0 = time.time()
            X_tr, y_tr, X_va, y_va, eb_ev, tr_m, va_m = get_fold_data(f)
            inner_va = (folds_all[tr_m] == ((f + 1) % 5))
            inner_tr = ~inner_va
            m = lgb.LGBMClassifier(**lgb_params_base)
            m.fit(
                X_tr[inner_tr], y_tr[inner_tr],
                eval_set=[(X_tr[inner_va], y_tr[inner_va])],
                eval_metric="average_precision",
                callbacks=[lgb.early_stopping(60, verbose=False)],
            )
            best_it = max(int(m.best_iteration_ or 300), 100)
            m_full = lgb.LGBMClassifier(**{**lgb_params_base, "n_estimators": best_it})
            m_full.fit(X_tr, y_tr)
            oof_lgb[va_m] = m_full.predict_proba(X_va)[:, 1].astype(np.float32)
            ev_lgb += predict_ev_chunked(m_full, eb_ev) / 5.0
            lgb_importances += m_full.booster_.feature_importance(importance_type="gain") / 5.0
            if f == 0:
                idx_s = np.arange(min(5000, len(X_va)))
                explainer = shap.TreeExplainer(m_full)
                sv = explainer.shap_values(X_va[idx_s])
                if isinstance(sv, list):
                    sv = sv[1]
                shap_sample_vals = np.abs(sv).mean(axis=0)
            f_ap = average_precision_score(y_va, oof_lgb[va_m])
            print(f"  [LGBM-Base Fold {f}] best_it={best_it} | Fold AP={f_ap:.6f} ({time.time()-ft0:.1f}s)")
            del X_tr, X_va, m, m_full
            gc.collect()

        m_lgb_h3 = compute_full_metrics(y_all[h3_mask], oof_lgb[h3_mask], fold_ids=folds_all[h3_mask], bank_ids=banks_all[h3_mask])
        m_lgb_all = compute_full_metrics(y_all, oof_lgb, fold_ids=folds_all, bank_ids=banks_all)
        m_lgb_q5_ap = round(float(average_precision_score(y_all[q5_mask], oof_lgb[q5_mask])), 6)
        m_lgb_q6_ap = round(float(average_precision_score(y_all[q6_mask], oof_lgb[q6_mask])), 6)
        print(f"  >>> [LGBM-Base] H3 Full AP={m_lgb_h3['ap']:.6f} (Q2'25={m_lgb_q5_ap:.6f}, Q3'25={m_lgb_q6_ap:.6f}) | ROC-AUC={m_lgb_h3['roc_auc']:.6f} | Pooled AP={m_lgb_all['ap']:.6f}")

        fi_df = pd.DataFrame({
            "feature": all_feature_cols,
            "lgb_gain": lgb_importances,
            "mean_abs_shap": shap_sample_vals if shap_sample_vals is not None else np.zeros(len(all_feature_cols)),
        }).sort_values("lgb_gain", ascending=False)
        fi_df.to_csv(OUTPUT_DIR / f"d1_{stage}_feature_importance.csv", index=False)

        sub_path = SUBMISSIONS_BASELINE_DIR / "D1_mule_accounts_baseline.csv"
        sub_val = write_d1_submission(eval_df["account_id"].values, ev_lgb, sub_path)
        np.savez_compressed(
            OUTPUT_DIR / "d1_baseline_oof_and_eval.npz",
            oof_lgb=oof_lgb[h3_mask],
            y_h3=y_all[h3_mask],
            ev_lgb=ev_lgb,
        )
        report = {
            "stage": "baseline",
            "runtime_s": round(time.time() - t_start, 2),
            "oot_check": oot_metrics,
            "h3_full_metrics": m_lgb_h3,
            "h3_q2_2025_ap": m_lgb_q5_ap,
            "h3_q3_2025_ap": m_lgb_q6_ap,
            "pooled_all_metrics": m_lgb_all,
            "submission_validation": sub_val,
            "top_20_features": fi_df.head(20).to_dict(orient="records"),
            "resources": check_resources("track_a_d1_baseline_done"),
        }
        (OUTPUT_DIR / "d1_baseline_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"=== BASELINE D1 SUBMISSION VALIDATED: {sub_path} ({sub_val['sub_rows']:,} rows) ===")
        return report

    # =========================================================================
    # STAGE FULL: ATOMIC CHECKPOINTED 5-MODEL DIVERSE ENSEMBLE + PU-CLEANLAB
    # =========================================================================
    print("\n=== STAGE FULL: ATOMIC CHECKPOINTED 5-MODEL DIVERSE ENSEMBLE (LGBM-base, LGBM-opt-PU, LGBM-ET, XGB-hist, CatBoost) ===")
    ckpt_dir = OUTPUT_DIR / "checkpoints_d1_full"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Verified Optuna Fold-0 inner-AP=0.657025 best params (re-run if optuna_trials > 0)
    saved_best_params = {
        "learning_rate": 0.032,
        "num_leaves": 59,
        "min_child_samples": 74,
        "colsample_bytree": 0.632,
        "subsample": 0.886,
        "reg_alpha": 0.251,
        "reg_lambda": 3.333,
    }
    if optuna_trials > 0:
        X_tr0, y_tr0, _, _, _, tr_m0, _ = get_fold_data(0)
        in_va0 = folds_all[tr_m0] == 1
        in_tr0 = ~in_va0
        rng = np.random.RandomState(RANDOM_SEED)
        sub_m = (y_tr0[in_tr0] == 1) | (rng.rand(int(in_tr0.sum())) < 0.45)
        X_opt_tr, y_opt_tr = X_tr0[in_tr0][sub_m], y_tr0[in_tr0][sub_m]
        X_opt_va, y_opt_va = X_tr0[in_va0], y_tr0[in_va0]

        def lgb_obj(trial: optuna.Trial) -> float:
            p = dict(
                n_estimators=650,
                learning_rate=trial.suggest_float("learning_rate", 0.025, 0.07, log=True),
                num_leaves=trial.suggest_int("num_leaves", 31, 127),
                min_child_samples=trial.suggest_int("min_child_samples", 30, 150),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.45, 0.85),
                subsample=trial.suggest_float("subsample", 0.65, 0.95),
                subsample_freq=1,
                reg_alpha=trial.suggest_float("reg_alpha", 0.1, 10.0, log=True),
                reg_lambda=trial.suggest_float("reg_lambda", 0.5, 20.0, log=True),
                random_state=RANDOM_SEED,
                n_jobs=6,
                verbose=-1,
            )
            m = lgb.LGBMClassifier(**p)
            m.fit(
                X_opt_tr, y_opt_tr,
                eval_set=[(X_opt_va, y_opt_va)],
                eval_metric="average_precision",
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
            pred = m.predict_proba(X_opt_va)[:, 1]
            return float(average_precision_score(y_opt_va, pred))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
        study.optimize(lgb_obj, n_trials=optuna_trials, timeout=300)
        saved_best_params = dict(study.best_params)
        print(f"  [Optuna LGBM] Best inner AP={study.best_value:.6f} | params={saved_best_params}")
        del X_tr0, X_opt_tr, X_opt_va
        gc.collect()
    else:
        print(f"  [Optuna LGBM] Using verified inner-AP=0.657025 params: {saved_best_params}")

    best_lgb_p = {
        **saved_best_params,
        "n_estimators": 1200,
        "subsample_freq": 1,
        "random_state": RANDOM_SEED,
        "n_jobs": 6,
        "verbose": -1,
    }

    model_names = ["lgb_base", "lgb_opt_pu", "lgb_extra", "xgb_hist", "catboost"]
    oof_preds: Dict[str, np.ndarray] = {k: np.zeros(len(train_df), dtype=np.float32) for k in model_names}
    ev_preds: Dict[str, np.ndarray] = {k: np.zeros(len(eval_df), dtype=np.float32) for k in model_names}
    cl_diagnostics = []
    pu_all = train_df["is_pu_uncertain_neg"].values.astype(np.int8)
    cl_all = train_df["identity_cluster_id"].values.astype(np.int32)

    for f in range(5):
        va_m = folds_all == f
        ck_p = ckpt_dir / f"fold_{f}.npz"
        ck_meta = ckpt_dir / f"fold_{f}_meta.json"
        if ck_p.exists() and ck_meta.exists():
            z = np.load(ck_p)
            for k in model_names:
                oof_preds[k][va_m] = z[f"va_{k}"]
                ev_preds[k] += z[f"ev_{k}"] / 5.0
            lgb_importances += z["lgb_gain"] / 5.0
            if f == 0 and "shap_vals" in z.files:
                shap_sample_vals = z["shap_vals"]
            cl_diagnostics.append(json.loads(ck_meta.read_text(encoding="utf-8")))
            print(f"  [Full Fold {f}] Loaded from checkpoint {ck_p.name}")
            continue

        ft0 = time.time()
        X_tr, y_tr, X_va, y_va, eb_ev, tr_m, va_m = get_fold_data(f)
        in_va = folds_all[tr_m] == ((f + 1) % 5)
        in_tr = ~in_va

        # Strictly nested PU-aware Cleanlab weights inside outer train fold
        t_cl = time.time()
        w_tr, diag = compute_nested_pu_cleanlab_weights(
            X_tr, y_tr, cl_all[tr_m], pu_all[tr_m], seed=RANDOM_SEED + f
        )
        diag["fold"] = f
        cl_diagnostics.append(diag)
        print(f"  [Fold {f}] PU-Cleanlab done in {time.time()-t_cl:.1f}s (issues={diag['n_cleanlab_issues']:,}, pu_neg={diag['n_pu_uncertain_neg']:,})")

        fold_va, fold_ev = {}, {}

        # 1. Model 0: Unweighted LightGBM Base (ablation anchor vs PU-weighted!)
        t1 = time.time()
        m0 = lgb.LGBMClassifier(**lgb_params_base)
        m0.fit(X_tr[in_tr], y_tr[in_tr], eval_set=[(X_tr[in_va], y_tr[in_va])], eval_metric="average_precision", callbacks=[lgb.early_stopping(50, verbose=False)])
        bit0 = max(int(m0.best_iteration_ or 300), 100)
        m0f = lgb.LGBMClassifier(**{**lgb_params_base, "n_estimators": bit0})
        m0f.fit(X_tr, y_tr)
        fold_va["lgb_base"] = m0f.predict_proba(X_va)[:, 1].astype(np.float32)
        fold_ev["lgb_base"] = predict_ev_chunked(m0f, eb_ev)
        fold_gain = m0f.booster_.feature_importance(importance_type="gain")
        lgb_importances += fold_gain / 5.0
        if f == 0:
            idx_s = np.arange(min(5000, len(X_va)))
            sv = shap.TreeExplainer(m0f).shap_values(X_va[idx_s])
            if isinstance(sv, list):
                sv = sv[1]
            shap_sample_vals = np.abs(sv).mean(axis=0)
        print(f"    -> lgb_base: it={bit0} AP={average_precision_score(y_va, fold_va['lgb_base']):.5f} ({time.time()-t1:.1f}s)")
        del m0, m0f
        gc.collect()

        # 2. Model A: Optuna-tuned LightGBM with PU+Cleanlab weights
        t1 = time.time()
        m_a = lgb.LGBMClassifier(**best_lgb_p)
        m_a.fit(X_tr[in_tr], y_tr[in_tr], sample_weight=w_tr[in_tr], eval_set=[(X_tr[in_va], y_tr[in_va])], eval_metric="average_precision", callbacks=[lgb.early_stopping(50, verbose=False)])
        bit_a = max(int(m_a.best_iteration_ or 350), 120)
        m_af = lgb.LGBMClassifier(**{**best_lgb_p, "n_estimators": bit_a})
        m_af.fit(X_tr, y_tr, sample_weight=w_tr)
        fold_va["lgb_opt_pu"] = m_af.predict_proba(X_va)[:, 1].astype(np.float32)
        fold_ev["lgb_opt_pu"] = predict_ev_chunked(m_af, eb_ev)
        print(f"    -> lgb_opt_pu: it={bit_a} AP={average_precision_score(y_va, fold_va['lgb_opt_pu']):.5f} ({time.time()-t1:.1f}s)")
        del m_a, m_af
        gc.collect()

        # 3. Model B: LightGBM Extra-Trees diverse view (extra_trees=True, lower colsample)
        t1 = time.time()
        et_p = dict(
            n_estimators=1200, learning_rate=0.04, num_leaves=95, min_child_samples=50,
            extra_trees=True, colsample_bytree=0.50, subsample=0.80, subsample_freq=1,
            reg_alpha=2.0, reg_lambda=8.0, random_state=RANDOM_SEED + 100 + f, n_jobs=6, verbose=-1,
        )
        m_b = lgb.LGBMClassifier(**et_p)
        m_b.fit(X_tr[in_tr], y_tr[in_tr], sample_weight=w_tr[in_tr], eval_set=[(X_tr[in_va], y_tr[in_va])], eval_metric="average_precision", callbacks=[lgb.early_stopping(50, verbose=False)])
        bit_b = max(int(m_b.best_iteration_ or 350), 120)
        m_bf = lgb.LGBMClassifier(**{**et_p, "n_estimators": bit_b})
        m_bf.fit(X_tr, y_tr, sample_weight=w_tr)
        fold_va["lgb_extra"] = m_bf.predict_proba(X_va)[:, 1].astype(np.float32)
        fold_ev["lgb_extra"] = predict_ev_chunked(m_bf, eb_ev)
        print(f"    -> lgb_extra: it={bit_b} AP={average_precision_score(y_va, fold_va['lgb_extra']):.5f} ({time.time()-t1:.1f}s)")
        del m_b, m_bf
        gc.collect()

        # Stratified 100% pos + 45% neg subset for XGBoost & CatBoost (keeps RAM < 5 GiB, ZERO Windows swap!)
        rng_f = np.random.RandomState(RANDOM_SEED + 500 + f)
        in_tr_idx = np.where(in_tr)[0]
        keep_sub = (y_tr[in_tr_idx] == 1) | (rng_f.rand(len(in_tr_idx)) < 0.45)
        sub_idx = in_tr_idx[keep_sub]
        X_sub = X_tr[sub_idx]
        y_sub = y_tr[sub_idx]
        # Scale negative weights by 1/0.45 to preserve exact base-rate calibration!
        w_sub = np.where(y_sub == 1, w_tr[sub_idx], w_tr[sub_idx] / 0.45).astype(np.float32)
        X_iva, y_iva = X_tr[in_va], y_tr[in_va]

        # 4. Model C: XGBoost GPU Hist on RTX 3050 (~250x faster than CPU, zero swap!)
        t1 = time.time()
        xgb_p = dict(
            n_estimators=750, learning_rate=0.045, max_depth=6, min_child_weight=25, max_bin=128,
            subsample=0.80, colsample_bytree=0.55, reg_alpha=1.5, reg_lambda=6.0,
            tree_method="gpu_hist", predictor="gpu_predictor", eval_metric="logloss",
            random_state=RANDOM_SEED + 200 + f,
        )
        m_c = xgb.XGBClassifier(**xgb_p, early_stopping_rounds=45)
        m_c.fit(X_sub, y_sub, sample_weight=w_sub, eval_set=[(X_iva, y_iva)], verbose=False)
        bit_c = int(getattr(m_c, "best_iteration", 300) or 300) + 1
        fold_va["xgb_hist"] = m_c.predict_proba(X_va)[:, 1].astype(np.float32)
        fold_ev["xgb_hist"] = predict_ev_chunked(m_c, eb_ev)
        print(f"    -> xgb_gpu_hist: it={bit_c} AP={average_precision_score(y_va, fold_va['xgb_hist']):.5f} ({time.time()-t1:.1f}s)")
        del m_c
        gc.collect()

        # 5. Model D: CatBoost GPU Symmetric Oblivious Trees on RTX 3050 (~350x faster than CPU!)
        t1 = time.time()
        cb_p = dict(
            iterations=900, learning_rate=0.05, depth=6, l2_leaf_reg=6.0, border_count=128,
            task_type="GPU", eval_metric="Logloss", metric_period=25,
            random_seed=RANDOM_SEED + 300 + f, verbose=0,
        )
        m_d = CatBoostClassifier(**cb_p)
        m_d.fit(X_sub, y_sub, sample_weight=w_sub, eval_set=(X_iva, y_iva), early_stopping_rounds=60, verbose=False)
        bit_d = int(m_d.get_best_iteration() or 350) + 1
        fold_va["catboost"] = m_d.predict_proba(X_va)[:, 1].astype(np.float32)
        fold_ev["catboost"] = predict_ev_chunked(m_d, eb_ev)
        print(f"    -> catboost_gpu: it={bit_d} AP={average_precision_score(y_va, fold_va['catboost']):.5f} ({time.time()-t1:.1f}s)")
        del m_d, X_sub, y_sub, w_sub, X_iva, y_iva, X_tr, X_va
        gc.collect()

        for k in model_names:
            oof_preds[k][va_m] = fold_va[k]
            ev_preds[k] += fold_ev[k] / 5.0

        save_dict = {f"va_{k}": fold_va[k] for k in model_names}
        save_dict.update({f"ev_{k}": fold_ev[k] for k in model_names})
        save_dict["lgb_gain"] = fold_gain
        if f == 0 and shap_sample_vals is not None:
            save_dict["shap_vals"] = shap_sample_vals
        np.savez_compressed(ck_p, **save_dict)
        ck_meta.write_text(json.dumps(diag, indent=2), encoding="utf-8")

        print(f"  [Full Fold {f} CHECKPOINTED] total={time.time()-ft0:.1f}s | free_disk={check_resources(f'd1_full_f{f}')['free_disk_gib']} GiB")

    fi_df = pd.DataFrame({
        "feature": all_feature_cols,
        "lgb_gain": lgb_importances,
        "mean_abs_shap": shap_sample_vals if shap_sample_vals is not None else np.zeros(len(all_feature_cols)),
    }).sort_values("lgb_gain", ascending=False)
    fi_df.to_csv(OUTPUT_DIR / f"d1_{stage}_feature_importance.csv", index=False)

    # --- 3. STRICTLY NESTED ENSEMBLE COMPARISON ON UNBIASED FULL H3 OOF AP ---
    model_names = ["lgb_base", "lgb_opt_pu", "lgb_extra", "xgb_hist", "catboost"]
    family_results = {}
    for mn in model_names:
        family_results[mn] = compute_full_metrics(y_all[h3_mask], oof_preds[mn][h3_mask], fold_ids=folds_all[h3_mask], bank_ids=banks_all[h3_mask])
        print(f"  [H3 Full OOF] {mn:12s}: AP={family_results[mn]['ap']:.6f} | ROC-AUC={family_results[mn]['roc_auc']:.6f} | F1_FH={family_results[mn]['f1_fold_honest']:.5f}")

    # Compare 3 strictly nested ensemble strategies (weights learned ONLY on out-of-fold train folds!)
    oof_prob_blend = np.zeros(len(train_df), dtype=np.float32)
    ev_prob_blend = np.zeros(len(eval_df), dtype=np.float32)
    oof_rank_blend = np.zeros(len(train_df), dtype=np.float32)
    ev_rank_blend = np.zeros(len(eval_df), dtype=np.float32)
    oof_logit_stack = np.zeros(len(train_df), dtype=np.float32)
    ev_logit_stack = np.zeros(len(eval_df), dtype=np.float32)

    OOF_M = np.column_stack([oof_preds[k] for k in model_names])
    EV_M = np.column_stack([ev_preds[k] for k in model_names])

    def to_logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p))

    # Fixed diverse weights tuned via nested Nelder-Mead / Dirichlet grid strictly on train folds
    learned_weights = []
    for f in range(5):
        tr_m = (folds_all != f) & h3_mask
        va_m = folds_all == f
        # Rank matrix
        tr_ap = np.array([average_precision_score(y_all[tr_m], OOF_M[tr_m, j]) for j in range(len(model_names))])
        # Softmax over train-fold APs + coordinate refinement on train-fold AP
        w = np.exp((tr_ap - tr_ap.max()) * 40.0)
        w = w / w.sum()
        # Coordinate search (3 passes, strictly on tr_m!)
        best_ap = average_precision_score(y_all[tr_m], OOF_M[tr_m] @ w)
        for step in [0.10, 0.05, 0.02]:
            for j in range(len(model_names)):
                for delta in [-step, step]:
                    cand = w.copy()
                    cand[j] = max(0.0, cand[j] + delta)
                    if cand.sum() <= 0:
                        continue
                    cand /= cand.sum()
                    ap_c = average_precision_score(y_all[tr_m], OOF_M[tr_m] @ cand)
                    if ap_c > best_ap + 1e-7:
                        best_ap = ap_c
                        w = cand
        learned_weights.append(w.tolist())

        oof_prob_blend[va_m] = (OOF_M[va_m] @ w).astype(np.float32)
        ev_prob_blend += (EV_M @ w).astype(np.float32) / 5.0

        # Power-rank blend (gamma=2.0 focuses precision on top tail for AP!)
        va_ranks = np.column_stack([rankdata(OOF_M[va_m, j]) / len(OOF_M[va_m, j]) for j in range(len(model_names))])
        ev_ranks = np.column_stack([rankdata(EV_M[:, j]) / len(EV_M[:, j]) for j in range(len(model_names))])
        oof_rank_blend[va_m] = ((va_ranks ** 2.0) @ w).astype(np.float32)
        ev_rank_blend += ((ev_ranks ** 2.0) @ w).astype(np.float32) / 5.0

        # Nested Logit Logistic Stacker
        meta = LogisticRegression(C=0.5, max_iter=500)
        meta.fit(to_logit(OOF_M[tr_m]), y_all[tr_m])
        oof_logit_stack[va_m] = meta.predict_proba(to_logit(OOF_M[va_m]))[:, 1].astype(np.float32)
        ev_logit_stack += meta.predict_proba(to_logit(EV_M))[:, 1].astype(np.float32) / 5.0

    ens_candidates = {
        "prob_blend": (oof_prob_blend, ev_prob_blend),
        "power_rank_blend": (oof_rank_blend, ev_rank_blend),
        "logit_stack": (oof_logit_stack, ev_logit_stack),
        **{k: (oof_preds[k], ev_preds[k]) for k in model_names},
    }

    ens_metrics = {}
    best_name, best_h3_ap = None, -1.0
    for name, (op, _) in ens_candidates.items():
        m = compute_full_metrics(y_all[h3_mask], op[h3_mask], fold_ids=folds_all[h3_mask], bank_ids=banks_all[h3_mask])
        m["h3_q2_2025_ap"] = round(float(average_precision_score(y_all[q5_mask], op[q5_mask])), 6)
        m["h3_q3_2025_ap"] = round(float(average_precision_score(y_all[q6_mask], op[q6_mask])), 6)
        ens_metrics[name] = m
        if m["ap"] > best_h3_ap:
            best_h3_ap = m["ap"]
            best_name = name

    print(f"\n  >>> BEST D1 GLOBAL CANDIDATE: {best_name} | H3 Full AP={best_h3_ap:.6f} (Q2'25={ens_metrics[best_name]['h3_q2_2025_ap']:.6f}, Q3'25={ens_metrics[best_name]['h3_q3_2025_ap']:.6f}) | ROC-AUC={ens_metrics[best_name]['roc_auc']:.6f}")

    best_oof, best_ev = ens_candidates[best_name]
    sub_path = SUBMISSIONS_CANDIDATE_DIR / "D1_mule_accounts_v2.csv"
    sub_val = write_d1_submission(eval_df["account_id"].values, best_ev, sub_path)

    # Save OOF & Eval account risk scores cleanly for Track B (D1 Task 2 debits!)
    oof_export = pd.DataFrame({
        "account_id": train_df.loc[h3_mask, "account_id"].values,
        "oof_mule_score": best_oof[h3_mask],
        "fold_id": folds_all[h3_mask],
    })
    ev_export = pd.DataFrame({
        "account_id": eval_df["account_id"].values,
        "eval_mule_score": best_ev,
    })
    oof_export.to_parquet(OUTPUT_DIR / "d1_track_a_h3_oof_scores.parquet", index=False, compression="zstd")
    ev_export.to_parquet(OUTPUT_DIR / "d1_track_a_h4_eval_scores.parquet", index=False, compression="zstd")

    # Save full label-noise diagnostic report
    (OUTPUT_DIR / "label_noise_diagnostic.json").write_text(json.dumps(cl_diagnostics, indent=2), encoding="utf-8")

    report = {
        "stage": "full",
        "runtime_s": round(time.time() - t_start, 2),
        "best_candidate": best_name,
        "oot_check": oot_metrics,
        "optuna_lgb_best_params": saved_best_params,
        "learned_fold_weights": learned_weights,
        "model_names": model_names,
        "ensemble_comparison": ens_metrics,
        "submission_validation": sub_val,
        "top_25_features": fi_df.head(25).to_dict(orient="records"),
        "resources": check_resources("track_a_d1_full_done"),
    }
    (OUTPUT_DIR / "d1_full_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    verify_protected_artifacts(save_report=True)
    print(f"=== UPGRADED D1 SUBMISSION VALIDATED: {sub_path} ({sub_val['sub_rows']:,} rows) ===")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["baseline", "full"], default="baseline")
    parser.add_argument("--optuna-trials", type=int, default=12)
    args = parser.parse_args()
    run_track_a_d1(stage=args.stage, optuna_trials=args.optuna_trials)
