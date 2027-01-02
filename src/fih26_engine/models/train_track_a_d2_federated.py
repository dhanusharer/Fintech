"""
src/fih26_engine/models/train_track_a_d2_federated.py
Track A Federated Single-Bank Mode (D2-A through D2-E):
  - Strictly enforces single-bank data isolation (zero xbnk_* features, zero cross-bank
    PAN/mobile/aadhaar/device graphs, zero cross-bank CSR propagation).
  - Uses each bank's own D1/D2 raw deltas + within-bank device/address/customer features
    + strictly within-bank fold-isolated Empirical-Bayes OOF sourcer/branch risk.
  - Emits and validates all 5 bank submissions (`native_acct_no,score`).
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from src.fih26_engine.config import (
    BANKS,
    OUTPUT_DIR,
    RANDOM_SEED,
    SUBMISSIONS_CANDIDATE_DIR,
    check_resources,
    ensure_dirs,
)
from src.fih26_engine.manifest_and_guards import audit_feature_columns, verify_protected_artifacts
from src.fih26_engine.models.train_track_a_d1 import (
    assemble_half_block_dataframe,
    compute_fold_oof_eb_encodings,
)
from src.fih26_engine.validate_submissions import validate_two_col_submission
from src.fih26_engine.validation import compute_full_metrics


def train_single_bank_d2(bank_id: str) -> Dict:
    bspec = BANKS[bank_id]
    mode = f"D2_{bspec.short_code}"
    t0 = time.time()
    print(f"\n=== FEDERATED {mode} ({bspec.name} | {bank_id}) ===")

    # Assemble strictly single-bank panels (H1+H2+H3 train -> H4 eval)
    neg_frac = 1.0 if bspec.d2_sub_rows < 160_000 else 0.35
    df_h1 = assemble_half_block_dataframe(1, include_advanced=True, mode=mode, neg_sample_frac=neg_frac, bank_filter=bank_id)
    df_h2 = assemble_half_block_dataframe(2, include_advanced=True, mode=mode, neg_sample_frac=neg_frac, bank_filter=bank_id)
    df_h3 = assemble_half_block_dataframe(3, include_advanced=True, mode=mode, neg_sample_frac=1.00, bank_filter=bank_id)
    train_df = pd.concat([df_h1, df_h2, df_h3], ignore_index=True)
    del df_h1, df_h2, df_h3
    gc.collect()

    eval_df = assemble_half_block_dataframe(4, include_advanced=True, mode=mode, neg_sample_frac=1.00, bank_filter=bank_id)

    meta_cols = {
        "account_id", "bank_id", "branch_id", "native_acct_no", "sourced_by",
        "identity_cluster_id", "fold_id", "mule_half_block", "mule_qtr_block",
        "is_pu_uncertain_neg", "half_block", "y_target",
    }
    base_cols = [c for c in train_df.columns if c not in meta_cols]
    # Hard compliance gate: must contain ZERO cross-bank (xbnk_*) or banned columns!
    audit_feature_columns(base_cols, mode=mode)

    y_all = train_df["y_target"].values.astype(np.int8)
    folds_all = train_df["fold_id"].values.astype(np.int8)
    h3_mask = train_df["half_block"].values == 3
    pu_all = train_df["is_pu_uncertain_neg"].values.astype(np.int8)

    X_base_tr = train_df[base_cols].to_numpy(dtype=np.float32, copy=True)
    X_base_ev = eval_df[base_cols].to_numpy(dtype=np.float32, copy=True)

    oof_m = {k: np.zeros(len(train_df), dtype=np.float32) for k in ("lgb", "xgb", "cb")}
    ev_m = {k: np.zeros(len(eval_df), dtype=np.float32) for k in ("lgb", "xgb", "cb")}

    for f in range(5):
        tr_m = folds_all != f
        va_m = folds_all == f
        eb_tr, eb_va, eb_ev, _ = compute_fold_oof_eb_encodings(
            train_df.loc[tr_m, ["sourced_by", "branch_id", "is_highrisk_open_channel", "y_target"]],
            train_df.loc[va_m, ["sourced_by", "branch_id", "is_highrisk_open_channel"]],
            eval_df[["sourced_by", "branch_id", "is_highrisk_open_channel"]],
        )
        X_tr = np.hstack([X_base_tr[tr_m], eb_tr])
        X_va = np.hstack([X_base_tr[va_m], eb_va])
        X_ev = np.hstack([X_base_ev, eb_ev])
        y_tr = y_all[tr_m]
        # Simple PU downweighting strictly inside outer train fold
        w_tr = np.where((y_tr == 0) & (pu_all[tr_m] == 1), 0.15, 1.0).astype(np.float32)

        in_va = folds_all[tr_m] == ((f + 1) % 5)
        in_tr = ~in_va

        # 1. LightGBM
        lgb_p = dict(
            n_estimators=1200, learning_rate=0.035, num_leaves=47 if len(train_df) < 200_000 else 63,
            min_child_samples=40, colsample_bytree=0.65, subsample=0.80, subsample_freq=1,
            reg_alpha=1.5, reg_lambda=6.0, random_state=RANDOM_SEED + f, n_jobs=6, verbose=-1,
        )
        m1 = lgb.LGBMClassifier(**lgb_p)
        m1.fit(X_tr[in_tr], y_tr[in_tr], sample_weight=w_tr[in_tr], eval_set=[(X_tr[in_va], y_tr[in_va])], eval_metric="average_precision", callbacks=[lgb.early_stopping(50, verbose=False)])
        bit1 = max(int(m1.best_iteration_ or 250), 80)
        m1f = lgb.LGBMClassifier(**{**lgb_p, "n_estimators": bit1})
        m1f.fit(X_tr, y_tr, sample_weight=w_tr)
        oof_m["lgb"][va_m] = m1f.predict_proba(X_va)[:, 1].astype(np.float32)
        ev_m["lgb"] += m1f.predict_proba(X_ev)[:, 1].astype(np.float32) / 5.0
        del m1, m1f

        # 2. XGBoost GPU Hist on RTX 3050
        xgb_p = dict(
            n_estimators=700, learning_rate=0.05, max_depth=6, min_child_weight=20, max_bin=128,
            subsample=0.80, colsample_bytree=0.55, reg_alpha=1.5, reg_lambda=6.0,
            tree_method="gpu_hist", predictor="gpu_predictor", eval_metric="logloss", random_state=RANDOM_SEED + 100 + f,
        )
        m2 = xgb.XGBClassifier(**xgb_p, early_stopping_rounds=45)
        m2.fit(X_tr[in_tr], y_tr[in_tr], sample_weight=w_tr[in_tr], eval_set=[(X_tr[in_va], y_tr[in_va])], verbose=False)
        oof_m["xgb"][va_m] = m2.predict_proba(X_va)[:, 1].astype(np.float32)
        ev_m["xgb"] += m2.predict_proba(X_ev)[:, 1].astype(np.float32) / 5.0
        del m2

        # 3. CatBoost GPU on RTX 3050
        cb_p = dict(
            iterations=850, learning_rate=0.055, depth=6, l2_leaf_reg=6.0, border_count=128,
            task_type="GPU", eval_metric="Logloss", metric_period=25, random_seed=RANDOM_SEED + 200 + f, verbose=0,
        )
        m3 = CatBoostClassifier(**cb_p)
        m3.fit(X_tr[in_tr], y_tr[in_tr], sample_weight=w_tr[in_tr], eval_set=(X_tr[in_va], y_tr[in_va]), early_stopping_rounds=50, verbose=False)
        oof_m["cb"][va_m] = m3.predict_proba(X_va)[:, 1].astype(np.float32)
        ev_m["cb"] += m3.predict_proba(X_ev)[:, 1].astype(np.float32) / 5.0
        del m3, X_tr, X_va, X_ev
        gc.collect()

    # Nested AP-weighted probability blend strictly inside outer folds
    oof_ens = np.zeros(len(train_df), dtype=np.float32)
    ev_ens = np.zeros(len(eval_df), dtype=np.float32)
    M_oof = np.column_stack([oof_m["lgb"], oof_m["xgb"], oof_m["cb"]])
    M_ev = np.column_stack([ev_m["lgb"], ev_m["xgb"], ev_m["cb"]])
    for f in range(5):
        tr_m = (folds_all != f) & h3_mask
        va_m = folds_all == f
        aps = np.array([average_precision_score(y_all[tr_m], M_oof[tr_m, j]) for j in range(3)])
        w = np.exp((aps - aps.max()) * 30.0)
        w /= w.sum()
        oof_ens[va_m] = (M_oof[va_m] @ w).astype(np.float32)
        ev_ens += (M_ev @ w).astype(np.float32) / 5.0

    cands = {"lgb": (oof_m["lgb"], ev_m["lgb"]), "xgb": (oof_m["xgb"], ev_m["xgb"]), "cb": (oof_m["cb"], ev_m["cb"]), "ens": (oof_ens, ev_ens)}
    best_k, best_ap = None, -1.0
    cand_metrics = {}
    for k, (op, _) in cands.items():
        mt = compute_full_metrics(y_all[h3_mask], op[h3_mask], fold_ids=folds_all[h3_mask])
        cand_metrics[k] = mt
        if mt["ap"] > best_ap:
            best_ap = mt["ap"]
            best_k = k

    # Emit & validate bank-specific submission (`native_acct_no,score`)
    smp_path = bspec.d2_root / "sample_submission_mule_accounts.csv"
    smp = pd.read_csv(smp_path, usecols=["native_acct_no"], dtype={"native_acct_no": str})
    sc_map = pd.Series(np.clip(cands[best_k][1].astype(np.float64), 0.0, 1.0), index=eval_df["native_acct_no"].astype(str).values)
    aligned = sc_map.reindex(smp["native_acct_no"].values)
    if aligned.isna().any():
        raise ValueError(f"{mode}: missing {int(aligned.isna().sum())} native_acct_no keys!")
    out_p = SUBMISSIONS_CANDIDATE_DIR / f"{bspec.short_code}_mule_accounts.csv"
    pd.DataFrame({"native_acct_no": smp["native_acct_no"].values, "score": np.round(aligned.values, 7)}).to_csv(out_p, index=False)
    val = validate_two_col_submission(out_p, smp_path, id_col="native_acct_no", score_col="score", check_order=True)
    if not val["passed"]:
        raise RuntimeError(f"{mode} VALIDATION FAILED: {val}")

    print(f"  >>> [{mode}] Best={best_k} | H3 AP={best_ap:.6f} | ROC-AUC={cand_metrics[best_k]['roc_auc']:.6f} | Validated {val['sub_rows']:,} rows ({time.time()-t0:.1f}s)")
    return {
        "mode": mode,
        "bank_id": bank_id,
        "bank_name": bspec.name,
        "n_features": len(base_cols) + 3,
        "best_model": best_k,
        "metrics": cand_metrics,
        "submission_validation": val,
        "runtime_s": round(time.time() - t0, 2),
    }


def run_all_federated_d2() -> Dict:
    ensure_dirs()
    verify_protected_artifacts(save_report=True)
    results = {}
    for bid in BANKS.keys():
        results[bid] = train_single_bank_d2(bid)
        check_resources(f"federated_{BANKS[bid].short_code}_done")
    (OUTPUT_DIR / "d2_federated_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank", type=str, default="ALL")
    args = parser.parse_args()
    if args.bank == "ALL":
        run_all_federated_d2()
    else:
        train_single_bank_d2(args.bank)
