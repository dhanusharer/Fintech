"""
Step 3 (~6.5m): Train 5-fold fixed XGBoost CPU `hist` (`xgb_hist_ap`) — restoring the true 3rd tree family!
Appends 8 MSME Top-3k FP-killer ratio features in memory onto the already-cached 331-feature X_H1..H4.npy
matrices (zero disk rebuild!) with origpu (0.15) + bank-cleared NEGATIVE hard-negative boost (1.35).
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

from src.fih26_engine.config import FEATURES_DIR, RANDOM_SEED
from src.fih26_engine.models.train_track_a_d1 import compute_fold_oof_eb_encodings

FE = FEATURES_DIR / "emergency_opt"
OUTD = Path("output/emergency_ap_optimisation")
OUTD.mkdir(parents=True, exist_ok=True)
EB_IN = ["sourced_by", "branch_id", "is_highrisk_open_channel"]


def compute_fp_killer_ratios(X_base: np.ndarray, col_idx: dict[str, int]) -> np.ndarray:
    pt = np.nan_to_num(X_base[:, col_idx["day_passthrough_cr_ratio_6m"]], nan=0.0)
    r1h = np.nan_to_num(X_base[:, col_idx["rapid_cr_dr_1h_6m"]], nan=0.0)
    cnt = np.nan_to_num(X_base[:, col_idx["txn_cnt_6m"]], nan=0.0)
    turn = np.nan_to_num(X_base[:, col_idx["turnover_6m"]], nan=0.0)
    ucr = np.nan_to_num(X_base[:, col_idx["d1_uniq_cp_cr_6m"]], nan=0.0)
    udr = np.nan_to_num(X_base[:, col_idx["d1_uniq_cp_dr_6m"]], nan=0.0)
    mdpt = np.nan_to_num(X_base[:, col_idx["max_day_passthrough_6m"]], nan=0.0)
    sym = np.nan_to_num(X_base[:, col_idx["cr_dr_symmetry_6m"]], nan=0.0)
    return np.column_stack([
        pt * (r1h / (cnt + 1.0)),
        pt / np.log1p(np.clip(cnt, 0, None) + 1.0),
        r1h / (np.clip(ucr, 0, None) + 1.0),
        pt / np.log1p(np.clip(ucr, 0, None) + 1.0),
        mdpt / (np.clip(turn, 0, None) + 1.0),
        pt * sym,
        np.log1p(np.clip(turn, 0, None) / (np.clip(cnt, 0, None) + 1.0)),
        (np.clip(ucr, 0, None) + np.clip(udr, 0, None)) / (np.clip(cnt, 0, None) + 1.0),
    ]).astype(np.float32)


def take_rows(Xs, offs, idx: np.ndarray) -> np.ndarray:
    out = np.empty((len(idx), Xs[0].shape[1]), dtype=np.float32)
    pos = 0
    for k, x in enumerate(Xs):
        sel = idx[(idx >= offs[k]) & (idx < offs[k + 1])] - offs[k]
        if len(sel):
            out[pos:pos + len(sel)] = x[sel]
            pos += len(sel)
    return out


def main(threads: int = 8):
    t0 = time.time()
    meta = pd.concat([pd.read_parquet(FE / f"meta_H{h}.parquet") for h in (1, 2, 3)], ignore_index=True)
    Xs = [np.load(FE / f"X_H{h}.npy", mmap_mode="r") for h in (1, 2, 3)]
    offs = np.cumsum([0] + [x.shape[0] for x in Xs])
    meta_ev = pd.read_parquet(FE / "meta_H4.parquet")
    X_ev = np.load(FE / "X_H4.npy", mmap_mode="r")
    fixed_col = np.load(FE / "H4_prior_cl_fixed.npy")
    names = json.loads((FE / "feature_names.json").read_text())
    base_cols = names["base_plus_new"]
    col_idx = {c: i for i, c in enumerate(base_cols)}
    j_prior = col_idx["xbnk_prior_half_cluster_mules"]

    # origpu (0.15 on is_pu_uncertain_neg) + 1.30 on bank-cleared NEGATIVE hard negatives (from pu_weight_H{h} == 1.25)
    ws_ref = np.concatenate([np.load(FE / f"pu_weight_H{h}.npy") for h in (1, 2, 3)])
    y = meta["y_target"].values.astype(np.int8)
    pu = meta["is_pu_uncertain_neg"].values.astype(np.int8)
    w_all = np.ones(len(meta), dtype=np.float32)
    w_all[(y == 0) & (pu == 1)] = 0.15
    w_all[(y == 0) & (pu == 0) & (ws_ref > 1.1)] = 1.30

    folds = meta["fold_id"].values.astype(np.int8)
    cl = meta["identity_cluster_id"].values.astype(np.int64)
    es_hold = ((cl * 2654435761) % 100) < 12
    h3_mask = meta["half_block"].values == 3
    n, n_ev = len(meta), len(meta_ev)

    oof = np.zeros(n, dtype=np.float32)
    ev_f = np.zeros(n_ev, dtype=np.float32)
    ck = OUTD / "ckpt_xgb_hist_ap"
    ck.mkdir(exist_ok=True)
    print(f"=== [xgb_hist_ap] START | n_train={n:,} | feats={len(base_cols)+8+3} ===", flush=True)

    for f in range(5):
        va_m = folds == f
        cp = ck / f"fold_{f}.npz"
        if cp.exists():
            z = np.load(cp)
            oof[va_m] = z["va"]
            ev_f += z["ev_f"] / 5.0
            print(f"  [xgb_hist_ap f{f}] loaded ckpt", flush=True)
            continue

        ft = time.time()
        tr_m = ~va_m
        eb_tr, eb_va, eb_ev, _ = compute_fold_oof_eb_encodings(
            meta.loc[tr_m, EB_IN + ["y_target"]], meta.loc[va_m, EB_IN], meta_ev[EB_IN]
        )
        tr_idx = np.flatnonzero(tr_m)
        fit_sel = ~es_hold[tr_idx]
        Xb_tr = take_rows(Xs, offs, tr_idx)
        X_tr = np.hstack([Xb_tr, compute_fp_killer_ratios(Xb_tr, col_idx), eb_tr])
        del Xb_tr
        gc.collect()

        y_tr, w_tr = y[tr_idx], w_all[tr_idx]
        # Stratified 100% pos + 55% neg + QuantileDMatrix -> <0.7 GiB RAM & 2x faster, exact calibration!
        rng_f = np.random.RandomState(RANDOM_SEED + 950 + f)
        fit_idx = np.flatnonzero(fit_sel)
        keep_sub = (y_tr[fit_idx] == 1) | (rng_f.rand(len(fit_idx)) < 0.55)
        sub_i = fit_idx[keep_sub]
        w_sub = np.where(y_tr[sub_i] == 1, w_tr[sub_i], w_tr[sub_i] / 0.55).astype(np.float32)
        dtr = xgb.QuantileDMatrix(X_tr[sub_i], label=y_tr[sub_i], weight=w_sub, max_bin=128)
        des = xgb.QuantileDMatrix(X_tr[~fit_sel], label=y_tr[~fit_sel], weight=w_tr[~fit_sel], ref=dtr, max_bin=128)
        del X_tr, w_sub
        gc.collect()

        xp = dict(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            max_depth=7,
            max_bin=128,
            eta=0.065,
            min_child_weight=25,
            subsample=0.80,
            colsample_bytree=0.42,
            reg_alpha=2.0,
            reg_lambda=8.0,
            max_delta_step=1.0,
            nthread=threads,
            seed=RANDOM_SEED + 900 + 19 * f,
        )
        bst = xgb.train(xp, dtr, num_boost_round=520, evals=[(des, "es")], early_stopping_rounds=40, verbose_eval=False)
        it = int(bst.best_iteration) + 1
        del dtr, des
        gc.collect()

        va_idx = np.flatnonzero(va_m)
        Xb_va = take_rows(Xs, offs, va_idx)
        X_va = np.hstack([Xb_va, compute_fp_killer_ratios(Xb_va, col_idx), eb_va])
        del Xb_va
        va_p = bst.predict(xgb.DMatrix(X_va), iteration_range=(0, it)).astype(np.float32)
        del X_va

        ef = np.empty(n_ev, dtype=np.float32)
        for s in range(0, n_ev, 300_000):
            e = min(s + 300_000, n_ev)
            Xb = np.asarray(X_ev[s:e], dtype=np.float32).copy()
            Xb[:, j_prior] = fixed_col[s:e]
            A = np.hstack([Xb, compute_fp_killer_ratios(Xb, col_idx), eb_ev[s:e]])
            ef[s:e] = bst.predict(xgb.DMatrix(A), iteration_range=(0, it))

        np.savez_compressed(cp, va=va_p, ev_f=ef, it=it)
        oof[va_m] = va_p
        ev_f += ef / 5.0
        h3v = va_m & h3_mask
        print(f"  [xgb_hist_ap f{f}] it={it:4d} | foldH3 AP={average_precision_score(y[h3v], oof[h3v]):.5f} | AUC={roc_auc_score(y[h3v], oof[h3v]):.5f} ({time.time()-ft:.1f}s)", flush=True)
        gc.collect()

    np.savez_compressed(
        OUTD / "preds_xgb_hist_ap.npz",
        oof=oof, ev_f=ev_f,
        account_id=meta["account_id"].values,
        ev_account_id=meta_ev["account_id"].values,
    )
    y3 = y[h3_mask]
    p3 = oof[h3_mask]
    c3 = (y3 == 1) | (pu[h3_mask] == 0)
    print(f"=== [xgb_hist_ap DONE] H3 FullAP={average_precision_score(y3, p3):.5f} | CleanAP={average_precision_score(y3[c3], p3[c3]):.5f} | CleanAUC={roc_auc_score(y3[c3], p3[c3]):.5f} ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
