"""
Step 2 (~7-8m total): Train 2 diverse 5-fold identity-grouped Quarterly Models (`q_cb_gpu` + `q_lgb_et`)
on the cached 3-month Quarterly Panel (Q1..Q6 train -> unbiased 100% full-population OOF on Q5 & Q6 ->
full 1,151,692-account eval on Q7 [Public 2025-Q4] and Q8 [Private 2026-Q1]).
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.fih26_engine.config import FEATURES_DIR, RANDOM_SEED
from src.fih26_engine.models.train_track_a_d1 import compute_fold_oof_eb_encodings

QDIR = FEATURES_DIR / "emergency_ap_quarterly"
OUTD = Path("output/emergency_ap_optimisation")
OUTD.mkdir(parents=True, exist_ok=True)
EB_IN = ["sourced_by", "branch_id", "is_highrisk_open_channel"]


def predict_mm(pred_fn, X_mm, eb: np.ndarray, active_cnt: np.ndarray, chunk: int = 300_000) -> np.ndarray:
    n = X_mm.shape[0]
    out = np.empty(n, dtype=np.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        A = np.hstack([np.asarray(X_mm[s:e], dtype=np.float32), eb[s:e]])
        out[s:e] = pred_fn(A)
    # Exact domain invariant from D1/TASKS.md: zero transactions in quarter Q => cannot be active mule in quarter Q!
    out = np.where(active_cnt > 0, out, 0.0).astype(np.float32)
    return out


def run_model(model: str, threads: int = 8):
    t0 = time.time()
    meta_tr = pd.read_parquet(QDIR / "meta_Q_train.parquet")
    X_tr_mm = np.load(QDIR / "X_Q_train.npy", mmap_mode="r")
    w_tr_all = np.load(QDIR / "w_Q_train.npy")
    fnames = json.loads((QDIR / "feature_names.json").read_text())["all"]

    full_meta = {q: pd.read_parquet(QDIR / f"meta_Q{q}_full.parquet") for q in (5, 6, 7, 8)}
    full_X = {q: np.load(QDIR / f"X_Q{q}_full.npy", mmap_mode="r") for q in (5, 6, 7, 8)}

    y_tr_all = meta_tr["y_target"].values.astype(np.int8)
    folds_tr = meta_tr["fold_id"].values.astype(np.int8)
    cl_tr = meta_tr["identity_cluster_id"].values.astype(np.int64)
    es_hold = ((cl_tr * 2654435761) % 100) < 12

    oof_q5 = np.zeros(len(full_meta[5]), dtype=np.float32)
    oof_q6 = np.zeros(len(full_meta[6]), dtype=np.float32)
    ev_q7 = np.zeros(len(full_meta[7]), dtype=np.float32)
    ev_q8 = np.zeros(len(full_meta[8]), dtype=np.float32)
    gain = np.zeros(len(fnames), dtype=np.float64)

    ck = OUTD / f"ckpt_{model}"
    ck.mkdir(exist_ok=True)
    print(f"=== [{model}] START | train={len(meta_tr):,} (pos={int(y_tr_all.sum()):,}) | feats={len(fnames)} ===", flush=True)

    for f in range(5):
        va5 = full_meta[5]["fold_id"].values == f
        va6 = full_meta[6]["fold_id"].values == f
        cp = ck / f"fold_{f}.npz"
        if cp.exists():
            z = np.load(cp)
            oof_q5[va5] = z["q5"]
            oof_q6[va6] = z["q6"]
            ev_q7 += z["q7"] / 5.0
            ev_q8 += z["q8"] / 5.0
            if "gain" in z.files:
                gain += z["gain"]
            print(f"  [{model} f{f}] loaded ckpt", flush=True)
            continue

        ft = time.time()
        tr_m = folds_tr != f
        tr_df_eb = meta_tr.loc[tr_m, EB_IN + ["y_target"]]
        eb_tr, eb_q5, eb_q7, _ = compute_fold_oof_eb_encodings(tr_df_eb, full_meta[5].loc[va5, EB_IN], full_meta[7][EB_IN])
        _, eb_q6, eb_q8, _ = compute_fold_oof_eb_encodings(tr_df_eb, full_meta[6].loc[va6, EB_IN], full_meta[8][EB_IN])

        tr_idx = np.flatnonzero(tr_m)
        fit_sel = ~es_hold[tr_idx]
        X_tr = np.hstack([np.asarray(X_tr_mm[tr_idx], dtype=np.float32), eb_tr])
        y_tr, w_tr = y_tr_all[tr_idx], w_tr_all[tr_idx]

        fold_gain = np.zeros(len(fnames), dtype=np.float64)
        if model == "q_cb_gpu":
            from catboost import CatBoostClassifier, Pool
            ptr = Pool(X_tr[fit_sel], y_tr[fit_sel], weight=w_tr[fit_sel])
            pes = Pool(X_tr[~fit_sel], y_tr[~fit_sel], weight=w_tr[~fit_sel])
            del X_tr
            gc.collect()
            cb = CatBoostClassifier(
                iterations=1500, learning_rate=0.055, depth=7, l2_leaf_reg=10.0,
                border_count=128, task_type="GPU", eval_metric="Logloss", metric_period=40,
                random_seed=RANDOM_SEED + 700 + 19 * f, verbose=0,
            )
            cb.fit(ptr, eval_set=pes, early_stopping_rounds=90, verbose=False)
            it = int(cb.get_best_iteration() or 300) + 1
            pred_fn = lambda A: cb.predict_proba(A)[:, 1]
            fold_gain = np.asarray(cb.get_feature_importance(), dtype=np.float64)
            del ptr, pes
        elif model == "q_lgb_et":
            import lightgbm as lgb
            p = dict(
                objective="binary", metric="binary_logloss", max_bin=127, subsample_for_bin=100_000,
                learning_rate=0.05, num_leaves=127, min_data_in_leaf=30, extra_trees=True,
                feature_fraction=0.38, bagging_fraction=0.80, bagging_freq=1,
                lambda_l1=2.5, lambda_l2=10.0, num_threads=threads, verbose=-1,
                seed=RANDOM_SEED + 800 + 19 * f, feature_pre_filter=False,
            )
            dtr = lgb.Dataset(X_tr[fit_sel], y_tr[fit_sel], weight=w_tr[fit_sel], free_raw_data=True)
            des = lgb.Dataset(X_tr[~fit_sel], y_tr[~fit_sel], weight=w_tr[~fit_sel], reference=dtr, free_raw_data=True)
            del X_tr
            gc.collect()
            bst = lgb.train(p, dtr, num_boost_round=750, valid_sets=[des], callbacks=[lgb.early_stopping(50, verbose=False)])
            it = int(bst.best_iteration or bst.current_iteration())
            pred_fn = lambda A: bst.predict(A, num_iteration=it)
            fold_gain = bst.feature_importance("gain", iteration=it).astype(np.float64)
            del dtr, des
        else:
            raise ValueError(model)
        gc.collect()

        # Predict outer val fold on FULL Q5 & FULL Q6, plus FULL Q7 & FULL Q8
        X5_va = np.hstack([np.asarray(full_X[5][va5], dtype=np.float32), eb_q5])
        p5 = np.where(full_meta[5].loc[va5, "q_active_txn_cnt"].values > 0, pred_fn(X5_va), 0.0).astype(np.float32)
        del X5_va
        X6_va = np.hstack([np.asarray(full_X[6][va6], dtype=np.float32), eb_q6])
        p6 = np.where(full_meta[6].loc[va6, "q_active_txn_cnt"].values > 0, pred_fn(X6_va), 0.0).astype(np.float32)
        del X6_va
        p7 = predict_mm(pred_fn, full_X[7], eb_q7, full_meta[7]["q_active_txn_cnt"].values)
        p8 = predict_mm(pred_fn, full_X[8], eb_q8, full_meta[8]["q_active_txn_cnt"].values)

        np.savez_compressed(cp, q5=p5, q6=p6, q7=p7, q8=p8, it=it, gain=fold_gain)
        oof_q5[va5] = p5
        oof_q6[va6] = p6
        ev_q7 += p7 / 5.0
        ev_q8 += p8 / 5.0
        gain += fold_gain

        y5v = full_meta[5].loc[va5, "y_target"].values
        y6v = full_meta[6].loc[va6, "y_target"].values
        print(f"  [{model} f{f}] it={it:4d} | Q5_AP={average_precision_score(y5v, p5):.5f} | Q6_AP={average_precision_score(y6v, p6):.5f} ({time.time()-ft:.1f}s)", flush=True)
        gc.collect()

    np.savez_compressed(
        OUTD / f"preds_{model}.npz",
        oof_q5=oof_q5, id_q5=full_meta[5]["account_id"].values,
        oof_q6=oof_q6, id_q6=full_meta[6]["account_id"].values,
        ev_q7=ev_q7, id_q7=full_meta[7]["account_id"].values,
        ev_q8=ev_q8, id_q8=full_meta[8]["account_id"].values,
    )
    pd.DataFrame({"feature": fnames, "gain": gain / 5.0}).sort_values("gain", ascending=False).to_csv(
        OUTD / f"importance_{model}.csv", index=False
    )

    y5 = full_meta[5]["y_target"].values
    c5 = (y5 == 1) | (full_meta[5]["is_pu_uncertain_neg"].values == 0)
    y6 = full_meta[6]["y_target"].values
    c6 = (y6 == 1) | (full_meta[6]["is_pu_uncertain_neg"].values == 0)
    print(
        f"=== [{model} DONE] Q5 FullAP={average_precision_score(y5, oof_q5):.5f} CleanAP={average_precision_score(y5[c5], oof_q5[c5]):.5f} CleanAUC={roc_auc_score(y5[c5], oof_q5[c5]):.5f} | "
        f"Q6 FullAP={average_precision_score(y6, oof_q6):.5f} CleanAP={average_precision_score(y6[c6], oof_q6[c6]):.5f} CleanAUC={roc_auc_score(y6[c6], oof_q6[c6]):.5f} ({time.time()-t0:.1f}s) ===",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["q_cb_gpu", "q_lgb_et"])
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    run_model(args.model, args.threads)
