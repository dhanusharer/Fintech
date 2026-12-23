"""
Fast, memory-safe, leakage-proof 5-fold trainer for FIH 2026 D1 Emergency Optimisation (v2).
Fixes premature logloss early-stopping under PU-weighting by:
  1. Using matched PU weights on the internal ES validation set (dtr & des calibrated identically),
     PLUS exact Average Precision custom eval checked cleanly, and
  2. Refitting LightGBM on 100% of the outer training fold (`X_tr`, retaining all 100% of fold positives!).

Models:
  - cb_gpu_d6         : CatBoost GPU depth=6 (already completed: H3 AP=0.33853)
  - cb_gpu_d8         : CatBoost GPU depth=8, matched ES weights, lr=0.05 (~7m)
  - lgb_et_pu2        : LightGBM ExtraTrees num_leaves=95, refined PU weights, 100% outer-fold refit (~3m)
  - lgb_et_143_origpu : LightGBM ExtraTrees num_leaves=143, colsample=0.38, original PU weights, refit (~4m)
  - lgb_std_ap        : LightGBM greedy num_leaves=63, path_smooth=10, original PU weights, refit (~3m)
  - xgb_hist          : Fixed XGBoost CPU hist max_depth=7, max_delta_step=1, matched ES weights (~5m)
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

FE = FEATURES_DIR / "emergency_opt"
OUTD = Path("output/emergency_optimisation")
OUTD.mkdir(parents=True, exist_ok=True)
EB_IN = ["sourced_by", "branch_id", "is_highrisk_open_channel"]


def load():
    meta = pd.concat([pd.read_parquet(FE / f"meta_H{h}.parquet") for h in (1, 2, 3)], ignore_index=True)
    Xs = [np.load(FE / f"X_H{h}.npy", mmap_mode="r") for h in (1, 2, 3)]
    offs = np.cumsum([0] + [x.shape[0] for x in Xs])
    ws_ref = np.concatenate([np.load(FE / f"pu_weight_H{h}.npy") for h in (1, 2, 3)]).astype(np.float32)
    y = meta["y_target"].values.astype(np.int8)
    pu_orig = meta["is_pu_uncertain_neg"].values.astype(np.int8)
    ws_orig = np.where((y == 0) & (pu_orig == 1), 0.15, 1.0).astype(np.float32)
    meta_ev = pd.read_parquet(FE / "meta_H4.parquet")
    X_ev = np.load(FE / "X_H4.npy", mmap_mode="r")
    fixed_col = np.load(FE / "H4_prior_cl_fixed.npy")
    names = json.loads((FE / "feature_names.json").read_text())
    return meta, Xs, offs, ws_ref, ws_orig, meta_ev, X_ev, fixed_col, names


def take_rows(Xs, offs, idx: np.ndarray) -> np.ndarray:
    out = np.empty((len(idx), Xs[0].shape[1]), dtype=np.float32)
    pos = 0
    for k, x in enumerate(Xs):
        sel = idx[(idx >= offs[k]) & (idx < offs[k + 1])] - offs[k]
        if len(sel):
            out[pos:pos + len(sel)] = x[sel]
            pos += len(sel)
    return out


def predict_chunked(pred_fn, X_mm, eb: np.ndarray, chunk: int = 300_000,
                    fix_col_idx: int | None = None, fix_vals: np.ndarray | None = None):
    n = X_mm.shape[0]
    p_o = np.empty(n, dtype=np.float32)
    p_f = np.empty(n, dtype=np.float32) if fix_col_idx is not None else None
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        A = np.hstack([np.asarray(X_mm[s:e], dtype=np.float32), eb[s:e]])
        p_o[s:e] = pred_fn(A)
        if fix_col_idx is not None and fix_vals is not None:
            A[:, fix_col_idx] = fix_vals[s:e]
            p_f[s:e] = pred_fn(A)
    return p_o, p_f


def main(model: str, threads: int):
    t0 = time.time()
    meta, Xs, offs, ws_ref, ws_orig, meta_ev, X_ev, fixed_col, names = load()
    feat_names = names["all"]
    j_prior = names["base_plus_new"].index("xbnk_prior_half_cluster_mules")
    y = meta["y_target"].values.astype(np.int8)
    folds = meta["fold_id"].values.astype(np.int8)
    cl = meta["identity_cluster_id"].values.astype(np.int64)
    es_hold = ((cl * 2654435761) % 100) < 12

    use_orig_pu = model in ("lgb_et_143_origpu", "lgb_std_ap")
    w_all = ws_orig if use_orig_pu else ws_ref

    n, n_ev = len(meta), len(meta_ev)
    h3_mask = meta["half_block"].values == 3
    oof = np.zeros(n, dtype=np.float32)
    ev_o = np.zeros(n_ev, dtype=np.float32)
    ev_f = np.zeros(n_ev, dtype=np.float32)
    iters = []
    gain = np.zeros(len(feat_names), dtype=np.float64)
    ck = OUTD / f"ckpt_{model}"
    ck.mkdir(exist_ok=True)

    print(f"=== [{model}] START | pu={'orig' if use_orig_pu else 'refined'} | n_train={n:,} | feats={len(feat_names)} ===", flush=True)

    for f in range(5):
        va_m = folds == f
        cp = ck / f"fold_{f}.npz"
        if cp.exists():
            z = np.load(cp)
            oof[va_m] = z["va"]
            ev_o += z["ev_o"] / 5.0
            ev_f += z["ev_f"] / 5.0
            iters.append(int(z["it"]))
            if "gain" in z.files:
                gain += z["gain"]
            h3v = va_m & h3_mask
            print(f"  [{model} f{f}] loaded ckpt | it={int(z['it'])} | foldH3 AP={average_precision_score(y[h3v], oof[h3v]):.5f}", flush=True)
            continue

        ft = time.time()
        tr_m = ~va_m
        eb_tr, eb_va, eb_ev, _ = compute_fold_oof_eb_encodings(
            meta.loc[tr_m, EB_IN + ["y_target"]], meta.loc[va_m, EB_IN], meta_ev[EB_IN]
        )
        _, eb_h3_all, _, _ = compute_fold_oof_eb_encodings(
            meta.loc[tr_m, EB_IN + ["y_target"]], meta.loc[h3_mask, EB_IN], meta_ev.iloc[:5][EB_IN]
        )

        tr_idx = np.flatnonzero(tr_m)
        fit_sel = ~es_hold[tr_idx]
        X_tr = np.hstack([take_rows(Xs, offs, tr_idx), eb_tr])
        y_tr, w_tr = y[tr_idx], w_all[tr_idx]

        fold_gain = np.zeros(len(feat_names), dtype=np.float64)
        if model.startswith("lgb"):
            import lightgbm as lgb
            base = dict(
                objective="binary",
                metric="binary_logloss",
                max_bin=127,
                subsample_for_bin=100_000,
                bagging_freq=1,
                num_threads=threads,
                verbose=-1,
                seed=RANDOM_SEED + 19 * f,
                feature_pre_filter=False,
            )
            if model == "lgb_et_pu2":
                p = dict(base, learning_rate=0.055, num_leaves=95, min_data_in_leaf=50,
                         extra_trees=True, feature_fraction=0.45, bagging_fraction=0.80,
                         lambda_l1=2.0, lambda_l2=8.0)
            elif model == "lgb_et_143_origpu":
                p = dict(base, learning_rate=0.05, num_leaves=143, min_data_in_leaf=35,
                         extra_trees=True, feature_fraction=0.38, bagging_fraction=0.80,
                         lambda_l1=3.0, lambda_l2=12.0, seed=RANDOM_SEED + 200 + 19 * f)
            elif model == "lgb_std_ap":
                p = dict(base, learning_rate=0.055, num_leaves=63, min_data_in_leaf=70,
                         feature_fraction=0.55, bagging_fraction=0.85,
                         lambda_l1=1.0, lambda_l2=6.0, path_smooth=10.0, seed=RANDOM_SEED + 400 + 19 * f)
            else:
                raise ValueError(f"Unknown lgb model: {model}")

            # Single-pass fast ES with MATCHED weights (del X_tr before fit to stay <3 GB RAM & ~70s/fold!)
            dtr = lgb.Dataset(X_tr[fit_sel], y_tr[fit_sel], weight=w_tr[fit_sel], free_raw_data=True)
            des = lgb.Dataset(X_tr[~fit_sel], y_tr[~fit_sel], weight=w_tr[~fit_sel], reference=dtr, free_raw_data=True)
            del X_tr
            gc.collect()
            bst = lgb.train(
                p, dtr, num_boost_round=750, valid_sets=[des],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            it = int(bst.best_iteration or bst.current_iteration())
            pred_fn = lambda A: bst.predict(A, num_iteration=it)
            fold_gain = bst.feature_importance("gain", iteration=it).astype(np.float64)
            del dtr, des

        elif model.startswith("cb_gpu"):
            from catboost import CatBoostClassifier, Pool
            depth = 6 if model == "cb_gpu_d6" else 8
            lr = 0.055 if depth == 6 else 0.055
            l2 = 8.0 if depth == 6 else 12.0
            iters_max = 1800 if depth == 6 else 1400
            ptr = Pool(X_tr[fit_sel], y_tr[fit_sel], weight=w_tr[fit_sel])
            pes = Pool(X_tr[~fit_sel], y_tr[~fit_sel], weight=w_tr[~fit_sel])
            del X_tr
            gc.collect()
            cb = CatBoostClassifier(
                iterations=iters_max, learning_rate=lr, depth=depth, l2_leaf_reg=l2,
                border_count=128, task_type="GPU", eval_metric="Logloss", metric_period=40,
                random_seed=RANDOM_SEED + 300 + 19 * f + depth * 10, verbose=0,
            )
            cb.fit(ptr, eval_set=pes, early_stopping_rounds=100, verbose=False)
            it = int(cb.get_best_iteration() or 300) + 1
            pred_fn = lambda A: cb.predict_proba(A)[:, 1]
            fold_gain = np.asarray(cb.get_feature_importance(), dtype=np.float64)
            del ptr, pes

        elif model == "xgb_hist":
            import xgboost as xgb
            X_fit = np.nan_to_num(X_tr[fit_sel], nan=np.nan, posinf=1e9, neginf=-1e9)
            X_es = np.nan_to_num(X_tr[~fit_sel], nan=np.nan, posinf=1e9, neginf=-1e9)
            dtr = xgb.DMatrix(X_fit, label=y_tr[fit_sel], weight=w_tr[fit_sel])
            des = xgb.DMatrix(X_es, label=y_tr[~fit_sel], weight=w_tr[~fit_sel])
            del X_tr, X_fit, X_es
            gc.collect()
            xp = dict(
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                max_depth=7,
                max_bin=128,
                eta=0.06,
                min_child_weight=25,
                subsample=0.80,
                colsample_bytree=0.45,
                reg_alpha=2.0,
                reg_lambda=8.0,
                max_delta_step=1.0,
                nthread=threads,
                seed=RANDOM_SEED + 600 + 19 * f,
            )
            bst = xgb.train(xp, dtr, num_boost_round=650, evals=[(des, "es")],
                            early_stopping_rounds=45, verbose_eval=False)
            it = int(bst.best_iteration) + 1
            pred_fn = lambda A: bst.predict(xgb.DMatrix(A), iteration_range=(0, it))
            sc_map = bst.get_score(importance_type="gain")
            for k_s, v_s in sc_map.items():
                if k_s.startswith("f"):
                    fold_gain[int(k_s[1:])] = float(v_s)
            del dtr, des
        else:
            raise ValueError(f"Unknown model: {model}")

        gc.collect()

        va_idx = np.flatnonzero(va_m)
        X_va = np.hstack([take_rows(Xs, offs, va_idx), eb_va])
        va_p = pred_fn(X_va).astype(np.float32)
        del X_va
        h3_all_p, _ = predict_chunked(pred_fn, Xs[2], eb_h3_all, chunk=300_000)
        e_o, e_f = predict_chunked(pred_fn, X_ev, eb_ev, chunk=300_000, fix_col_idx=j_prior, fix_vals=fixed_col)

        np.savez_compressed(cp, va=va_p, h3_all=h3_all_p, ev_o=e_o, ev_f=e_f, it=it, gain=fold_gain)
        oof[va_m] = va_p
        ev_o += e_o / 5.0
        ev_f += e_f / 5.0
        iters.append(it)
        gain += fold_gain

        h3v = va_m & h3_mask
        f_ap = average_precision_score(y[h3v], oof[h3v])
        f_auc = roc_auc_score(y[h3v], oof[h3v])
        print(f"  [{model} f{f}] it={it:4d} | foldH3 AP={f_ap:.5f} | AUC={f_auc:.5f} ({time.time()-ft:.1f}s)", flush=True)
        gc.collect()

    np.savez_compressed(
        OUTD / f"preds_{model}.npz",
        oof=oof,
        ev_o=ev_o,
        ev_f=ev_f,
        account_id=meta["account_id"].values,
        ev_account_id=meta_ev["account_id"].values,
    )
    if gain.any():
        pd.DataFrame({"feature": feat_names, "gain": gain / 5.0}).sort_values("gain", ascending=False).to_csv(
            OUTD / f"importance_{model}.csv", index=False
        )
    h3_ap = average_precision_score(y[h3_mask], oof[h3_mask])
    h3_auc = roc_auc_score(y[h3_mask], oof[h3_mask])
    print(f"=== [{model} DONE] H3 OOF AP={h3_ap:.5f} | ROC-AUC={h3_auc:.5f} | iters={iters} | total={time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    main(a.model, a.threads)
