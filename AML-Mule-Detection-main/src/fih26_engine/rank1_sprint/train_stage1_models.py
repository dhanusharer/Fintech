"""
Phase 4: Train 7 Diverse 5-Fold Identity-Cluster-Isolated Stage-1 Models on the Clean Zero-H-Leak Panel:
  1. s1_lgb_et_v3        : LightGBM ExtraTrees (num_leaves=127, exact AP ES, fold-isolated Cleanlab weights)
  2. s1_lgb_greedy_v3    : LightGBM Greedy (num_leaves=63, path_smooth=12, exact AP ES, clean weights)
  3. s1_cb_gpu_d7_v3     : CatBoost GPU Depth-7 Oblivious (clean weights)
  4. s1_cb_gpu_rank_v3   : CatBoost GPU Depth-6 QuerySoftMax Ranking Loss (grouped by bank x qtr!)
  5. s1_xgb_gpu_v3       : XGBoost gpu_hist Depth-7 (exact aucpr ES, clean weights)
  6. s1_pure_behav_v3    : LightGBM ExtraTrees ZERO prior-label-history (pure current-quarter behavioral+graph)
  7. s1_bank_specialists : Dedicated Meridian Bank (BNK_39NSYXAQ6V) & Small-Bank (Unnati+Deccan) Specialist Models

All inference streams chunk-by-chunk from zstd Parquet via PyArrow (<3.5 GB RAM peak), with per-fold checkpoints.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from src.fih26_engine.config import FEATURES_DIR, RANDOM_SEED
from src.fih26_engine.models.train_track_a_d1 import compute_fold_oof_eb_encodings

PANEL = FEATURES_DIR / "rank1_sprint" / "panel"
OUTD = Path("output/fih26_rank1_sprint")
OUTD.mkdir(parents=True, exist_ok=True)
EB_IN = ["sourced_by", "branch_id", "is_highrisk_open_channel"]


def make_fast_ap_feval(eval_every: int = 20):
    state = {"step": 0, "last_ap": 0.0}

    def feval(preds, dataset):
        state["step"] += 1
        if state["step"] == 1 or state["step"] % eval_every == 0:
            y_true = dataset.get_label()
            state["last_ap"] = float(average_precision_score(y_true, preds))
        return "exact_ap", state["last_ap"], True

    return feval


def stream_predict_parquet(
    pq_path: Path,
    feat_cols: list[str],
    pred_fn,
    eb: np.ndarray | None,
    row_mask: np.ndarray | None = None,
    batch_size: int = 220_000,
) -> np.ndarray:
    """Stream predictions from a zstd Parquet file in low-RAM batches."""
    pf = pq.ParquetFile(pq_path)
    cols = ["q_active_txn_cnt"] + feat_cols
    total = pf.metadata.num_rows
    out_size = int(row_mask.sum()) if row_mask is not None else total
    out = np.zeros(out_size, dtype=np.float32)

    src_pos = 0
    dst_pos = 0
    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        bdf = batch.to_pandas()
        n_b = len(bdf)
        if row_mask is not None:
            m = row_mask[src_pos:src_pos + n_b]
            src_pos += n_b
            if not m.any():
                continue
            bdf = bdf.loc[m]
            n_sel = len(bdf)
            eb_chunk = eb[dst_pos:dst_pos + n_sel] if eb is not None else None
        else:
            src_pos += n_b
            n_sel = n_b
            eb_chunk = eb[dst_pos:dst_pos + n_sel] if eb is not None else None

        act = bdf["q_active_txn_cnt"].values
        X = bdf[feat_cols].to_numpy(dtype=np.float32, copy=False)
        if eb_chunk is not None and eb_chunk.shape[1] > 0:
            X = np.hstack([X, eb_chunk])
        preds = np.asarray(pred_fn(X), dtype=np.float32)
        out[dst_pos:dst_pos + n_sel] = np.where(act > 0, preds, 0.0)
        dst_pos += n_sel
        del bdf, X, preds
    return out


def log_per_bank_ap(tag: str, meta5: pd.DataFrame, p5: np.ndarray, meta6: pd.DataFrame, p6: np.ndarray) -> dict:
    y5 = meta5["y_target"].values.astype(int)
    c5 = (y5 == 1) | ((meta5["is_pu_uncertain_neg"].values == 0) & (meta5["mule_qtr_block"].values != 6))
    y6 = meta6["y_target"].values.astype(int)
    c6 = (y6 == 1) | ((meta6["is_pu_uncertain_neg"].values == 0) & (meta6["mule_qtr_block"].values != 5))
    # Also unfiltered clean (opposite-quarter mules INCLUDED as 0 — true Public/Private mirror!)
    u5 = (y5 == 1) | (meta5["is_pu_uncertain_neg"].values == 0)
    u6 = (y6 == 1) | (meta6["is_pu_uncertain_neg"].values == 0)

    res = {
        "model": tag,
        "Q5_CleanAP": round(float(average_precision_score(y5[c5], p5[c5])), 5),
        "Q5_UnfiltAP": round(float(average_precision_score(y5[u5], p5[u5])), 5),
        "Q5_AUC": round(float(roc_auc_score(y5[c5], p5[c5])), 5),
        "Q6_CleanAP": round(float(average_precision_score(y6[c6], p6[c6])), 5),
        "Q6_UnfiltAP": round(float(average_precision_score(y6[u6], p6[u6])), 5),
        "Q6_AUC": round(float(roc_auc_score(y6[c6], p6[c6])), 5),
        "per_bank": {},
    }
    print(
        f"=== [{tag} DONE] Q5 CleanAP={res['Q5_CleanAP']:.5f} (Unfilt={res['Q5_UnfiltAP']:.5f}, AUC={res['Q5_AUC']:.5f}) | "
        f"Q6 CleanAP={res['Q6_CleanAP']:.5f} (Unfilt={res['Q6_UnfiltAP']:.5f}, AUC={res['Q6_AUC']:.5f}) ===",
        flush=True,
    )
    b5 = meta5["bank_id"].values
    b6 = meta6["bank_id"].values
    for bk in sorted(np.unique(b5)):
        m5 = c5 & (b5 == bk)
        m6 = c6 & (b6 == bk)
        a5 = float(average_precision_score(y5[m5], p5[m5])) if y5[m5].sum() > 0 else 0.0
        a6 = float(average_precision_score(y6[m6], p6[m6])) if y6[m6].sum() > 0 else 0.0
        res["per_bank"][bk] = {"Q5_AP": round(a5, 4), "Q6_AP": round(a6, 4)}
        print(f"    {bk}: Q5_CleanAP={a5:.4f} | Q6_CleanAP={a6:.4f}", flush=True)
    return res


def run_global_model(
    model: str,
    train_df: pd.DataFrame,
    feat_cols: list[str],
    eval_metas: dict[int, pd.DataFrame],
    threads: int = 8,
) -> dict:
    t0 = time.time()
    out_npz = OUTD / f"preds_{model}.npz"
    if out_npz.exists():
        z = np.load(out_npz, allow_pickle=True)
        print(f"=== [{model}] ALREADY FINISHED — loaded cached predictions ===", flush=True)
        return log_per_bank_ap(model, eval_metas[5], z["oof_q5"], eval_metas[6], z["oof_q6"])

    eb_names = ["oof_sourced_by_eb_risk", "oof_branch_eb_risk", "oof_sourced_by_x_channel"]
    include_eb = model != "s1_pure_behav_v3"
    fnames = feat_cols + (eb_names if include_eb else [])

    y_all = train_df["y_target"].values.astype(np.int8)
    folds_tr = train_df["fold_id"].values.astype(np.int8)
    cl_tr = train_df["identity_cluster_id"].values.astype(np.int64)
    es_hold = ((cl_tr * 2654435761) % 100) < 12

    oof_q5 = np.zeros(len(eval_metas[5]), dtype=np.float32)
    oof_q6 = np.zeros(len(eval_metas[6]), dtype=np.float32)
    ev_q7 = np.zeros(len(eval_metas[7]), dtype=np.float32)
    ev_q8 = np.zeros(len(eval_metas[8]), dtype=np.float32)
    fold_gains = []

    ck = OUTD / f"ckpt_{model}"
    ck.mkdir(exist_ok=True)
    print(f"=== [{model}] START | train={len(train_df):,} (pos={int(y_all.sum()):,}) | feats={len(fnames)} ===", flush=True)

    for f in range(5):
        va5 = eval_metas[5]["fold_id"].values == f
        va6 = eval_metas[6]["fold_id"].values == f
        cp = ck / f"fold_{f}.npz"
        if cp.exists():
            z = np.load(cp)
            oof_q5[va5] = z["q5"]
            oof_q6[va6] = z["q6"]
            ev_q7 += z["q7"] / 5.0
            ev_q8 += z["q8"] / 5.0
            if "gain" in z.files:
                fold_gains.append(z["gain"])
            print(f"  [{model} f{f}] loaded ckpt", flush=True)
            continue

        ft = time.time()
        tr_m = folds_tr != f
        tr_idx = np.flatnonzero(tr_m)
        w_tr = np.load(PANEL / f"w_clean_fold{f}.npy")
        assert len(w_tr) == len(tr_idx), f"Weight length mismatch: {len(w_tr)} vs {len(tr_idx)}"

        if include_eb:
            tr_df_eb = train_df.iloc[tr_idx][EB_IN + ["y_target"]]
            eb_tr, eb_q5, eb_q7, _ = compute_fold_oof_eb_encodings(tr_df_eb, eval_metas[5].loc[va5, EB_IN], eval_metas[7][EB_IN])
            _, eb_q6, eb_q8, _ = compute_fold_oof_eb_encodings(tr_df_eb, eval_metas[6].loc[va6, EB_IN], eval_metas[8][EB_IN])
        else:
            eb_tr = eb_q5 = eb_q6 = eb_q7 = eb_q8 = None

        fit_sel = ~es_hold[tr_idx]
        X_tr = train_df.iloc[tr_idx][feat_cols].to_numpy(dtype=np.float32, copy=True)
        if include_eb:
            X_tr = np.hstack([X_tr, eb_tr])
        y_tr = y_all[tr_idx]
        fold_gain = np.zeros(len(fnames), dtype=np.float64)

        if model == "s1_cb_gpu_d7_v3":
            from catboost import CatBoostClassifier, Pool
            ptr = Pool(X_tr[fit_sel], y_tr[fit_sel], weight=w_tr[fit_sel])
            pes = Pool(X_tr[~fit_sel], y_tr[~fit_sel], weight=w_tr[~fit_sel])
            del X_tr
            gc.collect()
            cb = CatBoostClassifier(
                iterations=2100, learning_rate=0.048, depth=7, l2_leaf_reg=10.0,
                border_count=128, task_type="GPU", eval_metric="Logloss", metric_period=40,
                random_seed=RANDOM_SEED + 2100 + 29 * f, verbose=0,
            )
            cb.fit(ptr, eval_set=pes, early_stopping_rounds=110, verbose=False)
            it = int(cb.get_best_iteration() or 400) + 1
            pred_fn = lambda M: cb.predict_proba(M)[:, 1]
            fold_gain = np.asarray(cb.get_feature_importance(), dtype=np.float64)
            del ptr, pes

        elif model == "s1_cb_gpu_rank_v3":
            from catboost import CatBoostRanker, Pool
            # Group by (bank_id, qtr_id) — sort contiguously as required by CatBoostRanker!
            bk_tr = train_df.iloc[tr_idx]["bank_id"].astype("category").cat.codes.values.astype(np.int32)
            qt_tr = train_df.iloc[tr_idx]["qtr_id"].values.astype(np.int32)
            grp_tr = bk_tr * 10 + qt_tr

            # Sub-group randomly into chunks of ~4,000 rows per bank x qtr so QuerySoftMax has fast, rich positive-vs-negative contrasts!
            rng = np.random.default_rng(RANDOM_SEED + 3100 + f)
            sub_g = grp_tr * 100 + rng.integers(0, 12, size=len(grp_tr))

            fit_i = np.flatnonzero(fit_sel)
            es_i = np.flatnonzero(~fit_sel)
            # Keep only groups that contain at least 1 positive!
            pos_g_fit = set(sub_g[fit_i][y_tr[fit_i] == 1])
            pos_g_es = set(sub_g[es_i][y_tr[es_i] == 1])
            fit_i = fit_i[np.isin(sub_g[fit_i], list(pos_g_fit))]
            es_i = es_i[np.isin(sub_g[es_i], list(pos_g_es))]
            fit_i = fit_i[np.argsort(sub_g[fit_i], kind="stable")]
            es_i = es_i[np.argsort(sub_g[es_i], kind="stable")]

            ptr = Pool(X_tr[fit_i], y_tr[fit_i].astype(np.float32), group_id=sub_g[fit_i], weight=w_tr[fit_i])
            pes = Pool(X_tr[es_i], y_tr[es_i].astype(np.float32), group_id=sub_g[es_i], weight=w_tr[es_i])
            del X_tr
            gc.collect()
            cb = CatBoostRanker(
                iterations=1800, learning_rate=0.055, depth=6, l2_leaf_reg=12.0,
                loss_function="QuerySoftMax", eval_metric="QuerySoftMax",
                border_count=128, task_type="GPU", metric_period=40,
                random_seed=RANDOM_SEED + 3100 + 29 * f, verbose=0,
            )
            cb.fit(ptr, eval_set=pes, early_stopping_rounds=100, verbose=False)
            it = int(cb.get_best_iteration() or 400) + 1
            pred_fn = lambda M: expit(cb.predict(M))
            del ptr, pes

        elif model == "s1_xgb_gpu_v3":
            import xgboost as xgb
            dtr = xgb.DMatrix(X_tr[fit_sel], label=y_tr[fit_sel], weight=w_tr[fit_sel])
            des = xgb.DMatrix(X_tr[~fit_sel], label=y_tr[~fit_sel])
            del X_tr
            gc.collect()
            params = {
                "tree_method": "gpu_hist",
                "objective": "binary:logistic",
                "eval_metric": "aucpr",
                "learning_rate": 0.045,
                "max_depth": 7,
                "min_child_weight": 20.0,
                "subsample": 0.80,
                "colsample_bytree": 0.40,
                "reg_alpha": 2.0,
                "reg_lambda": 12.0,
                "max_bin": 128,
                "seed": RANDOM_SEED + 4100 + 29 * f,
            }
            bst = xgb.train(
                params, dtr, num_boost_round=1200, evals=[(des, "val")],
                early_stopping_rounds=80, verbose_eval=False,
            )
            it = int(bst.best_iteration) + 1
            pred_fn = lambda M: bst.predict(xgb.DMatrix(M), iteration_range=(0, it))
            sc = bst.get_score(importance_type="gain")
            for k, v in sc.items():
                if k.startswith("f") and k[1:].isdigit():
                    idx_f = int(k[1:])
                    if idx_f < len(fold_gain):
                        fold_gain[idx_f] = float(v)
            del dtr, des

        else:
            import lightgbm as lgb
            base_p = dict(
                objective="binary", metric="None", max_bin=127, subsample_for_bin=120_000,
                bagging_freq=1, num_threads=threads, verbose=-1, feature_pre_filter=False,
            )
            if model == "s1_lgb_et_v3":
                p = dict(base_p, learning_rate=0.045, num_leaves=127, min_data_in_leaf=30, extra_trees=True,
                         feature_fraction=0.35, bagging_fraction=0.80, lambda_l1=2.5, lambda_l2=10.0,
                         seed=RANDOM_SEED + 5100 + 29 * f)
                max_r = 900
            elif model == "s1_lgb_greedy_v3":
                p = dict(base_p, learning_rate=0.045, num_leaves=63, min_data_in_leaf=55,
                         feature_fraction=0.42, bagging_fraction=0.85, lambda_l1=2.0, lambda_l2=10.0,
                         path_smooth=12.0, seed=RANDOM_SEED + 5200 + 29 * f)
                max_r = 800
            elif model == "s1_pure_behav_v3":
                p = dict(base_p, learning_rate=0.048, num_leaves=127, min_data_in_leaf=30, extra_trees=True,
                         feature_fraction=0.38, bagging_fraction=0.80, lambda_l1=2.5, lambda_l2=10.0,
                         seed=RANDOM_SEED + 5300 + 29 * f)
                max_r = 850
            else:
                raise ValueError(model)

            dtr = lgb.Dataset(X_tr[fit_sel], y_tr[fit_sel], weight=w_tr[fit_sel], free_raw_data=True)
            des = lgb.Dataset(X_tr[~fit_sel], y_tr[~fit_sel], reference=dtr, free_raw_data=True)
            del X_tr
            gc.collect()
            bst = lgb.train(
                p, dtr, num_boost_round=max_r, valid_sets=[des],
                feval=make_fast_ap_feval(eval_every=20),
                callbacks=[lgb.early_stopping(80, first_metric_only=True, verbose=False)],
            )
            it = max(int(bst.best_iteration or bst.current_iteration()), 100)
            pred_fn = lambda M: bst.predict(M, num_iteration=it)
            fold_gain = bst.feature_importance("gain", iteration=it).astype(np.float64)
            del dtr, des
        gc.collect()

        # Stream predictions for Q5 val, Q6 val, FULL Q7, FULL Q8!
        p5 = stream_predict_parquet(PANEL / "Q5_full.parquet", feat_cols, pred_fn, eb_q5, row_mask=va5)
        p6 = stream_predict_parquet(PANEL / "Q6_full.parquet", feat_cols, pred_fn, eb_q6, row_mask=va6)
        p7 = stream_predict_parquet(PANEL / "Q7_full.parquet", feat_cols, pred_fn, eb_q7)
        p8 = stream_predict_parquet(PANEL / "Q8_full.parquet", feat_cols, pred_fn, eb_q8)

        np.savez_compressed(cp, q5=p5, q6=p6, q7=p7, q8=p8, it=it, gain=fold_gain)
        oof_q5[va5] = p5
        oof_q6[va6] = p6
        ev_q7 += p7 / 5.0
        ev_q8 += p8 / 5.0
        fold_gains.append(fold_gain)

        y5v = eval_metas[5].loc[va5, "y_target"].values
        y6v = eval_metas[6].loc[va6, "y_target"].values
        c5v = (y5v == 1) | ((eval_metas[5].loc[va5, "is_pu_uncertain_neg"].values == 0) & (eval_metas[5].loc[va5, "mule_qtr_block"].values != 6))
        c6v = (y6v == 1) | ((eval_metas[6].loc[va6, "is_pu_uncertain_neg"].values == 0) & (eval_metas[6].loc[va6, "mule_qtr_block"].values != 5))
        print(
            f"  [{model} f{f}] it={it:4d} | Q5_cAP={average_precision_score(y5v[c5v], p5[c5v]):.5f} | "
            f"Q6_cAP={average_precision_score(y6v[c6v], p6[c6v]):.5f} ({time.time()-ft:.1f}s)",
            flush=True,
        )
        gc.collect()

    np.savez_compressed(
        out_npz,
        oof_q5=oof_q5, id_q5=eval_metas[5]["account_id"].values,
        oof_q6=oof_q6, id_q6=eval_metas[6]["account_id"].values,
        ev_q7=ev_q7, id_q7=eval_metas[7]["account_id"].values,
        ev_q8=ev_q8, id_q8=eval_metas[8]["account_id"].values,
    )
    if fold_gains and np.sum(fold_gains) > 0:
        fg = np.vstack(fold_gains)
        pd.DataFrame({"feature": fnames, "mean_gain": fg.mean(axis=0), "std_gain": fg.std(axis=0)}).sort_values(
            "mean_gain", ascending=False
        ).to_csv(OUTD / f"importance_{model}.csv", index=False)

    print(f"  [{model}] total runtime: {(time.time()-t0)/60:.1f} min", flush=True)
    return log_per_bank_ap(model, eval_metas[5], oof_q5, eval_metas[6], oof_q6)


def run_bank_specialists(
    train_df: pd.DataFrame,
    feat_cols: list[str],
    eval_metas: dict[int, pd.DataFrame],
    threads: int = 8,
) -> dict:
    """Model #7: Dedicated Specialist 5-Fold Ensembles for Meridian Bank & Small Banks (Unnati + Deccan) + Sahyadri + Swift!"""
    out_npz = OUTD / "preds_s1_bank_specialists.npz"
    if out_npz.exists():
        z = np.load(out_npz, allow_pickle=True)
        print("=== [s1_bank_specialists] ALREADY FINISHED — loaded cached ===", flush=True)
        return log_per_bank_ap("s1_bank_specialists", eval_metas[5], z["oof_q5"], eval_metas[6], z["oof_q6"])

    import lightgbm as lgb
    from catboost import CatBoostClassifier, Pool

    t0 = time.time()
    # Partition 5 banks into 4 crisp specialist groups so EVERY bank gets dedicated tree capacity!
    groups = {
        "meridian": ["BNK_39NSYXAQ6V"],
        "sahyadri": ["BNK_1HVW7FN4W8"],
        "swift": ["BNK_1DKTCR5W5B"],
        "unnati_deccan": ["BNK_3KC40AK69X", "BNK_0D317PCJEW"],
    }

    oof_q5 = np.zeros(len(eval_metas[5]), dtype=np.float32)
    oof_q6 = np.zeros(len(eval_metas[6]), dtype=np.float32)
    ev_q7 = np.zeros(len(eval_metas[7]), dtype=np.float32)
    ev_q8 = np.zeros(len(eval_metas[8]), dtype=np.float32)

    folds_tr = train_df["fold_id"].values.astype(np.int8)
    y_all = train_df["y_target"].values.astype(np.int8)
    cl_tr = train_df["identity_cluster_id"].values.astype(np.int64)
    es_hold = ((cl_tr * 2654435761) % 100) < 12

    ck = OUTD / "ckpt_s1_bank_specialists"
    ck.mkdir(exist_ok=True)
    print("=== [s1_bank_specialists] Training 4 Dedicated Bank-Group Specialists (LGB-ET + CatBoost-GPU) ===", flush=True)

    for gname, bk_list in groups.items():
        gt = time.time()
        in_g_tr = train_df["bank_id"].isin(bk_list).values
        in_g_5 = eval_metas[5]["bank_id"].isin(bk_list).values
        in_g_6 = eval_metas[6]["bank_id"].isin(bk_list).values
        in_g_7 = eval_metas[7]["bank_id"].isin(bk_list).values
        in_g_8 = eval_metas[8]["bank_id"].isin(bk_list).values

        for f in range(5):
            va5 = (eval_metas[5]["fold_id"].values == f) & in_g_5
            va6 = (eval_metas[6]["fold_id"].values == f) & in_g_6
            cp = ck / f"{gname}_fold_{f}.npz"
            if cp.exists():
                z = np.load(cp)
                oof_q5[va5] = z["q5"]
                oof_q6[va6] = z["q6"]
                ev_q7[in_g_7] += z["q7"] / 5.0
                ev_q8[in_g_8] += z["q8"] / 5.0
                continue

            tr_all_m = folds_tr != f
            w_all_f = np.load(PANEL / f"w_clean_fold{f}.npy")
            # Map bank subset inside tr_all_m!
            sub_mask_within_tr = in_g_tr[tr_all_m]
            tr_idx = np.flatnonzero(tr_all_m & in_g_tr)
            w_tr = w_all_f[sub_mask_within_tr]

            tr_df_eb = train_df.iloc[tr_idx][EB_IN + ["y_target"]]
            eb_tr, eb_q5, eb_q7, _ = compute_fold_oof_eb_encodings(tr_df_eb, eval_metas[5].loc[va5, EB_IN], eval_metas[7].loc[in_g_7, EB_IN])
            _, eb_q6, eb_q8, _ = compute_fold_oof_eb_encodings(tr_df_eb, eval_metas[6].loc[va6, EB_IN], eval_metas[8].loc[in_g_8, EB_IN])

            X_tr = np.hstack([train_df.iloc[tr_idx][feat_cols].to_numpy(dtype=np.float32, copy=True), eb_tr])
            y_tr = y_all[tr_idx]
            fit_sel = ~es_hold[tr_idx]

            # 1. Specialist LightGBM ExtraTrees (tuned smaller leaves for smaller banks!)
            n_lv = 63 if gname == "unnati_deccan" else 95
            min_d = 20 if gname == "unnati_deccan" else 28
            dtr = lgb.Dataset(X_tr[fit_sel], y_tr[fit_sel], weight=w_tr[fit_sel], free_raw_data=True)
            des = lgb.Dataset(X_tr[~fit_sel], y_tr[~fit_sel], reference=dtr, free_raw_data=True)
            bst = lgb.train(
                dict(
                    objective="binary", metric="None", max_bin=127, learning_rate=0.042,
                    num_leaves=n_lv, min_data_in_leaf=min_d, extra_trees=True,
                    feature_fraction=0.40, bagging_fraction=0.80, bagging_freq=1,
                    lambda_l1=2.0, lambda_l2=10.0, num_threads=threads, verbose=-1,
                    seed=RANDOM_SEED + 6100 + 17 * f, feature_pre_filter=False,
                ),
                dtr, num_boost_round=850, valid_sets=[des],
                feval=make_fast_ap_feval(eval_every=20),
                callbacks=[lgb.early_stopping(80, first_metric_only=True, verbose=False)],
            )
            it_l = max(int(bst.best_iteration or bst.current_iteration()), 80)

            # 2. Specialist CatBoost GPU Depth-6
            ptr = Pool(X_tr[fit_sel], y_tr[fit_sel], weight=w_tr[fit_sel])
            pes = Pool(X_tr[~fit_sel], y_tr[~fit_sel], weight=w_tr[~fit_sel])
            del X_tr, dtr, des
            gc.collect()
            cb = CatBoostClassifier(
                iterations=1600, learning_rate=0.045, depth=6, l2_leaf_reg=10.0,
                border_count=128, task_type="GPU", eval_metric="Logloss", metric_period=40,
                random_seed=RANDOM_SEED + 6200 + 17 * f, verbose=0,
            )
            cb.fit(ptr, eval_set=pes, early_stopping_rounds=100, verbose=False)
            del ptr, pes

            # 60% Specialist LGB-ET + 40% Specialist CatBoost-GPU
            pred_fn = lambda M: 0.60 * bst.predict(M, num_iteration=it_l) + 0.40 * cb.predict_proba(M)[:, 1]
            p5 = stream_predict_parquet(PANEL / "Q5_full.parquet", feat_cols, pred_fn, eb_q5, row_mask=va5)
            p6 = stream_predict_parquet(PANEL / "Q6_full.parquet", feat_cols, pred_fn, eb_q6, row_mask=va6)
            p7 = stream_predict_parquet(PANEL / "Q7_full.parquet", feat_cols, pred_fn, eb_q7, row_mask=in_g_7)
            p8 = stream_predict_parquet(PANEL / "Q8_full.parquet", feat_cols, pred_fn, eb_q8, row_mask=in_g_8)

            np.savez_compressed(cp, q5=p5, q6=p6, q7=p7, q8=p8)
            oof_q5[va5] = p5
            oof_q6[va6] = p6
            ev_q7[in_g_7] += p7 / 5.0
            ev_q8[in_g_8] += p8 / 5.0
            gc.collect()

        # Log specialist group AP
        y5g = eval_metas[5].loc[in_g_5, "y_target"].values
        c5g = (y5g == 1) | ((eval_metas[5].loc[in_g_5, "is_pu_uncertain_neg"].values == 0) & (eval_metas[5].loc[in_g_5, "mule_qtr_block"].values != 6))
        y6g = eval_metas[6].loc[in_g_6, "y_target"].values
        c6g = (y6g == 1) | ((eval_metas[6].loc[in_g_6, "is_pu_uncertain_neg"].values == 0) & (eval_metas[6].loc[in_g_6, "mule_qtr_block"].values != 5))
        print(
            f"  [specialist:{gname:14s}] Q5_cAP={average_precision_score(y5g[c5g], oof_q5[in_g_5][c5g]):.5f} | "
            f"Q6_cAP={average_precision_score(y6g[c6g], oof_q6[in_g_6][c6g]):.5f} ({time.time()-gt:.1f}s)",
            flush=True,
        )

    np.savez_compressed(
        out_npz,
        oof_q5=oof_q5, id_q5=eval_metas[5]["account_id"].values,
        oof_q6=oof_q6, id_q6=eval_metas[6]["account_id"].values,
        ev_q7=ev_q7, id_q7=eval_metas[7]["account_id"].values,
        ev_q8=ev_q8, id_q8=eval_metas[8]["account_id"].values,
    )
    print(f"  [s1_bank_specialists] total runtime: {(time.time()-t0)/60:.1f} min", flush=True)
    return log_per_bank_ap("s1_bank_specialists", eval_metas[5], oof_q5, eval_metas[6], oof_q6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[
        "s1_lgb_et_v3", "s1_lgb_greedy_v3", "s1_cb_gpu_d7_v3",
        "s1_cb_gpu_rank_v3", "s1_xgb_gpu_v3", "s1_pure_behav_v3", "s1_bank_specialists",
    ])
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    fn = json.loads((PANEL / "feature_names.json").read_text())
    all_base = fn["all_base"]
    pure_behav_base = fn["pure_behav_base"]

    meta_cols_eval = [
        "account_id", "bank_id", "branch_id", "sourced_by", "is_highrisk_open_channel",
        "identity_cluster_id", "fold_id", "mule_qtr_block", "is_pu_uncertain_neg", "y_target", "q_active_txn_cnt",
    ]
    eval_metas = {q: pd.read_parquet(PANEL / f"Q{q}_full.parquet", columns=meta_cols_eval) for q in (5, 6, 7, 8)}
    train_df = pd.read_parquet(PANEL / "Q_train.parquet")
    print(f"Loaded Q_train {train_df.shape} + 4 eval metas ({time.time()-t0:.1f}s)", flush=True)

    summary = []
    for m in args.models:
        if m == "s1_bank_specialists":
            summary.append(run_bank_specialists(train_df, all_base, eval_metas, threads=args.threads))
        elif m == "s1_pure_behav_v3":
            summary.append(run_global_model(m, train_df, pure_behav_base, eval_metas, threads=args.threads))
        else:
            summary.append(run_global_model(m, train_df, all_base, eval_metas, threads=args.threads))

    (OUTD / "stage1_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"=== PHASE 4 COMPLETE in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
