"""
Stage 4: Train Complementary Challengers on the True Quarterly + Per-Quarter Graph + Frequency + ECOD Feature Space:
  1. `q_graph_lgb`  : Dedicated Graph & Relational Challenger (Section F, arXiv 2610.21314) trained EXCLUSIVELY on
                      graph topology, counterparty diversity/HHI/entropy, 2-hop CSR MEAN+MAX, PageRank, identity
                      clusters, siblings, temporal graph bursts, & graph anomaly (~95 relational features)!
  2. `q_cb_gpu_v2`  : Upgraded CatBoost GPU depth-7 on all ~293 true quarterly + per-quarter graph + freq + ECOD features.
  3. `q_lgb_et_v2`  : Upgraded LightGBM ExtraTrees (num_leaves=127) on all ~293 features with direct AP early stopping!
  4. `q_lgb_std_v2` : Upgraded LightGBM Greedy (num_leaves=63, path_smooth=10) on all ~293 features with direct AP ES!

Strictly fold-isolated (`identity_cluster_id`, max_folds=1), fold-isolated EB encodings, zero leakage, per-fold checkpoints.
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
EXDIR = FEATURES_DIR / "fih26_ap_sprint"
OUTD = Path("output/fih26_ap_sprint")
OUTD.mkdir(parents=True, exist_ok=True)
EB_IN = ["sourced_by", "branch_id", "is_highrisk_open_channel"]


def select_graph_relational_indices(all_base_names: list[str]) -> list[int]:
    """Select strictly Graph, Counterparty Topology, Money-Flow Network, Identity Cluster, Sibling & Temporal Graph features."""
    kws = (
        "net_", "csr", "xbnk_", "bank_dev_", "bank_addr_", "bank_cust_", "bank_bound_",
        "uniq_cp", "fan_in", "sib_", "d3_", "passthrough", "rapid_cr_dr", "cr_dr_sym",
        "accel_ucr", "dormant_react", "ecod_graph", "fpk_pt_x_r1h", "fpk_r1h_per_cp",
        "fpk_pt_per_cp", "fpk_cp_per_txn", "indiv_cr", "indiv_dr", "d2_raw_uniq_cp",
    )
    idxs = [i for i, c in enumerate(all_base_names) if any(k in c for k in kws)]
    return idxs


def make_fast_ap_feval(eval_every: int = 25):
    """Exact AP custom feval evaluated every `eval_every` rounds (<1.5s overhead across 750 trees!)."""
    state = {"step": 0, "last_ap": 0.0}

    def feval(preds, dataset):
        state["step"] += 1
        if state["step"] == 1 or state["step"] % eval_every == 0:
            y_true = dataset.get_label()
            state["last_ap"] = float(average_precision_score(y_true, preds))
        return "exact_ap", state["last_ap"], True

    return feval


def predict_mm(pred_fn, X_mm, EX_mm, eb: np.ndarray, active_cnt: np.ndarray,
               col_idx: np.ndarray | None = None, include_eb: bool = True, chunk: int = 250_000) -> np.ndarray:
    n = X_mm.shape[0]
    out = np.empty(n, dtype=np.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        A = np.hstack([np.asarray(X_mm[s:e], dtype=np.float32), np.asarray(EX_mm[s:e], dtype=np.float32)])
        if col_idx is not None:
            A = A[:, col_idx]
        if include_eb:
            A = np.hstack([A, eb[s:e]])
        out[s:e] = pred_fn(A)
    return np.where(active_cnt > 0, out, 0.0).astype(np.float32)


def run_model(model: str, threads: int = 8):
    t0 = time.time()
    meta_tr = pd.read_parquet(QDIR / "meta_Q_train.parquet")
    X_tr_mm = np.load(QDIR / "X_Q_train.npy", mmap_mode="r")
    EX_tr_mm = np.load(EXDIR / "EX_Q_train.npy", mmap_mode="r")
    w_tr_all = np.load(QDIR / "w_Q_train.npy")

    base_names = json.loads((QDIR / "feature_names.json").read_text())["base"]
    extra_names = json.loads((EXDIR / "extra_feature_names.json").read_text())
    comb_names = base_names + extra_names
    eb_names = ["oof_sourced_by_eb_risk", "oof_branch_eb_risk", "oof_sourced_by_x_channel"]

    is_graph_only = model == "q_graph_lgb"
    col_idx = np.array(select_graph_relational_indices(comb_names), dtype=np.int32) if is_graph_only else None
    include_eb = not is_graph_only  # Keep Graph Challenger 100% pure relational/graph without branch/sourcer target encoding!
    fnames = ([comb_names[i] for i in col_idx] if col_idx is not None else comb_names) + (eb_names if include_eb else [])

    full_meta = {q: pd.read_parquet(QDIR / f"meta_Q{q}_full.parquet") for q in (5, 6, 7, 8)}
    full_X = {q: np.load(QDIR / f"X_Q{q}_full.npy", mmap_mode="r") for q in (5, 6, 7, 8)}
    full_EX = {q: np.load(EXDIR / f"EX_Q{q}_full.npy", mmap_mode="r") for q in (5, 6, 7, 8)}

    y_tr_all = meta_tr["y_target"].values.astype(np.int8)
    folds_tr = meta_tr["fold_id"].values.astype(np.int8)
    cl_tr = meta_tr["identity_cluster_id"].values.astype(np.int64)
    es_hold = ((cl_tr * 2654435761) % 100) < 12

    oof_q5 = np.zeros(len(full_meta[5]), dtype=np.float32)
    oof_q6 = np.zeros(len(full_meta[6]), dtype=np.float32)
    ev_q7 = np.zeros(len(full_meta[7]), dtype=np.float32)
    ev_q8 = np.zeros(len(full_meta[8]), dtype=np.float32)
    gain = np.zeros(len(fnames), dtype=np.float64)
    fold_gains = []

    ck = OUTD / f"ckpt_{model}"
    ck.mkdir(exist_ok=True)
    print(f"=== [{model}] START | train={len(meta_tr):,} (pos={int(y_tr_all.sum()):,}) | feats={len(fnames)} | graph_only={is_graph_only} ===", flush=True)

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
                fold_gains.append(z["gain"])
            print(f"  [{model} f{f}] loaded ckpt", flush=True)
            continue

        ft = time.time()
        tr_m = folds_tr != f
        if include_eb:
            tr_df_eb = meta_tr.loc[tr_m, EB_IN + ["y_target"]]
            eb_tr, eb_q5, eb_q7, _ = compute_fold_oof_eb_encodings(tr_df_eb, full_meta[5].loc[va5, EB_IN], full_meta[7][EB_IN])
            _, eb_q6, eb_q8, _ = compute_fold_oof_eb_encodings(tr_df_eb, full_meta[6].loc[va6, EB_IN], full_meta[8][EB_IN])
        else:
            eb_tr = eb_q5 = eb_q6 = eb_q7 = eb_q8 = np.empty((0, 0), dtype=np.float32)

        tr_idx = np.flatnonzero(tr_m)
        fit_sel = ~es_hold[tr_idx]
        A_tr = np.hstack([np.asarray(X_tr_mm[tr_idx], dtype=np.float32), np.asarray(EX_tr_mm[tr_idx], dtype=np.float32)])
        if col_idx is not None:
            A_tr = A_tr[:, col_idx]
        if include_eb:
            A_tr = np.hstack([A_tr, eb_tr])
        y_tr, w_tr = y_tr_all[tr_idx], w_tr_all[tr_idx]

        fold_gain = np.zeros(len(fnames), dtype=np.float64)
        if model == "q_cb_gpu_v2":
            from catboost import CatBoostClassifier, Pool
            ptr = Pool(A_tr[fit_sel], y_tr[fit_sel], weight=w_tr[fit_sel])
            pes = Pool(A_tr[~fit_sel], y_tr[~fit_sel], weight=w_tr[~fit_sel])
            del A_tr
            gc.collect()
            cb = CatBoostClassifier(
                iterations=1700, learning_rate=0.052, depth=7, l2_leaf_reg=10.0,
                border_count=128, task_type="GPU", eval_metric="Logloss", metric_period=40,
                random_seed=RANDOM_SEED + 1100 + 23 * f, verbose=0,
            )
            cb.fit(ptr, eval_set=pes, early_stopping_rounds=100, verbose=False)
            it = int(cb.get_best_iteration() or 300) + 1
            pred_fn = lambda M: cb.predict_proba(M)[:, 1]
            fold_gain = np.asarray(cb.get_feature_importance(), dtype=np.float64)
            del ptr, pes
        else:
            import lightgbm as lgb
            base_p = dict(
                objective="binary", metric="None", max_bin=127, subsample_for_bin=100_000,
                bagging_freq=1, num_threads=threads, verbose=-1, feature_pre_filter=False,
            )
            if model == "q_graph_lgb":
                p = dict(base_p, learning_rate=0.045, num_leaves=95, min_data_in_leaf=45, extra_trees=True,
                         feature_fraction=0.55, bagging_fraction=0.80, lambda_l1=2.0, lambda_l2=10.0,
                         seed=RANDOM_SEED + 1200 + 23 * f)
                max_r = 700
            elif model == "q_lgb_et_v2":
                p = dict(base_p, learning_rate=0.05, num_leaves=127, min_data_in_leaf=30, extra_trees=True,
                         feature_fraction=0.35, bagging_fraction=0.80, lambda_l1=2.5, lambda_l2=10.0,
                         seed=RANDOM_SEED + 1300 + 23 * f)
                max_r = 750
            elif model == "q_lgb_std_v2":
                p = dict(base_p, learning_rate=0.05, num_leaves=63, min_data_in_leaf=60,
                         feature_fraction=0.45, bagging_fraction=0.85, lambda_l1=1.5, lambda_l2=8.0,
                         path_smooth=10.0, seed=RANDOM_SEED + 1400 + 23 * f)
                max_r = 650
            else:
                raise ValueError(model)

            dtr = lgb.Dataset(A_tr[fit_sel], y_tr[fit_sel], weight=w_tr[fit_sel], free_raw_data=True)
            des = lgb.Dataset(A_tr[~fit_sel], y_tr[~fit_sel], reference=dtr, free_raw_data=True)
            del A_tr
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

        # Predict outer val fold on FULL Q5 & FULL Q6, plus FULL Q7 & FULL Q8
        def pred_va(q_num, va_mask, eb_q):
            A = np.hstack([np.asarray(full_X[q_num][va_mask], dtype=np.float32),
                           np.asarray(full_EX[q_num][va_mask], dtype=np.float32)])
            if col_idx is not None:
                A = A[:, col_idx]
            if include_eb:
                A = np.hstack([A, eb_q])
            return np.where(full_meta[q_num].loc[va_mask, "q_active_txn_cnt"].values > 0, pred_fn(A), 0.0).astype(np.float32)

        p5 = pred_va(5, va5, eb_q5)
        p6 = pred_va(6, va6, eb_q6)
        p7 = predict_mm(pred_fn, full_X[7], full_EX[7], eb_q7, full_meta[7]["q_active_txn_cnt"].values, col_idx, include_eb)
        p8 = predict_mm(pred_fn, full_X[8], full_EX[8], eb_q8, full_meta[8]["q_active_txn_cnt"].values, col_idx, include_eb)

        np.savez_compressed(cp, q5=p5, q6=p6, q7=p7, q8=p8, it=it, gain=fold_gain)
        oof_q5[va5] = p5
        oof_q6[va6] = p6
        ev_q7 += p7 / 5.0
        ev_q8 += p8 / 5.0
        gain += fold_gain
        fold_gains.append(fold_gain)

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
    fg_arr = np.vstack(fold_gains) if fold_gains else np.zeros((1, len(fnames)))
    pd.DataFrame({
        "feature": fnames,
        "mean_gain": fg_arr.mean(axis=0),
        "std_gain": fg_arr.std(axis=0),
    }).sort_values("mean_gain", ascending=False).to_csv(OUTD / f"importance_{model}.csv", index=False)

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
    ap.add_argument("--model", required=True, choices=["q_graph_lgb", "q_cb_gpu_v2", "q_lgb_et_v2", "q_lgb_std_v2"])
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    run_model(args.model, args.threads)
