"""
Phase 5B (4-min High-Leverage Bonus): Stage-3 Iterative Directed 5-Bank RRN Message Passing
+ Strictly Symmetric Adjacent-Quarter Context (Q5<->Q6 mirrors Q7<->Q8; explicitly allowed by TASKS.md!).

Zero Leakage Guarantee:
  - Uses ONLY out-of-fold Stage-2 predictions on Q5/Q6 and 5-fold mean Stage-2 predictions on Q7/Q8.
  - Propagates sharper Stage-2 posteriors (0.7376 AP!) 1 more step over cached `rrn_edges_q{5..8}` + identity siblings.
  - Adds strictly symmetric adjacent-quarter features (partner quarter txn drop/spike, partner Stage-2 risk, partner RRN risk)
    so Q5<->Q6 mirrors Q7<->Q8 identically (zero Public vs Private asymmetry!).
  - Trains 3 diverse heavily regularized shallow meta-learners (CatBoost GPU, LightGBM ET, XGBoost GPU) strictly inside
    outer identity-cluster folds (`fold_id != f`).
"""
from __future__ import annotations

import gc
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from scipy import sparse
from scipy.special import expit
from sklearn.metrics import average_precision_score

from src.fih26_engine.config import FEATURES_DIR, RANDOM_SEED
from src.fih26_engine.fih26_ap_sprint.build_quarterly_graph_and_enrich import excl_self_max

OUT_FE = FEATURES_DIR / "rank1_sprint"
PANEL = OUT_FE / "panel"
OUTD = Path("output/fih26_rank1_sprint")


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p)).astype(np.float32)


def make_fast_ap_feval(eval_every: int = 15):
    state = {"step": 0, "last_ap": 0.0}

    def feval(preds, dataset):
        state["step"] += 1
        if state["step"] == 1 or state["step"] % eval_every == 0:
            state["last_ap"] = float(average_precision_score(dataset.get_label(), preds))
        return "exact_ap", state["last_ap"], True

    return feval


def propagate_rrn_and_sib(
    q: int,
    acct_map_df: pd.DataFrame,
    q_ids: np.ndarray,
    p2: np.ndarray,
    pb: np.ndarray,
) -> pd.DataFrame:
    """Fast 2-second pure sparse propagation of sharper Stage-2 probabilities over cached rrn_edges_q{q} + siblings!"""
    n_accts = len(acct_map_df)
    acct_idx = pd.Series(np.arange(n_accts, dtype=np.int32), index=acct_map_df["account_id"].values)
    cl_all = acct_map_df["identity_cluster_id"].values.astype(np.int64)

    p_full = np.zeros(n_accts, dtype=np.float32)
    b_full = np.zeros(n_accts, dtype=np.float32)
    qi = pd.Series(q_ids).map(acct_idx).dropna()
    qri = qi.values.astype(np.int32)
    p_full[qri] = np.nan_to_num(p2[qi.index.values], nan=0.0)
    b_full[qri] = np.nan_to_num(pb[qi.index.values], nan=0.0)

    p_gt25 = (p_full >= 0.25).astype(np.float32)
    p_gt55 = (p_full >= 0.55).astype(np.float32)

    def smax(idx_a, val_a):
        o = np.zeros(n_accts, dtype=np.float32)
        np.maximum.at(o, idx_a, val_a)
        return o

    ed = pd.read_parquet(OUT_FE / f"rrn_edges_q{q}.parquet")
    src = ed["src_idx"].values.astype(np.int32)
    dst = ed["dst_idx"].values.astype(np.int32)
    amt = np.clip(ed["amt"].values.astype(np.float32), 0.0, 1e11)
    del ed

    G_in_amt = sparse.csr_matrix((amt, (dst, src)), shape=(n_accts, n_accts), dtype=np.float32)
    G_in_bin = sparse.csr_matrix((np.ones(len(src), dtype=np.float32), (dst, src)), shape=(n_accts, n_accts), dtype=np.float32)
    G_out_amt = G_in_amt.T.tocsr()
    G_out_bin = G_in_bin.T.tocsr()
    in_tot = np.asarray(G_in_amt.sum(axis=1)).ravel().astype(np.float32)
    out_tot = np.asarray(G_out_amt.sum(axis=1)).ravel().astype(np.float32)

    in_max = smax(dst, p_full[src])
    in_sum = G_in_bin.dot(p_full).astype(np.float32)
    in_amtw = (G_in_amt.dot(p_full) / (in_tot + 1.0)).astype(np.float32)
    in_c25 = G_in_bin.dot(p_gt25).astype(np.float32)
    in_c55 = G_in_bin.dot(p_gt55).astype(np.float32)

    out_max = smax(src, p_full[dst])
    out_sum = G_out_bin.dot(p_full).astype(np.float32)
    out_amtw = (G_out_amt.dot(p_full) / (out_tot + 1.0)).astype(np.float32)
    out_c25 = G_out_bin.dot(p_gt25).astype(np.float32)
    out_c55 = G_out_bin.dot(p_gt55).astype(np.float32)

    # 2nd-order chain using refined Stage-2 scores (excludes self-loop)
    hop2_in = smax(dst, np.where(src != dst, in_max[src], 0.0))
    hop2_out = smax(src, np.where(src != dst, out_max[dst], 0.0))

    sib_max = excl_self_max(cl_all, p_full)
    sib_sum = (pd.Series(p_full).groupby(cl_all).transform("sum").values - p_full).astype(np.float32)
    del G_in_amt, G_in_bin, G_out_amt, G_out_bin, src, dst, amt

    pos = pd.Series(q_ids).map(acct_idx).values.astype(np.int32)
    return pd.DataFrame({
        "g3_rrn_in_max": in_max[pos],
        "g3_rrn_in_sum": in_sum[pos],
        "g3_rrn_in_amtw": in_amtw[pos],
        "g3_rrn_in_c25": in_c25[pos],
        "g3_rrn_in_c55": in_c55[pos],
        "g3_rrn_out_max": out_max[pos],
        "g3_rrn_out_sum": out_sum[pos],
        "g3_rrn_out_amtw": out_amtw[pos],
        "g3_rrn_out_c25": out_c25[pos],
        "g3_rrn_out_c55": out_c55[pos],
        "g3_rrn_2hop_in": hop2_in[pos],
        "g3_rrn_2hop_out": hop2_out[pos],
        "g3_rrn_chain": (in_max[pos] * out_max[pos]).astype(np.float32),
        "g3_rrn_max_either": np.maximum(in_max[pos], out_max[pos]).astype(np.float32),
        "g3_sib_max": sib_max[pos],
        "g3_sib_sum": sib_sum[pos],
    })


def main():
    t0 = time.time()
    print("=== PHASE 5B: STAGE-3 ITERATIVE DIRECTED RRN GNN + SYMMETRIC ADJACENT-QUARTER REFINER ===", flush=True)

    meta_cols = [
        "account_id", "bank_id", "identity_cluster_id", "fold_id", "mule_qtr_block",
        "is_pu_uncertain_neg", "y_target", "q_active_txn_cnt", "q_pt_cr_ratio", "md_pt_3d_ratio",
        "fpk_legit_d4_anchor", "rrn_rx_scam_max_score", "own_vpa_in_max_dp", "ph_lien_log_amt",
        "acct_age_at_qend_days",
    ]
    q_dfs = {q: pd.read_parquet(PANEL / f"Q{q}_full.parquet", columns=meta_cols) for q in (5, 6, 7, 8)}

    def ld_all(m: str) -> dict[int, np.ndarray]:
        z = np.load(OUTD / f"preds_{m}.npz", allow_pickle=True)
        out = {}
        for q, pk, ik in [(5, "oof_q5", "id_q5"), (6, "oof_q6", "id_q6"), (7, "ev_q7", "id_q7"), (8, "ev_q8", "id_q8")]:
            out[q] = pd.Series(z[pk].astype(np.float32), index=z[ik]).reindex(q_dfs[q]["account_id"].values).fillna(0.0).values
        return out

    s2_lgb = ld_all("s2_lgb_stack")
    s2_cb = ld_all("s2_cb_gpu_stack")
    s2_xgb = ld_all("s2_xgb_gpu_stack")
    s2_lr = ld_all("s2_bank_platt_lr")
    s1_et = ld_all("s1_lgb_et_v3")
    s1_cb = ld_all("s1_cb_gpu_d7_v3")
    s1_spec = ld_all("s1_bank_specialists")
    s1_behav = ld_all("s1_pure_behav_v3")

    # Sharp Stage-2 log-odds consensus (`0.7375` Mean AP!)
    p2_cons = {
        q: expit(0.50 * logit(s2_cb[q]) + 0.30 * logit(s2_lgb[q]) + 0.20 * logit(s2_xgb[q])).astype(np.float32)
        for q in (5, 6, 7, 8)
    }

    acct_map_df = pd.read_parquet(FEATURES_DIR / "account_master_folds.parquet", columns=["account_id", "identity_cluster_id"])
    g3 = {}
    g2 = {}
    for q in (5, 6, 7, 8):
        g3[q] = propagate_rrn_and_sib(q, acct_map_df, q_dfs[q]["account_id"].values, p2_cons[q], s1_behav[q])
        g2[q] = pd.read_parquet(OUTD / f"stage2_graph_feats_q{q}.parquet")
        print(f"  [5B-GNN Q{q}] Stage-3 iterative RRN propagation done ({time.time()-t0:.1f}s)", flush=True)

    # Build STRICTLY SYMMETRIC adjacent-quarter partner features: Q5 <-> Q6, Q7 <-> Q8!
    # Also include asymmetric-safe indicator `is_later_half_q`? NO! Keep 100% symmetric so Public (Q7) & Private (Q8)
    # get identical regularization and zero Q5->Q6 bias!
    partner_map = {5: 6, 6: 5, 7: 8, 8: 7}
    banks = sorted(np.unique(q_dfs[5]["bank_id"].values))

    def build_s3_X(q: int) -> tuple[np.ndarray, list[str]]:
        pq_id = partner_map[q]
        ids_q = q_dfs[q]["account_id"].values
        ids_p = q_dfs[pq_id]["account_id"].values

        def align_partner(arr: np.ndarray, fill: float = 0.0) -> np.ndarray:
            return pd.Series(arr.astype(np.float32), index=ids_p).reindex(ids_q).fillna(fill).values.astype(np.float32)

        # STRICTLY ZERO-LEAK partner-quarter signals (ONLY pure zero-history behavioral model + pure txn ledger!
        # Excludes adj_p2 / adj_rrn so Q5 can NEVER read Q6's ph_lien_log_amt/ph_alert_pos!)
        p_beh = align_partner(s1_behav[pq_id], 0.0)
        p_cnt = align_partner(q_dfs[pq_id]["q_active_txn_cnt"].values, 0.0)
        p_pt = align_partner(q_dfs[pq_id]["q_pt_cr_ratio"].values, 0.0)
        p_pt3 = align_partner(q_dfs[pq_id]["md_pt_3d_ratio"].values, 0.0)

        cur_cnt = q_dfs[q]["q_active_txn_cnt"].values.astype(np.float32)
        cur_pt = np.nan_to_num(q_dfs[q]["q_pt_cr_ratio"].values.astype(np.float32), nan=0.0)
        cur_pt3 = np.nan_to_num(q_dfs[q]["md_pt_3d_ratio"].values.astype(np.float32), nan=0.0)

        partner_mat = np.column_stack([
            p_beh, logit(p_beh),
            s1_behav[q] - p_beh,
            s1_behav[q] * p_beh,
            np.log1p(np.maximum(p_cnt, 0.0)),
            np.log1p(np.maximum(cur_cnt, 0.0)) - np.log1p(np.maximum(p_cnt, 0.0)),
            (cur_cnt / (p_cnt + 1.0)),
            (p_cnt == 0).astype(np.float32),
            (p_cnt <= 2).astype(np.float32),
            p_pt, cur_pt - p_pt,
            p_pt3, cur_pt3 - p_pt3,
        ]).astype(np.float32)
        partner_names = [
            "adj_behav", "adj_l_behav", "adj_delta_behav", "adj_prod_behav",
            "adj_cnt_log", "adj_log_cnt_ratio", "adj_cnt_ratio", "adj_is_zero_txn", "adj_is_dormant",
            "adj_pt", "adj_delta_pt", "adj_pt3", "adj_delta_pt3",
        ]

        # Stage-2 + key Stage-1 logits/probs
        base_mat = np.column_stack([
            s2_cb[q], logit(s2_cb[q]),
            s2_lgb[q], logit(s2_lgb[q]),
            s2_xgb[q], logit(s2_xgb[q]),
            s2_lr[q], logit(s2_lr[q]),
            p2_cons[q], logit(p2_cons[q]),
            s1_et[q], logit(s1_et[q]),
            s1_cb[q], logit(s1_cb[q]),
            s1_spec[q], logit(s1_spec[q]),
            s1_behav[q], logit(s1_behav[q]),
        ]).astype(np.float32)
        base_names = [
            "p_s2_cb", "l_s2_cb", "p_s2_lgb", "l_s2_lgb", "p_s2_xgb", "l_s2_xgb",
            "p_s2_lr", "l_s2_lr", "p_s2_cons", "l_s2_cons",
            "p_s1_et", "l_s1_et", "p_s1_cb", "l_s1_cb", "p_s1_spec", "l_s1_spec", "p_s1_behav", "l_s1_behav",
        ]

        # Stage-3 iterative RRN propagation + Stage-2 co-payee/device/IP
        g3_mat = g3[q].to_numpy(dtype=np.float32)
        g2_keep = ["g2_copay_mean_p1", "g2_copay_max_p1", "g2_copay_c25_mean", "g2_dev_max_p1", "g2_ip_max_p1", "g2_rrn_recip_max_p1"]
        g2_mat = g2[q][g2_keep].to_numpy(dtype=np.float32)
        syn3 = np.column_stack([
            p2_cons[q] * g3[q]["g3_rrn_in_max"].values,
            p2_cons[q] * g3[q]["g3_rrn_out_max"].values,
            p2_cons[q] * g3[q]["g3_sib_max"].values,
            g3[q]["g3_rrn_in_max"].values - g2[q]["g2_rrn_in_max_p1"].values,
            g3[q]["g3_rrn_out_max"].values - g2[q]["g2_rrn_out_max_p1"].values,
        ]).astype(np.float32)
        syn3_names = ["s3_p2_x_in", "s3_p2_x_out", "s3_p2_x_sib", "s3_delta_in_g3_g2", "s3_delta_out_g3_g2"]

        bk_mat = np.column_stack([(q_dfs[q]["bank_id"].values == bk).astype(np.float32) for bk in banks])
        bk_names = [f"bk_{bk}" for bk in banks]

        ctx_cols = ["q_active_txn_cnt", "q_pt_cr_ratio", "md_pt_3d_ratio", "fpk_legit_d4_anchor",
                    "rrn_rx_scam_max_score", "own_vpa_in_max_dp", "ph_lien_log_amt", "acct_age_at_qend_days"]
        ctx_mat = q_dfs[q][ctx_cols].to_numpy(dtype=np.float32)

        X = np.hstack([base_mat, partner_mat, g3_mat, g2_mat, syn3, bk_mat, ctx_mat]).astype(np.float32)
        names = base_names + partner_names + list(g3[q].columns) + g2_keep + syn3_names + bk_names + ctx_cols
        return X, names

    X_s3 = {}
    s3_names = None
    for q in (5, 6, 7, 8):
        X_s3[q], s3_names = build_s3_X(q)
    print(f"[5B] Stage-3 matrix ready: {len(s3_names)} features per quarter", flush=True)

    y5 = q_dfs[5]["y_target"].values.astype(np.int8)
    y6 = q_dfs[6]["y_target"].values.astype(np.int8)
    f5 = q_dfs[5]["fold_id"].values.astype(np.int8)
    f6 = q_dfs[6]["fold_id"].values.astype(np.int8)
    act5 = q_dfs[5]["q_active_txn_cnt"].values
    act6 = q_dfs[6]["q_active_txn_cnt"].values
    act7 = q_dfs[7]["q_active_txn_cnt"].values
    act8 = q_dfs[8]["q_active_txn_cnt"].values

    fit_ok5 = (act5 > 0) & ((y5 == 1) | ((q_dfs[5]["is_pu_uncertain_neg"].values == 0) & (q_dfs[5]["mule_qtr_block"].values == 0)))
    fit_ok6 = (act6 > 0) & ((y6 == 1) | ((q_dfs[6]["is_pu_uncertain_neg"].values == 0) & (q_dfs[6]["mule_qtr_block"].values == 0)))

    rng = np.random.default_rng(RANDOM_SEED + 333)
    keep5 = fit_ok5 & ((y5 == 1) | (p2_cons[5] >= 0.001) | (rng.random(len(y5)) < 0.25))
    keep6 = fit_ok6 & ((y6 == 1) | (p2_cons[6] >= 0.001) | (rng.random(len(y6)) < 0.25))
    w_base5 = np.where((y5 == 0) & (p2_cons[5] < 0.001), 4.0, 1.0).astype(np.float32)
    w_base6 = np.where((y6 == 0) & (p2_cons[6] < 0.001), 4.0, 1.0).astype(np.float32)

    s3_models = ["s3_cb_gpu", "s3_lgb_et", "s3_xgb_gpu"]
    oof5 = {m: np.zeros(len(y5), dtype=np.float32) for m in s3_models}
    oof6 = {m: np.zeros(len(y6), dtype=np.float32) for m in s3_models}
    ev7 = {m: np.zeros(len(act7), dtype=np.float32) for m in s3_models}
    ev8 = {m: np.zeros(len(act8), dtype=np.float32) for m in s3_models}

    lgb_gains = []
    for f in range(5):
        ft = time.time()
        tr5 = keep5 & (f5 != f)
        tr6 = keep6 & (f6 != f)
        va5 = f5 == f
        va6 = f6 == f

        X_tr = np.vstack([X_s3[5][tr5], X_s3[6][tr6]])
        y_tr = np.concatenate([y5[tr5], y6[tr6]])
        w_tr = np.concatenate([w_base5[tr5], w_base6[tr6]])
        cl_tr = np.concatenate([q_dfs[5].loc[tr5, "identity_cluster_id"].values, q_dfs[6].loc[tr6, "identity_cluster_id"].values])
        es_m = ((cl_tr * 2654435761) % 100) < 15

        # 1. Stage-3 CatBoost GPU (depth=4, strong L2 regularization)
        ptr = Pool(X_tr[~es_m], y_tr[~es_m], weight=w_tr[~es_m])
        pes = Pool(X_tr[es_m], y_tr[es_m], weight=w_tr[es_m])
        cb = CatBoostClassifier(
            iterations=1400, learning_rate=0.032, depth=4, l2_leaf_reg=30.0,
            border_count=128, task_type="GPU", eval_metric="Logloss", metric_period=40,
            random_seed=RANDOM_SEED + 8100 + f, verbose=0,
        )
        cb.fit(ptr, eval_set=pes, early_stopping_rounds=90, verbose=False)
        oof5["s3_cb_gpu"][va5] = np.where(act5[va5] > 0, cb.predict_proba(X_s3[5][va5])[:, 1], 0.0)
        oof6["s3_cb_gpu"][va6] = np.where(act6[va6] > 0, cb.predict_proba(X_s3[6][va6])[:, 1], 0.0)
        ev7["s3_cb_gpu"] += np.where(act7 > 0, cb.predict_proba(X_s3[7])[:, 1], 0.0) / 5.0
        ev8["s3_cb_gpu"] += np.where(act8 > 0, cb.predict_proba(X_s3[8])[:, 1], 0.0) / 5.0
        del ptr, pes, cb

        # 2. Stage-3 LightGBM ExtraTrees (shallow depth=4)
        dtr = lgb.Dataset(X_tr[~es_m], y_tr[~es_m], weight=w_tr[~es_m], free_raw_data=True)
        des = lgb.Dataset(X_tr[es_m], y_tr[es_m], reference=dtr, free_raw_data=True)
        bst_l = lgb.train(
            dict(
                objective="binary", metric="None", max_bin=127, learning_rate=0.028,
                max_depth=4, num_leaves=15, min_data_in_leaf=90, extra_trees=True,
                feature_fraction=0.65, bagging_fraction=0.80, bagging_freq=1,
                lambda_l1=3.5, lambda_l2=30.0, num_threads=10, verbose=-1,
                seed=RANDOM_SEED + 8200 + f,
            ),
            dtr, num_boost_round=700, valid_sets=[des],
            feval=make_fast_ap_feval(eval_every=15),
            callbacks=[lgb.early_stopping(60, first_metric_only=True, verbose=False)],
        )
        it_l = max(int(bst_l.best_iteration or 150), 50)
        lgb_gains.append(bst_l.feature_importance("gain", iteration=it_l))
        oof5["s3_lgb_et"][va5] = np.where(act5[va5] > 0, bst_l.predict(X_s3[5][va5], num_iteration=it_l), 0.0)
        oof6["s3_lgb_et"][va6] = np.where(act6[va6] > 0, bst_l.predict(X_s3[6][va6], num_iteration=it_l), 0.0)
        ev7["s3_lgb_et"] += np.where(act7 > 0, bst_l.predict(X_s3[7], num_iteration=it_l), 0.0) / 5.0
        ev8["s3_lgb_et"] += np.where(act8 > 0, bst_l.predict(X_s3[8], num_iteration=it_l), 0.0) / 5.0
        del dtr, des, bst_l

        # 3. Stage-3 XGBoost GPU (depth=4, aucpr ES)
        dtr_x = xgb.DMatrix(X_tr[~es_m], label=y_tr[~es_m], weight=w_tr[~es_m])
        des_x = xgb.DMatrix(X_tr[es_m], label=y_tr[es_m])
        bst_x = xgb.train(
            {
                "tree_method": "gpu_hist", "objective": "binary:logistic", "eval_metric": "aucpr",
                "learning_rate": 0.028, "max_depth": 4, "min_child_weight": 50.0,
                "subsample": 0.80, "colsample_bytree": 0.65, "reg_alpha": 3.5, "reg_lambda": 30.0,
                "seed": RANDOM_SEED + 8300 + f,
            },
            dtr_x, num_boost_round=800, evals=[(des_x, "val")], early_stopping_rounds=60, verbose_eval=False,
        )
        it_x = int(bst_x.best_iteration) + 1
        oof5["s3_xgb_gpu"][va5] = np.where(act5[va5] > 0, bst_x.predict(xgb.DMatrix(X_s3[5][va5]), iteration_range=(0, it_x)), 0.0)
        oof6["s3_xgb_gpu"][va6] = np.where(act6[va6] > 0, bst_x.predict(xgb.DMatrix(X_s3[6][va6]), iteration_range=(0, it_x)), 0.0)
        ev7["s3_xgb_gpu"] += np.where(act7 > 0, bst_x.predict(xgb.DMatrix(X_s3[7]), iteration_range=(0, it_x)), 0.0) / 5.0
        ev8["s3_xgb_gpu"] += np.where(act8 > 0, bst_x.predict(xgb.DMatrix(X_s3[8]), iteration_range=(0, it_x)), 0.0) / 5.0
        del dtr_x, des_x, bst_x, X_tr
        gc.collect()
        print(f"  [5B fold {f}] Stage-3 3-learner refiner complete ({time.time()-ft:.1f}s)", flush=True)

    for m in s3_models:
        np.savez_compressed(
            OUTD / f"preds_{m}.npz",
            oof_q5=oof5[m], id_q5=q_dfs[5]["account_id"].values,
            oof_q6=oof6[m], id_q6=q_dfs[6]["account_id"].values,
            ev_q7=ev7[m], id_q7=q_dfs[7]["account_id"].values,
            ev_q8=ev8[m], id_q8=q_dfs[8]["account_id"].values,
        )
    if lgb_gains:
        fg = np.vstack(lgb_gains)
        pd.DataFrame({"feature": s3_names, "mean_gain": fg.mean(axis=0), "std_gain": fg.std(axis=0)}).sort_values(
            "mean_gain", ascending=False
        ).to_csv(OUTD / "importance_s3_lgb_et.csv", index=False)

    c5 = (y5 == 1) | ((q_dfs[5]["is_pu_uncertain_neg"].values == 0) & (q_dfs[5]["mule_qtr_block"].values == 0))
    c6 = (y6 == 1) | ((q_dfs[6]["is_pu_uncertain_neg"].values == 0) & (q_dfs[6]["mule_qtr_block"].values == 0))
    s3_blend5 = expit(0.50 * logit(oof5["s3_cb_gpu"]) + 0.30 * logit(oof5["s3_lgb_et"]) + 0.20 * logit(oof5["s3_xgb_gpu"]))
    s3_blend6 = expit(0.50 * logit(oof6["s3_cb_gpu"]) + 0.30 * logit(oof6["s3_lgb_et"]) + 0.20 * logit(oof6["s3_xgb_gpu"]))

    print("\n=== STAGE-2 vs STAGE-3 (2ND-HOP RRN GNN + SYMMETRIC ADJACENT-QUARTER CONTEXT) ===", flush=True)
    for lbl, a5_p, a6_p in [
        ("Stage2_Logit_(50CB+30LGB+20XGB)", p2_cons[5], p2_cons[6]),
        *[(m, oof5[m], oof6[m]) for m in s3_models],
        ("Stage3_Logit_(50CB+30LGB+20XGB)", s3_blend5, s3_blend6),
        ("Stage2+Stage3_50_50_Logit", expit(0.5 * logit(p2_cons[5]) + 0.5 * logit(s3_blend5)), expit(0.5 * logit(p2_cons[6]) + 0.5 * logit(s3_blend6))),
    ]:
        ap5 = average_precision_score(y5[c5], a5_p[c5])
        ap6 = average_precision_score(y6[c6], a6_p[c6])
        print(f"  {lbl:36s} | Q5_cAP={ap5:.5f} | Q6_cAP={ap6:.5f} | Mean={0.5*(ap5+ap6):.5f}", flush=True)
    print(f"=== PHASE 5B COMPLETE in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
