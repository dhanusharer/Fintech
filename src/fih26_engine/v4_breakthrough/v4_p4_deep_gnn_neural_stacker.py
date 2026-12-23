"""
v4 Phase 4: PU-Safe 2-Round Iterative All-Channel 5-Bank Directed RRN + Co-Payee + Device + Shared-IP
            + Identity-Sibling GNN Message Passing & 5-Learner GBDT + Neural MLP Meta-Stacker!

Strict Zero-Leakage & PU-Safety Architecture:
  - Combines ALL 12 diverse Stage-1 models (7 v3 + 5 v4 with Meridian CR->DR + All-Channel RRN + Track-B Money-Trail!).
  - Propagates strictly OOF/eval Stage-1 consensus over the UPGRADED All-Channel 5-Bank Directed RRN graph
    (`v4_rrn_edges_q{5..8}` — including Meridian's 150.5M exact CR/DR legs & Sahyadri's IMPS/NEFT legs!) + cached
    Co-Payee / Device / Shared-IP / Identity-Sibling graphs!
  - NEVER deletes `is_pu_uncertain_neg == 1` rows (weighted 0.20 throughout) and NEVER feeds `ph_lien`/`ph_alert`
    into Stage-2 -> zero spurious PU shortcuts!
  - Trains 5 genuinely diverse outer-fold Stage-2 learners:
      1. `v4_s2_xgb_gpu` (XGBoost GPU, aucpr ES)
      2. `v4_s2_cb_gpu`  (CatBoost GPU, depth=4)
      3. `v4_s2_lgb_et`  (LightGBM ExtraTrees, exact AP ES)
      4. `v4_s2_mlp`     (Neural MLPClassifier (128, 64) on StandardScaler + clipped logits — genuine non-tree diversity!)
      5. `v4_s2_lr`      (Regularized Logistic Meta-Anchor)
  - THEN performs a strictly SAME-QUARTER, PU-safe **Round-2 Iterative RRN GNN Refinement** (`v4_s3_rrn_gnn`)
    propagating Round-1 PU-safe Stage-2 posteriors 1 more hop over `v4_rrn_edges_q{5..8}` (zero cross-quarter leak!),
    verified strictly on BOTH Full-Population AP (zero hidden rows!) and Clean AP!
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src.fih26_engine.config import FEATURES_DIR, RANDOM_SEED
from src.fih26_engine.fih26_ap_sprint.build_quarterly_graph_and_enrich import excl_self_max
from src.fih26_engine.rank1_sprint.calibrate_pareto_and_submit import per_bank_fold_calibrate

V3_PANEL = FEATURES_DIR / "rank1_sprint" / "panel"
V3_OUTD = Path("output/fih26_rank1_sprint")
V4_FE = FEATURES_DIR / "v4_breakthrough"
OUTD = Path("output/fih26_v4")
OUTD.mkdir(parents=True, exist_ok=True)

V3_S1 = [
    "s1_lgb_et_v3", "s1_lgb_greedy_v3", "s1_cb_gpu_d7_v3",
    "s1_cb_gpu_rank_v3", "s1_xgb_gpu_v3", "s1_pure_behav_v3", "s1_bank_specialists",
]
V4_S1 = [
    "v4_lgb_et", "v4_cb_gpu_d7", "v4_lgb_greedy", "v4_xgb_gpu_d7", "v4_bank_specialists",
]

V3_CTX = [
    "q_active_txn_cnt", "q_pt_cr_ratio", "md_pt_3d_ratio", "md_cr_to_cash_2d_ratio",
    "u_near_zero_bal", "fpk_legit_d4_anchor", "d4_has_fd", "d4_has_mandate",
    "own_vpa_in_max_dp", "q_true_negreg_cp_cnt", "q_true_s5_scam_vpa_cnt",
    "q_true_d3_coerced_cnt", "q_r1_ecod_anom", "acct_age_at_qend_days",
]
V4_CTX = [
    "d2b_true_r1h_cnt", "d2b_true_r1h_amt_share", "d2b_true_crdr_amt_match_1h_cnt",
    "v4_rrn_relay_2d_ratio", "v4_rrn_hits_prod", "v4_rrn_in_imps_amt_log",
    "v4_rrn_in_hipt_amt_sh", "v4_rrn_in_max_pt", "v4_rrn_out_hipt_amt_sh",
    "v4_rrn_in_max_fpk", "v4_rrn_chain_pt",
    "tb_rx_max_score", "tb_rx_sum_score", "tb_rx_cnt50", "tb_rx_fraud_amt_share",
    "tb_rx_2hop_max_score", "tb_rx_2hop_sum_score", "tb_rx_2hop_amt_log", "tb_rx_2hop_cnt50",
    "tb_tx_max_score", "tb_rx_minus_tx_max",
]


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


def propagate_v4_allchannel_rrn(
    q: int,
    acct_map_df: pd.DataFrame,
    q_ids: np.ndarray,
    p_node: np.ndarray,
    p_behav: np.ndarray,
    prefix: str = "g4",
) -> pd.DataFrame:
    """Propagate strictly OOF/eval probabilities across ALL-CHANNEL 5-bank exact CR/DR RRN edges + identity siblings!"""
    n_accts = len(acct_map_df)
    acct_idx = pd.Series(np.arange(n_accts, dtype=np.int32), index=acct_map_df["account_id"].values)
    cl_all = acct_map_df["identity_cluster_id"].values.astype(np.int64)

    p_full = np.zeros(n_accts, dtype=np.float32)
    b_full = np.zeros(n_accts, dtype=np.float32)
    qi = pd.Series(q_ids).map(acct_idx).dropna()
    qri = qi.values.astype(np.int32)
    p_full[qri] = np.nan_to_num(p_node[qi.index.values], nan=0.0)
    b_full[qri] = np.nan_to_num(p_behav[qi.index.values], nan=0.0)

    p_gt25 = (p_full >= 0.25).astype(np.float32)
    p_gt60 = (p_full >= 0.60).astype(np.float32)

    def smax(idx_a, val_a):
        o = np.zeros(n_accts, dtype=np.float32)
        np.maximum.at(o, idx_a, val_a)
        return o

    ed = pd.read_parquet(V4_FE / f"v4_rrn_edges_q{q}.parquet")
    src = ed["src_idx"].values.astype(np.int32)
    dst = ed["dst_idx"].values.astype(np.int32)
    amt = np.clip(ed["amt"].values.astype(np.float32), 0.0, 1e11)
    in_amt = np.clip(ed["in_amt"].values.astype(np.float32), 0.0, 1e11)
    del ed

    G_in_bin = sparse.csr_matrix((np.ones(len(src), dtype=np.float32), (dst, src)), shape=(n_accts, n_accts))
    G_out_bin = G_in_bin.T.tocsr()
    G_in_amt = sparse.csr_matrix((amt, (dst, src)), shape=(n_accts, n_accts))
    G_out_amt = G_in_amt.T.tocsr()
    G_in_imps = sparse.csr_matrix((in_amt, (dst, src)), shape=(n_accts, n_accts))
    G_out_imps = G_in_imps.T.tocsr()

    in_tot = np.asarray(G_in_amt.sum(axis=1)).ravel().astype(np.float32)
    out_tot = np.asarray(G_out_amt.sum(axis=1)).ravel().astype(np.float32)
    in_itot = np.asarray(G_in_imps.sum(axis=1)).ravel().astype(np.float32)
    out_itot = np.asarray(G_out_imps.sum(axis=1)).ravel().astype(np.float32)

    in_max = smax(dst, p_full[src])
    in_sum = G_in_bin.dot(p_full).astype(np.float32)
    in_amtw = (G_in_amt.dot(p_full) / (in_tot + 1.0)).astype(np.float32)
    in_imps_amtw = (G_in_imps.dot(p_full) / (in_itot + 1.0)).astype(np.float32)
    in_c25 = G_in_bin.dot(p_gt25).astype(np.float32)
    in_c60 = G_in_bin.dot(p_gt60).astype(np.float32)
    in_max_b = smax(dst, b_full[src])

    out_max = smax(src, p_full[dst])
    out_sum = G_out_bin.dot(p_full).astype(np.float32)
    out_amtw = (G_out_amt.dot(p_full) / (out_tot + 1.0)).astype(np.float32)
    out_imps_amtw = (G_out_imps.dot(p_full) / (out_itot + 1.0)).astype(np.float32)
    out_c25 = G_out_bin.dot(p_gt25).astype(np.float32)
    out_c60 = G_out_bin.dot(p_gt60).astype(np.float32)
    out_max_b = smax(src, b_full[dst])

    # 2-hop directed propagation + reciprocal + identity siblings
    hop2_in = smax(dst, np.where(src != dst, in_max[src], 0.0))
    hop2_out = smax(src, np.where(src != dst, out_max[dst], 0.0))
    G_rec = G_in_bin.multiply(G_out_bin).tocoo()
    rec_max = smax(G_rec.row.astype(np.int32), p_full[G_rec.col.astype(np.int32)]) if G_rec.nnz > 0 else np.zeros(n_accts, dtype=np.float32)

    sib_max = excl_self_max(cl_all, p_full)
    sib_sum = (pd.Series(p_full).groupby(cl_all).transform("sum").values - p_full).astype(np.float32)
    del G_in_bin, G_out_bin, G_in_amt, G_out_amt, G_in_imps, G_out_imps, G_rec, src, dst, amt, in_amt

    pos = pd.Series(q_ids).map(acct_idx).values.astype(np.int32)
    return pd.DataFrame({
        f"{prefix}_in_max": in_max[pos],
        f"{prefix}_in_sum": in_sum[pos],
        f"{prefix}_in_amtw": in_amtw[pos],
        f"{prefix}_in_imps_amtw": in_imps_amtw[pos],
        f"{prefix}_in_c25": in_c25[pos],
        f"{prefix}_in_c60": in_c60[pos],
        f"{prefix}_in_max_b": in_max_b[pos],
        f"{prefix}_out_max": out_max[pos],
        f"{prefix}_out_sum": out_sum[pos],
        f"{prefix}_out_amtw": out_amtw[pos],
        f"{prefix}_out_imps_amtw": out_imps_amtw[pos],
        f"{prefix}_out_c25": out_c25[pos],
        f"{prefix}_out_c60": out_c60[pos],
        f"{prefix}_out_max_b": out_max_b[pos],
        f"{prefix}_2hop_in": hop2_in[pos],
        f"{prefix}_2hop_out": hop2_out[pos],
        f"{prefix}_chain": (in_max[pos] * out_max[pos]).astype(np.float32),
        f"{prefix}_max_either": np.maximum(in_max[pos], out_max[pos]).astype(np.float32),
        f"{prefix}_recip_max": rec_max[pos],
        f"{prefix}_sib_max": sib_max[pos],
        f"{prefix}_sib_sum": sib_sum[pos],
    })


def train_5learner_stack(
    tag: str,
    X_dict: dict[int, np.ndarray],
    names: list[str],
    q_dfs: dict[int, pd.DataFrame],
    p_ref: dict[int, np.ndarray],
    include_mlp: bool = True,
    seed_off: int = 0,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    y5, y6 = q_dfs[5]["y_target"].values.astype(np.int8), q_dfs[6]["y_target"].values.astype(np.int8)
    f5, f6 = q_dfs[5]["fold_id"].values.astype(np.int8), q_dfs[6]["fold_id"].values.astype(np.int8)
    pu5, pu6 = q_dfs[5]["is_pu_uncertain_neg"].values.astype(np.int8), q_dfs[6]["is_pu_uncertain_neg"].values.astype(np.int8)
    act5, act6 = q_dfs[5]["q_active_txn_cnt"].values, q_dfs[6]["q_active_txn_cnt"].values
    act7, act8 = q_dfs[7]["q_active_txn_cnt"].values, q_dfs[8]["q_active_txn_cnt"].values

    # PU-SAFE mask: NEVER delete is_pu_uncertain_neg==1! Keep weighted 0.20!
    fit_ok5 = (act5 > 0) & ((y5 == 1) | (q_dfs[5]["mule_qtr_block"].values == 0))
    fit_ok6 = (act6 > 0) & ((y6 == 1) | (q_dfs[6]["mule_qtr_block"].values == 0))

    rng = np.random.default_rng(RANDOM_SEED + 404 + seed_off)
    keep5 = fit_ok5 & ((y5 == 1) | (p_ref[5] >= 0.001) | (pu5 == 1) | (rng.random(len(y5)) < 0.25))
    keep6 = fit_ok6 & ((y6 == 1) | (p_ref[6] >= 0.001) | (pu6 == 1) | (rng.random(len(y6)) < 0.25))
    w_base5 = np.where((y5 == 0) & (pu5 == 1), 0.20, np.where((y5 == 0) & (p_ref[5] < 0.001), 4.0, 1.0)).astype(np.float32)
    w_base6 = np.where((y6 == 0) & (pu6 == 1), 0.20, np.where((y6 == 0) & (p_ref[6] < 0.001), 4.0, 1.0)).astype(np.float32)

    learners = [f"{tag}_xgb_gpu", f"{tag}_cb_gpu", f"{tag}_lgb_et", f"{tag}_lr"]
    if include_mlp:
        learners.append(f"{tag}_mlp")

    oof5 = {m: np.zeros(len(y5), dtype=np.float32) for m in learners}
    oof6 = {m: np.zeros(len(y6), dtype=np.float32) for m in learners}
    ev7 = {m: np.zeros(len(act7), dtype=np.float32) for m in learners}
    ev8 = {m: np.zeros(len(act8), dtype=np.float32) for m in learners}

    lr_idx = [i for i, n in enumerate(names) if n.startswith(("l_", "g4_in_max", "g4_out_max", "g5_in_max", "g5_out_max", "g2_copay_max", "g2_dev_max", "bk_", "tb_rx_max", "tb_rx_minus"))]
    lgb_gains = []

    for f in range(5):
        ft = time.time()
        tr5, tr6 = keep5 & (f5 != f), keep6 & (f6 != f)
        va5, va6 = f5 == f, f6 == f
        X_tr = np.vstack([X_dict[5][tr5], X_dict[6][tr6]])
        y_tr = np.concatenate([y5[tr5], y6[tr6]])
        w_tr = np.concatenate([w_base5[tr5], w_base6[tr6]])
        cl_tr = np.concatenate([q_dfs[5].loc[tr5, "identity_cluster_id"].values, q_dfs[6].loc[tr6, "identity_cluster_id"].values])
        es_m = ((cl_tr * 2654435761) % 100) < 15

        # 1. XGBoost GPU (aucpr ES)
        dtr_x = xgb.DMatrix(X_tr[~es_m], label=y_tr[~es_m], weight=w_tr[~es_m])
        des_x = xgb.DMatrix(X_tr[es_m], label=y_tr[es_m])
        bst_x = xgb.train(
            {
                "tree_method": "gpu_hist", "objective": "binary:logistic", "eval_metric": "aucpr",
                "learning_rate": 0.028, "max_depth": 4, "min_child_weight": 45.0,
                "subsample": 0.80, "colsample_bytree": 0.60, "reg_alpha": 3.0, "reg_lambda": 25.0,
                "seed": RANDOM_SEED + 7300 + seed_off + f,
            },
            dtr_x, num_boost_round=900, evals=[(des_x, "val")], early_stopping_rounds=65, verbose_eval=False,
        )
        it_x = int(bst_x.best_iteration) + 1
        m_x = f"{tag}_xgb_gpu"
        oof5[m_x][va5] = np.where(act5[va5] > 0, bst_x.predict(xgb.DMatrix(X_dict[5][va5]), iteration_range=(0, it_x)), 0.0)
        oof6[m_x][va6] = np.where(act6[va6] > 0, bst_x.predict(xgb.DMatrix(X_dict[6][va6]), iteration_range=(0, it_x)), 0.0)
        ev7[m_x] += np.where(act7 > 0, bst_x.predict(xgb.DMatrix(X_dict[7]), iteration_range=(0, it_x)), 0.0) / 5.0
        ev8[m_x] += np.where(act8 > 0, bst_x.predict(xgb.DMatrix(X_dict[8]), iteration_range=(0, it_x)), 0.0) / 5.0
        del dtr_x, des_x, bst_x

        # 2. CatBoost GPU (depth=4)
        ptr = Pool(X_tr[~es_m], y_tr[~es_m], weight=w_tr[~es_m])
        pes = Pool(X_tr[es_m], y_tr[es_m], weight=w_tr[es_m])
        cb = CatBoostClassifier(
            iterations=1500, learning_rate=0.032, depth=4, l2_leaf_reg=25.0,
            border_count=128, task_type="GPU", gpu_ram_part=0.65, eval_metric="Logloss", metric_period=40,
            random_seed=RANDOM_SEED + 7400 + seed_off + f, verbose=0,
        )
        cb.fit(ptr, eval_set=pes, early_stopping_rounds=95, verbose=False)
        m_c = f"{tag}_cb_gpu"
        oof5[m_c][va5] = np.where(act5[va5] > 0, cb.predict_proba(X_dict[5][va5])[:, 1], 0.0)
        oof6[m_c][va6] = np.where(act6[va6] > 0, cb.predict_proba(X_dict[6][va6])[:, 1], 0.0)
        ev7[m_c] += np.where(act7 > 0, cb.predict_proba(X_dict[7])[:, 1], 0.0) / 5.0
        ev8[m_c] += np.where(act8 > 0, cb.predict_proba(X_dict[8])[:, 1], 0.0) / 5.0
        del ptr, pes, cb

        # 3. LightGBM ExtraTrees (depth=4, exact AP ES)
        dtr = lgb.Dataset(X_tr[~es_m], y_tr[~es_m], weight=w_tr[~es_m], free_raw_data=True)
        des = lgb.Dataset(X_tr[es_m], y_tr[es_m], reference=dtr, free_raw_data=True)
        bst_l = lgb.train(
            dict(
                objective="binary", metric="None", max_bin=127, learning_rate=0.028,
                max_depth=4, num_leaves=15, min_data_in_leaf=80, extra_trees=True,
                feature_fraction=0.60, bagging_fraction=0.80, bagging_freq=1,
                lambda_l1=3.0, lambda_l2=25.0, num_threads=10, verbose=-1,
                seed=RANDOM_SEED + 7500 + seed_off + f,
            ),
            dtr, num_boost_round=800, valid_sets=[des],
            feval=make_fast_ap_feval(eval_every=15),
            callbacks=[lgb.early_stopping(65, first_metric_only=True, verbose=False)],
        )
        it_l = max(int(bst_l.best_iteration or 150), 50)
        lgb_gains.append(bst_l.feature_importance("gain", iteration=it_l))
        m_l = f"{tag}_lgb_et"
        oof5[m_l][va5] = np.where(act5[va5] > 0, bst_l.predict(X_dict[5][va5], num_iteration=it_l), 0.0)
        oof6[m_l][va6] = np.where(act6[va6] > 0, bst_l.predict(X_dict[6][va6], num_iteration=it_l), 0.0)
        ev7[m_l] += np.where(act7 > 0, bst_l.predict(X_dict[7], num_iteration=it_l), 0.0) / 5.0
        ev8[m_l] += np.where(act8 > 0, bst_l.predict(X_dict[8], num_iteration=it_l), 0.0) / 5.0
        del dtr, des, bst_l

        # 4. Regularized Logistic Meta-Anchor
        m_r = f"{tag}_lr"
        X_tr_lr = np.clip(np.nan_to_num(X_tr[:, lr_idx], nan=0.0), -20.0, 20.0)
        clf = LogisticRegression(C=0.20, max_iter=300).fit(X_tr_lr, y_tr, sample_weight=w_tr)
        oof5[m_r][va5] = np.where(act5[va5] > 0, clf.predict_proba(np.clip(np.nan_to_num(X_dict[5][va5][:, lr_idx], nan=0.0), -20, 20))[:, 1], 0.0)
        oof6[m_r][va6] = np.where(act6[va6] > 0, clf.predict_proba(np.clip(np.nan_to_num(X_dict[6][va6][:, lr_idx], nan=0.0), -20, 20))[:, 1], 0.0)
        ev7[m_r] += np.where(act7 > 0, clf.predict_proba(np.clip(np.nan_to_num(X_dict[7][:, lr_idx], nan=0.0), -20, 20))[:, 1], 0.0) / 5.0
        ev8[m_r] += np.where(act8 > 0, clf.predict_proba(np.clip(np.nan_to_num(X_dict[8][:, lr_idx], nan=0.0), -20, 20))[:, 1], 0.0) / 5.0

        # 5. Neural MLPClassifier (128, 64) on standardized features (exact PU-ratio stratified sampling!)
        if include_mlp:
            m_n = f"{tag}_mlp"
            scaler = StandardScaler()
            X_tr_n = scaler.fit_transform(np.clip(np.nan_to_num(X_tr, nan=0.0), -30.0, 30.0))
            rng_m = np.random.default_rng(RANDOM_SEED + 7600 + seed_off + f)
            u_m = rng_m.random(len(y_tr))
            # Exact PU equivalence: 100% pos, 100% hard clean neg (w=1), 20% PU uncertain neg (w=0.20), 25% easy clean neg (w=4)!
            mlp_m = (y_tr == 1) | ((w_tr == 1.0) & (y_tr == 0)) | ((w_tr < 0.5) & (u_m < 0.20)) | ((w_tr > 2.0) & (u_m < 0.25))
            mlp = MLPClassifier(
                hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-2,
                batch_size=512, learning_rate_init=1e-3, max_iter=25,
                early_stopping=True, validation_fraction=0.12, n_iter_no_change=5,
                random_state=RANDOM_SEED + 7600 + seed_off + f,
            )
            mlp.fit(X_tr_n[mlp_m], y_tr[mlp_m])

            def pred_mlp(M):
                Mn = scaler.transform(np.clip(np.nan_to_num(M, nan=0.0), -30.0, 30.0))
                out_p = np.zeros(len(Mn), dtype=np.float32)
                for i0 in range(0, len(Mn), 250_000):
                    out_p[i0:i0 + 250_000] = mlp.predict_proba(Mn[i0:i0 + 250_000])[:, 1].astype(np.float32)
                return out_p

            oof5[m_n][va5] = np.where(act5[va5] > 0, pred_mlp(X_dict[5][va5]), 0.0)
            oof6[m_n][va6] = np.where(act6[va6] > 0, pred_mlp(X_dict[6][va6]), 0.0)
            ev7[m_n] += np.where(act7 > 0, pred_mlp(X_dict[7]), 0.0) / 5.0
            ev8[m_n] += np.where(act8 > 0, pred_mlp(X_dict[8]), 0.0) / 5.0
            del X_tr_n, mlp, scaler

        del X_tr, X_tr_lr
        gc.collect()
        print(f"  [{tag} fold {f}] all {len(learners)} learners complete ({time.time()-ft:.1f}s)", flush=True)

    for m in learners:
        np.savez_compressed(
            OUTD / f"preds_{m}.npz",
            oof_q5=oof5[m], id_q5=q_dfs[5]["account_id"].values,
            oof_q6=oof6[m], id_q6=q_dfs[6]["account_id"].values,
            ev_q7=ev7[m], id_q7=q_dfs[7]["account_id"].values,
            ev_q8=ev8[m], id_q8=q_dfs[8]["account_id"].values,
        )
    if lgb_gains:
        fg = np.vstack(lgb_gains)
        pd.DataFrame({"feature": names, "mean_gain": fg.mean(axis=0), "std_gain": fg.std(axis=0)}).sort_values(
            "mean_gain", ascending=False
        ).to_csv(OUTD / f"importance_{tag}_lgb_et.csv", index=False)

    # Log FULL-POP & CLEAN AP
    a5_m = (y5 == 1) | (q_dfs[5]["mule_qtr_block"].values == 0)
    a6_m = (y6 == 1) | (q_dfs[6]["mule_qtr_block"].values == 0)
    c5 = a5_m & ((y5 == 1) | (pu5 == 0))
    c6 = a6_m & ((y6 == 1) | (pu6 == 0))
    print(f"\n=== [{tag}] FULL-POPULATION & CLEAN SINGLE-QUARTER AP ===", flush=True)
    for m in learners:
        f5p, f6p = average_precision_score(y5[a5_m], oof5[m][a5_m]), average_precision_score(y6[a6_m], oof6[m][a6_m])
        c5p, c6p = average_precision_score(y5[c5], oof5[m][c5]), average_precision_score(y6[c6], oof6[m][c6])
        print(f"  {m:22s} | FULL_POP Q5={f5p:.5f} Q6={f6p:.5f} M={0.5*(f5p+f6p):.5f} | CLEAN Q5={c5p:.5f} Q6={c6p:.5f} M={0.5*(c5p+c6p):.5f}", flush=True)
    return oof5, oof6, ev7, ev8


def main():
    t0 = time.time()
    print("=== v4 PHASE 4: PU-SAFE 2-ROUND ALL-CHANNEL RRN GNN + 5-LEARNER GBDT/NEURAL STACKER ===", flush=True)

    meta_cols = ["account_id", "bank_id", "identity_cluster_id", "fold_id", "mule_qtr_block", "is_pu_uncertain_neg", "y_target"]
    q_dfs = {}
    v4_ctx_dfs = {}
    v3_g2_dfs = {}
    for q in (5, 6, 7, 8):
        q_dfs[q] = pd.read_parquet(V3_PANEL / f"Q{q}_full.parquet", columns=meta_cols + V3_CTX)
        ids = q_dfs[q]["account_id"].values
        p1 = pd.read_parquet(V4_FE / f"v4_p1_feats_q{q}.parquet").set_index("account_id").reindex(ids)
        p2 = pd.read_parquet(V4_FE / f"v4_tb_trail_q{q}.parquet").set_index("account_id").reindex(ids)
        v4_ctx_dfs[q] = pd.concat([p1.reset_index(drop=True), p2.reset_index(drop=True)], axis=1)[V4_CTX].astype(np.float32)
        # Reuse cached v3 Stage-2 co-payee, device & shared-IP graph features (saves 7 min!)
        v3_g2_dfs[q] = pd.read_parquet(V3_OUTD / f"stage2_graph_feats_q{q}.parquet")[
            ["g2_copay_mean_p1", "g2_copay_max_p1", "g2_copay_c25_mean", "g2_dev_mean_p1", "g2_dev_max_p1", "g2_ip_max_p1"]
        ].astype(np.float32)

    # Load ALL 12 Stage-1 models (7 v3 + 5 v4)!
    s1 = {q: {} for q in (5, 6, 7, 8)}
    for folder, mlist in [(V3_OUTD, V3_S1), (OUTD, V4_S1)]:
        for m in mlist:
            z = np.load(folder / f"preds_{m}.npz", allow_pickle=True)
            for q, pk, ik in [(5, "oof_q5", "id_q5"), (6, "oof_q6", "id_q6"), (7, "ev_q7", "id_q7"), (8, "ev_q8", "id_q8")]:
                s1[q][m] = pd.Series(z[pk].astype(np.float32), index=z[ik]).reindex(q_dfs[q]["account_id"].values).fillna(0.0).values

    all_s1 = V4_S1 + V3_S1
    # Weighted Stage-1 consensus emphasizing our strongest v4 models (Meridian 0.600 + Deccan 0.442 + Track-B 2-hop!)
    w_s1 = {
        "v4_cb_gpu_d7": 0.24, "v4_lgb_et": 0.22, "v4_lgb_greedy": 0.18, "v4_bank_specialists": 0.12, "v4_xgb_gpu_d7": 0.02,
        "s1_lgb_et_v3": 0.07, "s1_cb_gpu_d7_v3": 0.06, "s1_lgb_greedy_v3": 0.03, "s1_bank_specialists": 0.02, "s1_pure_behav_v3": 0.04,
    }
    p1_cons = {q: sum(w * s1[q][m] for m, w in w_s1.items()).astype(np.float32) for q in (5, 6, 7, 8)}
    p1_behav = {q: s1[q]["s1_pure_behav_v3"].astype(np.float32) for q in (5, 6, 7, 8)}

    # Fold-isolated per-bank calibrated Stage-1 posteriors -> bank-aligned cross-bank RRN message passing!
    c1_5, c1_6, c1_7, c1_8 = per_bank_fold_calibrate(
        p1_cons[5], p1_cons[6], p1_cons[7], p1_cons[8], q_dfs[5], q_dfs[6], q_dfs[7], q_dfs[8], iso_weight=0.10
    )
    p1_cal = {5: c1_5.astype(np.float32), 6: c1_6.astype(np.float32), 7: c1_7.astype(np.float32), 8: c1_8.astype(np.float32)}

    # Round-1 All-Channel 5-Bank Directed RRN Graph Message Passing (using bank-aligned posteriors!)
    acct_map_df = pd.read_parquet(FEATURES_DIR / "account_master_folds.parquet", columns=["account_id", "identity_cluster_id"])
    g4 = {q: propagate_v4_allchannel_rrn(q, acct_map_df, q_dfs[q]["account_id"].values, p1_cal[q], p1_behav[q], prefix="g4") for q in (5, 6, 7, 8)}
    print(f"[v4-4A] Round-1 bank-aligned all-channel 5-bank RRN message passing built ({time.time()-t0:.1f}s)", flush=True)

    banks = sorted(np.unique(q_dfs[5]["bank_id"].values))

    def build_r1_X(q: int) -> tuple[np.ndarray, list[str]]:
        p_mat = np.column_stack([s1[q][m] for m in all_s1]).astype(np.float32)
        l_mat = np.column_stack([logit(s1[q][m]) for m in all_s1]).astype(np.float32)
        agg = np.column_stack([
            p1_cons[q], logit(p1_cons[q]), p1_cal[q], logit(p1_cal[q]),
            p_mat[:, [0, 1, 2, 4]].mean(axis=1), p_mat[:, 5:].mean(axis=1),
            p_mat.max(axis=1), p_mat.min(axis=1), p_mat.std(axis=1),
        ]).astype(np.float32)
        agg_n = ["s1_cons_p", "s1_cons_l", "s1_cal_p", "s1_cal_l", "v4_s1_mean", "v3_s1_mean", "s1_max_p", "s1_min_p", "s1_std_p"]
        g_df = g4[q]
        syn = np.column_stack([
            p1_cons[q] * g_df["g4_in_max"].values,
            p1_cons[q] * g_df["g4_out_max"].values,
            p1_cons[q] * v3_g2_dfs[q]["g2_copay_max_p1"].values,
            p1_cons[q] * g_df["g4_sib_max"].values,
            p1_cons[q] * v4_ctx_dfs[q]["tb_rx_max_score"].values,
        ]).astype(np.float32)
        syn_n = ["r1_own_x_in", "r1_own_x_out", "r1_own_x_copay", "r1_own_x_sib", "r1_own_x_tb_rx"]
        bk_mat = np.column_stack([(q_dfs[q]["bank_id"].values == bk).astype(np.float32) for bk in banks])
        X = np.hstack([
            p_mat, l_mat, agg, g_df.to_numpy(np.float32), v3_g2_dfs[q].to_numpy(np.float32),
            syn, bk_mat, q_dfs[q][V3_CTX].to_numpy(np.float32), v4_ctx_dfs[q].to_numpy(np.float32),
        ]).astype(np.float32)
        names = (
            [f"p_{m}" for m in all_s1] + [f"l_{m}" for m in all_s1] + agg_n
            + list(g_df.columns) + list(v3_g2_dfs[q].columns) + syn_n
            + [f"bk_{bk}" for bk in banks] + V3_CTX + V4_CTX
        )
        return X, names

    X_r1 = {}
    r1_names = None
    for q in (5, 6, 7, 8):
        X_r1[q], r1_names = build_r1_X(q)
    print(f"[v4-4B] Round-1 Stage-2 matrix ready: {len(r1_names)} features per quarter", flush=True)

    o5_1, o6_1, e7_1, e8_1 = train_5learner_stack("v4_s2", X_r1, r1_names, q_dfs, p1_cons, include_mlp=True, seed_off=0)

    # Round-2 PU-Safe SAME-QUARTER Iterative All-Channel RRN GNN Refinement!
    p2_cons = {
        5: (0.30 * o5_1["v4_s2_xgb_gpu"] + 0.25 * o5_1["v4_s2_cb_gpu"] + 0.25 * o5_1["v4_s2_lgb_et"] + 0.10 * o5_1["v4_s2_mlp"] + 0.10 * o5_1["v4_s2_lr"]).astype(np.float32),
        6: (0.30 * o6_1["v4_s2_xgb_gpu"] + 0.25 * o6_1["v4_s2_cb_gpu"] + 0.25 * o6_1["v4_s2_lgb_et"] + 0.10 * o6_1["v4_s2_mlp"] + 0.10 * o6_1["v4_s2_lr"]).astype(np.float32),
        7: (0.30 * e7_1["v4_s2_xgb_gpu"] + 0.25 * e7_1["v4_s2_cb_gpu"] + 0.25 * e7_1["v4_s2_lgb_et"] + 0.10 * e7_1["v4_s2_mlp"] + 0.10 * e7_1["v4_s2_lr"]).astype(np.float32),
        8: (0.30 * e8_1["v4_s2_xgb_gpu"] + 0.25 * e8_1["v4_s2_cb_gpu"] + 0.25 * e8_1["v4_s2_lgb_et"] + 0.10 * e8_1["v4_s2_mlp"] + 0.10 * e8_1["v4_s2_lr"]).astype(np.float32),
    }
    c2_5, c2_6, c2_7, c2_8 = per_bank_fold_calibrate(
        p2_cons[5], p2_cons[6], p2_cons[7], p2_cons[8], q_dfs[5], q_dfs[6], q_dfs[7], q_dfs[8], iso_weight=0.10
    )
    p2_cal = {5: c2_5.astype(np.float32), 6: c2_6.astype(np.float32), 7: c2_7.astype(np.float32), 8: c2_8.astype(np.float32)}
    g5 = {q: propagate_v4_allchannel_rrn(q, acct_map_df, q_dfs[q]["account_id"].values, p2_cal[q], p1_behav[q], prefix="g5") for q in (5, 6, 7, 8)}
    print(f"[v4-4C] Round-2 PU-safe bank-aligned iterative RRN message passing built ({time.time()-t0:.1f}s)", flush=True)

    r1_m_list = ["v4_s2_xgb_gpu", "v4_s2_cb_gpu", "v4_s2_lgb_et", "v4_s2_mlp", "v4_s2_lr"]
    r1_preds = {5: o5_1, 6: o6_1, 7: e7_1, 8: e8_1}

    def build_r2_X(q: int) -> tuple[np.ndarray, list[str]]:
        p2m = np.column_stack([r1_preds[q][m] for m in r1_m_list]).astype(np.float32)
        l2m = np.column_stack([logit(r1_preds[q][m]) for m in r1_m_list]).astype(np.float32)
        p1m = np.column_stack([p1_cons[q], logit(p1_cons[q]), p2_cons[q], logit(p2_cons[q])]).astype(np.float32)
        g5_df = g5[q]
        syn2 = np.column_stack([
            p2_cons[q] * g5_df["g5_in_max"].values,
            p2_cons[q] * g5_df["g5_out_max"].values,
            p2_cons[q] * g5_df["g5_sib_max"].values,
            g5_df["g5_in_max"].values - g4[q]["g4_in_max"].values,
            g5_df["g5_out_max"].values - g4[q]["g4_out_max"].values,
        ]).astype(np.float32)
        bk_mat = np.column_stack([(q_dfs[q]["bank_id"].values == bk).astype(np.float32) for bk in banks])
        X = np.hstack([
            p2m, l2m, p1m, g5_df.to_numpy(np.float32), v3_g2_dfs[q].to_numpy(np.float32),
            syn2, bk_mat, q_dfs[q][V3_CTX].to_numpy(np.float32), v4_ctx_dfs[q].to_numpy(np.float32),
        ]).astype(np.float32)
        names = (
            [f"p_{m}" for m in r1_m_list] + [f"l_{m}" for m in r1_m_list]
            + ["p_s1c", "l_s1c", "p_s2c", "l_s2c"]
            + list(g5_df.columns) + list(v3_g2_dfs[q].columns)
            + ["r2_own_x_in", "r2_own_x_out", "r2_own_x_sib", "r2_din", "r2_dout"]
            + [f"bk_{bk}" for bk in banks] + V3_CTX + V4_CTX
        )
        return X, names

    X_r2 = {}
    r2_names = None
    for q in (5, 6, 7, 8):
        X_r2[q], r2_names = build_r2_X(q)
    print(f"[v4-4D] Round-2 PU-safe GNN refiner matrix ready: {len(r2_names)} features", flush=True)
    train_5learner_stack("v4_s3", X_r2, r2_names, q_dfs, p2_cons, include_mlp=False, seed_off=500)
    print(f"=== v4 PHASE 4 COMPLETE in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
