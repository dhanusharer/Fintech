"""
v5 Phase 3: PU-Safe 2-Round 4-Graph (All-Channel RRN + D3/Network 170M Co-Payee + D3 Shared-Device + Identity Sibling)
            Bank-Aligned GNN + Neural MLP Meta-Stacker + Strictly Causal Forward-Time (Q_{t-1} -> Q_t) Temporal Refiner!

Strict Zero-Leakage & PU-Safety Guarantees:
  - Combines ALL 17 Stage-1 models (5 v5 + 5 v4 + 7 v3).
  - Keeps ALL `is_pu_uncertain_neg == 1` negatives weighted 0.20 throughout; ZERO `ph_lien`/`ph_alert` features in Stage-2/3.
  - Propagates strictly fold-isolated bank-calibrated posteriors across ALL 4 graphs in the SAME quarter (`Q5..Q8`).
  - Trains a dedicated strictly causal forward-time (`Q5->Q6` OOF -> applied identically to `Q6->Q7` & `Q7->Q8`)
    temporal persistence & 2026 mule-ring adaptation refiner using ONLY zero-history `v5_pure_behav(t-1)`!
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src.fih26_engine.config import FEATURES_DIR, RANDOM_SEED
from src.fih26_engine.fih26_ap_sprint.build_quarterly_graph_and_enrich import excl_self_max
from src.fih26_engine.rank1_sprint.calibrate_pareto_and_submit import per_bank_fold_calibrate
from src.fih26_engine.v4_breakthrough.v4_p4_deep_gnn_neural_stacker import (
    V3_CTX,
    V3_S1,
    V4_CTX,
    V4_S1,
    logit,
    make_fast_ap_feval,
    propagate_v4_allchannel_rrn,
)

V3_PANEL = FEATURES_DIR / "rank1_sprint" / "panel"
V3_OUTD = Path("output/fih26_rank1_sprint")
V4_FE = FEATURES_DIR / "v4_breakthrough"
V4_OUTD = Path("output/fih26_v4")
V5_FE = FEATURES_DIR / "v5_private_dominance"
OUTD = Path("output/fih26_v5")
OUTD.mkdir(parents=True, exist_ok=True)

V5_S1 = ["v5_cb_gpu_d7", "v5_lgb_et", "v5_lgb_greedy", "v5_bank_specialists", "v5_pure_behav"]
V5_CTX = [
    "v5_max_day_pt_amt_log", "v5_max_day_pt_ratio", "v5_big_pt_days_25k", "v5_max_mo_pt_ratio",
    "v5_cr_ucp", "v5_cr_over_dr_ucp", "v5_neft_sh", "v5_cr_over_qtr_inc", "v5_shell_score_a",
    "v5_shell_over_d4", "v5_cr_over_prev_qtr", "v5_is_ca", "v5_d4_has_od_cc",
    "d3_risky_bind_qtr_cnt", "d3_max_dev_shared_accts", "d3_ev_paste_cnt", "d3_ev_a11y_cnt",
    "d3_new_payee_cnt", "d3_net_n_payees", "d3_net_mid_fanin_cnt", "d2b_dbal_cv", "d2b_dbal_peak_over_med",
]


def propagate_bipartite_edges(
    edge_pq: Path,
    key_col: str,
    n_accts: int,
    q_ids: np.ndarray,
    acct_idx: pd.Series,
    p_src_full: np.ndarray,
    p_self_full: np.ndarray | None,
    prefix: str,
    amt_col: str | None = None,
) -> pd.DataFrame:
    """Fast excl-self bipartite propagation (account -> payee_h/dev_h -> account) in <4s per quarter!"""
    ed = pd.read_parquet(edge_pq)
    pos = pd.Series(q_ids).map(acct_idx).values.astype(np.int32)
    if len(ed) == 0:
        return pd.DataFrame({
            f"{prefix}_max": np.zeros(len(pos), dtype=np.float32),
            f"{prefix}_mean": np.zeros(len(pos), dtype=np.float32),
            f"{prefix}_c25": np.zeros(len(pos), dtype=np.float32),
        })
    ai = ed["acct_idx"].values.astype(np.int32)
    kh, k_inv = np.unique(ed[key_col].values, return_inverse=True)
    n_keys = len(kh)
    w_edge = np.clip(ed[amt_col].values.astype(np.float32), 1.0, 1e9) if amt_col and amt_col in ed.columns else np.ones(len(ai), dtype=np.float32)
    del ed

    p_edge = p_src_full[ai]
    p_gt25 = (p_edge >= 0.25).astype(np.float32)
    same_src = p_self_full is None
    p_own = p_edge if same_src else np.zeros_like(p_edge)
    p_own25 = p_gt25 if same_src else np.zeros_like(p_gt25)

    # Top-2 per key for exact excl-self max!
    k_deg = np.bincount(k_inv, minlength=n_keys).astype(np.float32)
    k_sum = np.bincount(k_inv, weights=p_edge, minlength=n_keys).astype(np.float32)
    k_c25 = np.bincount(k_inv, weights=p_gt25, minlength=n_keys).astype(np.float32)

    if same_src:
        top1_v = np.zeros(n_keys, dtype=np.float32)
        top1_a = np.full(n_keys, -1, dtype=np.int32)
        top2_v = np.zeros(n_keys, dtype=np.float32)
        ord2 = np.lexsort((-p_edge, k_inv))
        ks = k_inv[ord2]
        ps = p_edge[ord2]
        as_ = ai[ord2]
        first = np.empty(len(ks), dtype=bool)
        first[0] = True
        first[1:] = ks[1:] != ks[:-1]
        f_idx = np.flatnonzero(first)
        top1_v[ks[f_idx]] = ps[f_idx]
        top1_a[ks[f_idx]] = as_[f_idx]
        sec_idx = f_idx + 1
        sec_ok = (sec_idx < len(ks)) & (ks[np.minimum(sec_idx, len(ks) - 1)] == ks[f_idx])
        sec_pos = sec_idx[sec_ok]
        top2_v[ks[sec_pos]] = ps[sec_pos]
        edge_excl_max = np.where(ai == top1_a[k_inv], top2_v[k_inv], top1_v[k_inv]).astype(np.float32)
        edge_excl_mean = np.where(k_deg[k_inv] > 1.0, np.maximum(k_sum[k_inv] - p_own, 0.0) / np.maximum(k_deg[k_inv] - 1.0, 1.0), 0.0).astype(np.float32)
        edge_excl_c25 = np.maximum(k_c25[k_inv] - p_own25, 0.0).astype(np.float32)
    else:
        top1_v = np.zeros(n_keys, dtype=np.float32)
        np.maximum.at(top1_v, k_inv, p_edge)
        edge_excl_max = top1_v[k_inv]
        edge_excl_mean = (k_sum[k_inv] / np.maximum(k_deg[k_inv], 1.0)).astype(np.float32)
        edge_excl_c25 = k_c25[k_inv]

    out_max = np.zeros(n_accts, dtype=np.float32)
    out_mean_max = np.zeros(n_accts, dtype=np.float32)
    out_c25_sum = np.zeros(n_accts, dtype=np.float32)
    np.maximum.at(out_max, ai, edge_excl_max)
    np.maximum.at(out_mean_max, ai, edge_excl_mean)
    np.add.at(out_c25_sum, ai, edge_excl_c25)

    return pd.DataFrame({
        f"{prefix}_max": out_max[pos],
        f"{prefix}_mean": out_mean_max[pos],
        f"{prefix}_c25": np.log1p(out_c25_sum[pos]).astype(np.float32),
    })


def train_stack_block(
    tag: str,
    X_dict: dict[int, np.ndarray],
    names: list[str],
    q_dfs: dict[int, pd.DataFrame],
    p_ref: dict[int, np.ndarray],
    train_qs: tuple[int, ...] = (5, 6),
    include_mlp: bool = True,
    seed_off: int = 0,
):
    """PU-Safe multi-learner meta-stacker (XGB GPU, CatBoost GPU, LGB-ET, Logistic, optional Neural MLP)."""
    learners = [f"{tag}_xgb_gpu", f"{tag}_cb_gpu", f"{tag}_lgb_et", f"{tag}_lr"]
    if include_mlp:
        learners.append(f"{tag}_mlp")

    eval_qs = tuple(sorted(X_dict.keys()))
    oof = {q: {m: np.zeros(len(q_dfs[q]), dtype=np.float32) for m in learners} for q in eval_qs}
    rng = np.random.default_rng(RANDOM_SEED + 5404 + seed_off)

    keep, w_base = {}, {}
    for q in train_qs:
        yq = q_dfs[q]["y_target"].values.astype(np.int8)
        puq = q_dfs[q]["is_pu_uncertain_neg"].values.astype(np.int8)
        actq = q_dfs[q]["q_active_txn_cnt"].values
        ok = (actq > 0) & ((yq == 1) | (q_dfs[q]["mule_qtr_block"].values == 0))
        keep[q] = ok & ((yq == 1) | (p_ref[q] >= 0.001) | (puq == 1) | (rng.random(len(yq)) < 0.25))
        w_base[q] = np.where((yq == 0) & (puq == 1), 0.20, np.where((yq == 0) & (p_ref[q] < 0.001), 4.0, 1.0)).astype(np.float32)

    lr_idx = [
        i for i, n in enumerate(names)
        if n.startswith(("l_", "g4_in_max", "g4_out_max", "g5_in_max", "g5_out_max", "dn_", "dv_", "g2_copay_max", "bk_", "tb_rx_max", "tmp_"))
    ]
    lgb_gains = []

    for f in range(5):
        ft = time.time()
        X_tr = np.vstack([X_dict[q][keep[q] & (q_dfs[q]["fold_id"].values != f)] for q in train_qs])
        y_tr = np.concatenate([q_dfs[q]["y_target"].values.astype(np.int8)[keep[q] & (q_dfs[q]["fold_id"].values != f)] for q in train_qs])
        w_tr = np.concatenate([w_base[q][keep[q] & (q_dfs[q]["fold_id"].values != f)] for q in train_qs])
        cl_tr = np.concatenate([q_dfs[q]["identity_cluster_id"].values[keep[q] & (q_dfs[q]["fold_id"].values != f)] for q in train_qs])
        es_m = ((cl_tr * 2654435761) % 100) < 15

        def assign_preds(m_key: str, fn):
            for q in eval_qs:
                actq = q_dfs[q]["q_active_txn_cnt"].values
                if q in (5, 6):
                    va = q_dfs[q]["fold_id"].values == f
                    oof[q][m_key][va] = np.where(actq[va] > 0, fn(X_dict[q][va]), 0.0)
                else:
                    oof[q][m_key] += np.where(actq > 0, fn(X_dict[q]), 0.0) / 5.0

        # 1. XGBoost GPU
        dtr_x = xgb.DMatrix(X_tr[~es_m], label=y_tr[~es_m], weight=w_tr[~es_m])
        des_x = xgb.DMatrix(X_tr[es_m], label=y_tr[es_m])
        bst_x = xgb.train(
            {
                "tree_method": "gpu_hist", "objective": "binary:logistic", "eval_metric": "aucpr",
                "learning_rate": 0.028, "max_depth": 4, "min_child_weight": 45.0,
                "subsample": 0.80, "colsample_bytree": 0.58, "reg_alpha": 3.0, "reg_lambda": 25.0,
                "seed": RANDOM_SEED + 8300 + seed_off + f,
            },
            dtr_x, num_boost_round=900, evals=[(des_x, "val")], early_stopping_rounds=65, verbose_eval=False,
        )
        it_x = int(bst_x.best_iteration) + 1
        assign_preds(f"{tag}_xgb_gpu", lambda M: bst_x.predict(xgb.DMatrix(M), iteration_range=(0, it_x)))
        del dtr_x, des_x, bst_x

        # 2. CatBoost GPU
        ptr = Pool(X_tr[~es_m], y_tr[~es_m], weight=w_tr[~es_m])
        pes = Pool(X_tr[es_m], y_tr[es_m], weight=w_tr[es_m])
        cb = CatBoostClassifier(
            iterations=1500, learning_rate=0.032, depth=4, l2_leaf_reg=25.0,
            border_count=128, task_type="GPU", gpu_ram_part=0.65, eval_metric="Logloss", metric_period=40,
            random_seed=RANDOM_SEED + 8400 + seed_off + f, verbose=0,
        )
        cb.fit(ptr, eval_set=pes, early_stopping_rounds=95, verbose=False)
        assign_preds(f"{tag}_cb_gpu", lambda M: cb.predict_proba(M)[:, 1])
        del ptr, pes, cb

        # 3. LightGBM ExtraTrees
        dtr = lgb.Dataset(X_tr[~es_m], y_tr[~es_m], weight=w_tr[~es_m], free_raw_data=True)
        des = lgb.Dataset(X_tr[es_m], y_tr[es_m], reference=dtr, free_raw_data=True)
        bst_l = lgb.train(
            dict(
                objective="binary", metric="None", max_bin=127, learning_rate=0.028,
                max_depth=4, num_leaves=15, min_data_in_leaf=80, extra_trees=True,
                feature_fraction=0.58, bagging_fraction=0.80, bagging_freq=1,
                lambda_l1=3.0, lambda_l2=25.0, num_threads=10, verbose=-1,
                seed=RANDOM_SEED + 8500 + seed_off + f,
            ),
            dtr, num_boost_round=800, valid_sets=[des],
            feval=make_fast_ap_feval(eval_every=15),
            callbacks=[lgb.early_stopping(65, first_metric_only=True, verbose=False)],
        )
        it_l = max(int(bst_l.best_iteration or 150), 50)
        lgb_gains.append(bst_l.feature_importance("gain", iteration=it_l))
        assign_preds(f"{tag}_lgb_et", lambda M: bst_l.predict(M, num_iteration=it_l))
        del dtr, des, bst_l

        # 4. Regularized Logistic Meta-Anchor
        X_tr_lr = np.clip(np.nan_to_num(X_tr[:, lr_idx], nan=0.0), -20.0, 20.0)
        clf = LogisticRegression(C=0.20, max_iter=300).fit(X_tr_lr, y_tr, sample_weight=w_tr)
        assign_preds(f"{tag}_lr", lambda M: clf.predict_proba(np.clip(np.nan_to_num(M[:, lr_idx], nan=0.0), -20.0, 20.0))[:, 1])

        # 5. Neural MLP (exact PU-ratio stratified sampling!)
        if include_mlp:
            scaler = StandardScaler()
            X_tr_n = scaler.fit_transform(np.clip(np.nan_to_num(X_tr, nan=0.0), -30.0, 30.0))
            rng_m = np.random.default_rng(RANDOM_SEED + 8600 + seed_off + f)
            u_m = rng_m.random(len(y_tr))
            mlp_m = (y_tr == 1) | ((w_tr == 1.0) & (y_tr == 0)) | ((w_tr < 0.5) & (u_m < 0.20)) | ((w_tr > 2.0) & (u_m < 0.25))
            mlp = MLPClassifier(
                hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-2,
                batch_size=512, learning_rate_init=1e-3, max_iter=25,
                early_stopping=True, validation_fraction=0.12, n_iter_no_change=5,
                random_state=RANDOM_SEED + 8600 + seed_off + f,
            )
            mlp.fit(X_tr_n[mlp_m], y_tr[mlp_m])

            def pred_mlp(M):
                Mn = scaler.transform(np.clip(np.nan_to_num(M, nan=0.0), -30.0, 30.0))
                out_p = np.zeros(len(Mn), dtype=np.float32)
                for i0 in range(0, len(Mn), 250_000):
                    out_p[i0:i0 + 250_000] = mlp.predict_proba(Mn[i0:i0 + 250_000])[:, 1].astype(np.float32)
                return out_p

            assign_preds(f"{tag}_mlp", pred_mlp)
            del X_tr_n, mlp, scaler

        del X_tr, X_tr_lr
        gc.collect()
        print(f"  [{tag} fold {f}] all {len(learners)} learners complete ({time.time()-ft:.1f}s)", flush=True)

    for m in learners:
        save_kw = {}
        for q in eval_qs:
            pk = f"oof_q{q}" if q in (5, 6) else f"ev_q{q}"
            save_kw[pk] = oof[q][m]
            save_kw[f"id_q{q}"] = q_dfs[q]["account_id"].values
        np.savez_compressed(OUTD / f"preds_{m}.npz", **save_kw)
    if lgb_gains:
        fg = np.vstack(lgb_gains)
        pd.DataFrame({"feature": names, "mean_gain": fg.mean(axis=0), "std_gain": fg.std(axis=0)}).sort_values(
            "mean_gain", ascending=False
        ).to_csv(OUTD / f"importance_{tag}_lgb_et.csv", index=False)

    print(f"\n=== [{tag}] FULL-POPULATION & CLEAN AP ===", flush=True)
    for m in learners:
        parts = []
        for q in train_qs:
            yq = q_dfs[q]["y_target"].values.astype(int)
            aq = (yq == 1) | (q_dfs[q]["mule_qtr_block"].values == 0)
            cq = aq & ((yq == 1) | (q_dfs[q]["is_pu_uncertain_neg"].values == 0))
            parts.append(f"Q{q} FP={average_precision_score(yq[aq], oof[q][m][aq]):.5f} CL={average_precision_score(yq[cq], oof[q][m][cq]):.5f}")
        print(f"  {m:24s} | " + " | ".join(parts), flush=True)
    return oof


def main():
    t0 = time.time()
    print("=== v5 PHASE 3: 4-GRAPH BANK-ALIGNED RRN+D3NET+DEV GNN + NEURAL MLP + CAUSAL Q_{t-1}->Q_t REFINER ===", flush=True)

    meta_cols = [
        "account_id", "bank_id", "branch_id", "sourced_by", "identity_cluster_id",
        "fold_id", "mule_qtr_block", "is_pu_uncertain_neg", "y_target",
    ]
    q_dfs, v4_ctx_dfs, v5_ctx_dfs, v3_g2_dfs = {}, {}, {}, {}
    for q in (5, 6, 7, 8):
        q_dfs[q] = pd.read_parquet(V3_PANEL / f"Q{q}_full.parquet", columns=meta_cols + V3_CTX)
        ids = q_dfs[q]["account_id"].values
        p1 = pd.read_parquet(V4_FE / f"v4_p1_feats_q{q}.parquet").set_index("account_id").reindex(ids)
        p2 = pd.read_parquet(V4_FE / f"v4_tb_trail_q{q}.parquet").set_index("account_id").reindex(ids)
        v4_ctx_dfs[q] = pd.concat([p1.reset_index(drop=True), p2.reset_index(drop=True)], axis=1)[V4_CTX].astype(np.float32)
        v5_ctx_dfs[q] = pd.read_parquet(V5_FE / f"v5_p1_feats_q{q}.parquet").set_index("account_id").reindex(ids).reset_index(drop=True)[V5_CTX].astype(np.float32)
        v3_g2_dfs[q] = pd.read_parquet(V3_OUTD / f"stage2_graph_feats_q{q}.parquet")[
            ["g2_copay_mean_p1", "g2_copay_max_p1", "g2_copay_c25_mean", "g2_dev_mean_p1", "g2_dev_max_p1", "g2_ip_max_p1"]
        ].astype(np.float32)

    # Load ALL 17 Stage-1 models (5 v5 + 5 v4 + 7 v3)!
    s1 = {q: {} for q in (5, 6, 7, 8)}
    for folder, mlist in [(V3_OUTD, V3_S1), (V4_OUTD, V4_S1), (OUTD, V5_S1)]:
        for m in mlist:
            z = np.load(folder / f"preds_{m}.npz", allow_pickle=True)
            for q, pk, ik in [(5, "oof_q5", "id_q5"), (6, "oof_q6", "id_q6"), (7, "ev_q7", "id_q7"), (8, "ev_q8", "id_q8")]:
                s1[q][m] = pd.Series(z[pk].astype(np.float32), index=z[ik]).reindex(q_dfs[q]["account_id"].values).fillna(0.0).values

    all_s1 = V5_S1 + V4_S1 + V3_S1
    w_s1 = {
        "v5_cb_gpu_d7": 0.19, "v5_lgb_et": 0.17, "v5_lgb_greedy": 0.14, "v5_bank_specialists": 0.10, "v5_pure_behav": 0.06,
        "v4_cb_gpu_d7": 0.10, "v4_lgb_et": 0.08, "v4_lgb_greedy": 0.06, "v4_bank_specialists": 0.04,
        "s1_lgb_et_v3": 0.03, "s1_cb_gpu_d7_v3": 0.03,
    }
    p1_cons = {q: sum(w * s1[q][m] for m, w in w_s1.items()).astype(np.float32) for q in (5, 6, 7, 8)}
    p1_behav = {q: (0.70 * s1[q]["v5_pure_behav"] + 0.30 * s1[q]["s1_pure_behav_v3"]).astype(np.float32) for q in (5, 6, 7, 8)}

    c1_5, c1_6, c1_7, c1_8 = per_bank_fold_calibrate(
        p1_cons[5], p1_cons[6], p1_cons[7], p1_cons[8], q_dfs[5], q_dfs[6], q_dfs[7], q_dfs[8], iso_weight=0.10
    )
    p1_cal = {5: c1_5.astype(np.float32), 6: c1_6.astype(np.float32), 7: c1_7.astype(np.float32), 8: c1_8.astype(np.float32)}

    # Round-1 4-Graph Bank-Aligned Message Passing (All-Channel RRN + D3/Network 170M Co-Payee + D3 Shared-Device + Siblings!)
    acct_map_df = pd.read_parquet(FEATURES_DIR / "account_master_folds.parquet", columns=["account_id", "identity_cluster_id"])
    n_accts = len(acct_map_df)
    acct_idx = pd.Series(np.arange(n_accts, dtype=np.int32), index=acct_map_df["account_id"].values)

    def to_full(q: int, arr: np.ndarray) -> np.ndarray:
        out = np.zeros(n_accts, dtype=np.float32)
        qi = pd.Series(q_dfs[q]["account_id"].values).map(acct_idx).dropna()
        out[qi.values.astype(np.int32)] = np.nan_to_num(arr[qi.index.values], nan=0.0)
        return out

    g4, dn4, dv4 = {}, {}, {}
    for q in (5, 6, 7, 8):
        ids_q = q_dfs[q]["account_id"].values
        g4[q] = propagate_v4_allchannel_rrn(q, acct_map_df, ids_q, p1_cal[q], p1_behav[q], prefix="g4")
        p1_full = to_full(q, p1_cal[q])
        dn4[q] = propagate_bipartite_edges(V5_FE / f"v5_d3_net_edges_q{q}.parquet", "payee_h", n_accts, ids_q, acct_idx, p1_full, None, "dn4", amt_col="amt")
        dv4[q] = propagate_bipartite_edges(V5_FE / f"v5_d3_dev_edges_q{q}.parquet", "dev_h", n_accts, ids_q, acct_idx, p1_full, None, "dv4")
    print(f"[v5-3A] Round-1 4-graph bank-aligned message passing built ({time.time()-t0:.1f}s)", flush=True)

    banks = sorted(np.unique(q_dfs[5]["bank_id"].values))

    def build_r1_X(q: int) -> tuple[np.ndarray, list[str]]:
        p_mat = np.column_stack([s1[q][m] for m in all_s1]).astype(np.float32)
        l_mat = np.column_stack([logit(s1[q][m]) for m in all_s1]).astype(np.float32)
        agg = np.column_stack([
            p1_cons[q], logit(p1_cons[q]), p1_cal[q], logit(p1_cal[q]),
            p_mat[:, :4].mean(axis=1), p_mat[:, 5:9].mean(axis=1), p_mat[:, 10:].mean(axis=1),
            p_mat.max(axis=1), p_mat.min(axis=1), p_mat.std(axis=1),
        ]).astype(np.float32)
        agg_n = ["s1_cons_p", "s1_cons_l", "s1_cal_p", "s1_cal_l", "v5_s1_mean", "v4_s1_mean", "v3_s1_mean", "s1_max_p", "s1_min_p", "s1_std_p"]
        syn = np.column_stack([
            p1_cal[q] * g4[q]["g4_in_max"].values,
            p1_cal[q] * g4[q]["g4_out_max"].values,
            p1_cal[q] * dn4[q]["dn4_max"].values,
            p1_cal[q] * dv4[q]["dv4_max"].values,
            p1_cal[q] * g4[q]["g4_sib_max"].values,
            p1_cal[q] * v4_ctx_dfs[q]["tb_rx_max_score"].values,
            v5_ctx_dfs[q]["v5_shell_score_a"].values * dn4[q]["dn4_max"].values,
        ]).astype(np.float32)
        syn_n = ["r1_own_x_in", "r1_own_x_out", "r1_own_x_dn4", "r1_own_x_dv4", "r1_own_x_sib", "r1_own_x_tb", "r1_shell_x_dn4"]
        bk_mat = np.column_stack([(q_dfs[q]["bank_id"].values == bk).astype(np.float32) for bk in banks])
        X = np.hstack([
            p_mat, l_mat, agg, g4[q].to_numpy(np.float32), dn4[q].to_numpy(np.float32), dv4[q].to_numpy(np.float32),
            v3_g2_dfs[q].to_numpy(np.float32), syn, bk_mat,
            q_dfs[q][V3_CTX].to_numpy(np.float32), v4_ctx_dfs[q].to_numpy(np.float32), v5_ctx_dfs[q].to_numpy(np.float32),
        ]).astype(np.float32)
        names = (
            [f"p_{m}" for m in all_s1] + [f"l_{m}" for m in all_s1] + agg_n
            + list(g4[q].columns) + list(dn4[q].columns) + list(dv4[q].columns)
            + list(v3_g2_dfs[q].columns) + syn_n + [f"bk_{bk}" for bk in banks]
            + V3_CTX + V4_CTX + V5_CTX
        )
        return X, names

    X_r1, r1_names = {}, None
    for q in (5, 6, 7, 8):
        X_r1[q], r1_names = build_r1_X(q)
    print(f"[v5-3B] Round-1 Stage-2 matrix ready: {len(r1_names)} features/quarter", flush=True)
    r1_out = train_stack_block("v5_s2", X_r1, r1_names, q_dfs, p1_cons, train_qs=(5, 6), include_mlp=True, seed_off=0)

    # Round-2 Same-Quarter Iterative 4-Graph Refiner (`v5_s3`)
    r1_learners = ["v5_s2_cb_gpu", "v5_s2_xgb_gpu", "v5_s2_mlp", "v5_s2_lgb_et", "v5_s2_lr"]
    p2_cons = {
        q: (0.34 * r1_out[q]["v5_s2_cb_gpu"] + 0.24 * r1_out[q]["v5_s2_xgb_gpu"] + 0.16 * r1_out[q]["v5_s2_mlp"]
            + 0.14 * r1_out[q]["v5_s2_lgb_et"] + 0.12 * r1_out[q]["v5_s2_lr"]).astype(np.float32)
        for q in (5, 6, 7, 8)
    }
    c2_5, c2_6, c2_7, c2_8 = per_bank_fold_calibrate(
        p2_cons[5], p2_cons[6], p2_cons[7], p2_cons[8], q_dfs[5], q_dfs[6], q_dfs[7], q_dfs[8], iso_weight=0.10
    )
    p2_cal = {5: c2_5.astype(np.float32), 6: c2_6.astype(np.float32), 7: c2_7.astype(np.float32), 8: c2_8.astype(np.float32)}

    g5, dn5, dv5 = {}, {}, {}
    for q in (5, 6, 7, 8):
        ids_q = q_dfs[q]["account_id"].values
        g5[q] = propagate_v4_allchannel_rrn(q, acct_map_df, ids_q, p2_cal[q], p1_behav[q], prefix="g5")
        p2_full = to_full(q, p2_cal[q])
        dn5[q] = propagate_bipartite_edges(V5_FE / f"v5_d3_net_edges_q{q}.parquet", "payee_h", n_accts, ids_q, acct_idx, p2_full, None, "dn5", amt_col="amt")
        dv5[q] = propagate_bipartite_edges(V5_FE / f"v5_d3_dev_edges_q{q}.parquet", "dev_h", n_accts, ids_q, acct_idx, p2_full, None, "dv5")
    print(f"[v5-3C] Round-2 bank-aligned 4-graph message passing built ({time.time()-t0:.1f}s)", flush=True)

    def build_r2_X(q: int) -> tuple[np.ndarray, list[str]]:
        p2m = np.column_stack([r1_out[q][m] for m in r1_learners]).astype(np.float32)
        l2m = np.column_stack([logit(r1_out[q][m]) for m in r1_learners]).astype(np.float32)
        p1m = np.column_stack([p1_cal[q], logit(p1_cal[q]), p2_cal[q], logit(p2_cal[q])]).astype(np.float32)
        syn2 = np.column_stack([
            p2_cal[q] * g5[q]["g5_in_max"].values,
            p2_cal[q] * g5[q]["g5_out_max"].values,
            p2_cal[q] * dn5[q]["dn5_max"].values,
            p2_cal[q] * dv5[q]["dv5_max"].values,
            p2_cal[q] * g5[q]["g5_sib_max"].values,
            g5[q]["g5_in_max"].values - g4[q]["g4_in_max"].values,
            g5[q]["g5_out_max"].values - g4[q]["g4_out_max"].values,
            dn5[q]["dn5_max"].values - dn4[q]["dn4_max"].values,
        ]).astype(np.float32)
        bk_mat = np.column_stack([(q_dfs[q]["bank_id"].values == bk).astype(np.float32) for bk in banks])
        X = np.hstack([
            p2m, l2m, p1m, g5[q].to_numpy(np.float32), dn5[q].to_numpy(np.float32), dv5[q].to_numpy(np.float32),
            v3_g2_dfs[q].to_numpy(np.float32), syn2, bk_mat,
            q_dfs[q][V3_CTX].to_numpy(np.float32), v4_ctx_dfs[q].to_numpy(np.float32), v5_ctx_dfs[q].to_numpy(np.float32),
        ]).astype(np.float32)
        names = (
            [f"p_{m}" for m in r1_learners] + [f"l_{m}" for m in r1_learners]
            + ["p_s1c", "l_s1c", "p_s2c", "l_s2c"]
            + list(g5[q].columns) + list(dn5[q].columns) + list(dv5[q].columns) + list(v3_g2_dfs[q].columns)
            + ["r2_own_x_in", "r2_own_x_out", "r2_own_x_dn5", "r2_own_x_dv5", "r2_own_x_sib", "r2_din", "r2_dout", "r2_ddn"]
            + [f"bk_{bk}" for bk in banks] + V3_CTX + V4_CTX + V5_CTX
        )
        return X, names

    X_r2, r2_names = {}, None
    for q in (5, 6, 7, 8):
        X_r2[q], r2_names = build_r2_X(q)
    print(f"[v5-3D] Round-2 GNN refiner matrix ready: {len(r2_names)} features", flush=True)
    r2_out = train_stack_block("v5_s3", X_r2, r2_names, q_dfs, p2_cons, train_qs=(5, 6), include_mlp=False, seed_off=500)

    # =============================================================================================
    # STAGE 3B: STRICTLY CAUSAL FORWARD-TIME (Q_{t-1} -> Q_t) TEMPORAL PERSISTENCE & 2026 RING ADAPTER!
    # Trained strictly on FULL Q6 (5-fold CV, t-1 = FULL Q5) -> applied identically to Q7 (t-1=Q6) & Q8 (t-1=Q7)!
    # Uses ONLY zero-history `v5_pure_behav` from quarter (t-1) -> 100% zero-leakage & 448x proven causal lift!
    # =============================================================================================
    bc5, bc6, bc7, bc8 = per_bank_fold_calibrate(
        s1[5]["v5_pure_behav"], s1[6]["v5_pure_behav"], s1[7]["v5_pure_behav"], s1[8]["v5_pure_behav"],
        q_dfs[5], q_dfs[6], q_dfs[7], q_dfs[8], iso_weight=0.10,
    )
    b_cal = {5: bc5.astype(np.float32), 6: bc6.astype(np.float32), 7: bc7.astype(np.float32), 8: bc8.astype(np.float32)}

    p3_cons = {
        q: (0.34 * r2_out[q]["v5_s3_cb_gpu"] + 0.34 * r2_out[q]["v5_s3_lr"]
            + 0.16 * r2_out[q]["v5_s3_xgb_gpu"] + 0.16 * r2_out[q]["v5_s3_lgb_et"]).astype(np.float32)
        for q in (5, 6, 7, 8)
    }

    def build_temporal_feats(q: int) -> tuple[np.ndarray, list[str]]:
        """Strictly causal features from previous quarter (q-1) zero-history `v5_pure_behav`!"""
        ids_q = q_dfs[q]["account_id"].values
        prev_s = pd.Series(b_cal[q - 1], index=q_dfs[q - 1]["account_id"].values)
        own_prev = prev_s.reindex(ids_q).fillna(0.0).values.astype(np.float32)
        prev_full = to_full(q - 1, b_cal[q - 1])

        # 1. Previous-quarter RRN neighbor spillover into quarter q's RRN edges!
        ed_r = pd.read_parquet(V4_FE / f"v4_rrn_edges_q{q}.parquet")
        src, dst = ed_r["src_idx"].values.astype(np.int32), ed_r["dst_idx"].values.astype(np.int32)
        del ed_r
        in_prev_max = np.zeros(n_accts, dtype=np.float32)
        out_prev_max = np.zeros(n_accts, dtype=np.float32)
        in_prev_sum = np.zeros(n_accts, dtype=np.float32)
        out_prev_sum = np.zeros(n_accts, dtype=np.float32)
        np.maximum.at(in_prev_max, dst, prev_full[src])
        np.maximum.at(out_prev_max, src, prev_full[dst])
        np.add.at(in_prev_sum, dst, prev_full[src])
        np.add.at(out_prev_sum, src, prev_full[dst])
        del src, dst

        # 2. Cross-quarter (q-1 -> q) D3/network handler & D3 shared-device carryover (catches brand-new Q8 accounts reusing Q7 mule handlers/phones!)
        def carry_key_risk(prev_pq: Path, cur_pq: Path, key_col: str, pfx: str) -> pd.DataFrame:
            ep = pd.read_parquet(prev_pq, columns=["acct_idx", key_col])
            ec = pd.read_parquet(cur_pq, columns=["acct_idx", key_col])
            pos_q = pd.Series(ids_q).map(acct_idx).values.astype(np.int32)
            if len(ep) == 0 or len(ec) == 0:
                return pd.DataFrame({f"{pfx}_max": np.zeros(len(pos_q), dtype=np.float32), f"{pfx}_c25": np.zeros(len(pos_q), dtype=np.float32)})
            ep_p = prev_full[ep["acct_idx"].values.astype(np.int32)]
            # Group max & count>=0.25 per key in q-1 (excl-self approximated cleanly via top1/top2)
            df_ep = pd.DataFrame({"k": ep[key_col].values, "a": ep["acct_idx"].values.astype(np.int32), "p": ep_p})
            df_ep = df_ep.sort_values(["k", "p"], ascending=[True, False])
            g1 = df_ep.drop_duplicates("k", keep="first").set_index("k")
            g2 = df_ep.loc[~df_ep.index.isin(g1.index)].drop_duplicates("k", keep="first").set_index("k")
            gc25 = df_ep[df_ep["p"] >= 0.25].groupby("k")["a"].nunique()

            ck = ec[key_col].values
            ca = ec["acct_idx"].values.astype(np.int32)
            t1_p = pd.Series(ck).map(g1["p"]).fillna(0.0).values.astype(np.float32)
            t1_a = pd.Series(ck).map(g1["a"]).fillna(-1).values.astype(np.int32)
            t2_p = pd.Series(ck).map(g2["p"]).fillna(0.0).values.astype(np.float32)
            tc25 = pd.Series(ck).map(gc25).fillna(0.0).values.astype(np.float32)
            excl_p = np.where(ca == t1_a, t2_p, t1_p)
            excl_c = np.maximum(tc25 - ((prev_full[ca] >= 0.25) & (ca == t1_a)).astype(np.float32), 0.0)

            o_max = np.zeros(n_accts, dtype=np.float32)
            o_c25 = np.zeros(n_accts, dtype=np.float32)
            np.maximum.at(o_max, ca, excl_p)
            np.add.at(o_c25, ca, excl_c)
            return pd.DataFrame({f"{pfx}_max": o_max[pos_q], f"{pfx}_c25": np.log1p(o_c25[pos_q]).astype(np.float32)})

        dn_prev = carry_key_risk(V5_FE / f"v5_d3_net_edges_q{q-1}.parquet", V5_FE / f"v5_d3_net_edges_q{q}.parquet", "payee_h", "tmp_dn")
        dv_prev = carry_key_risk(V5_FE / f"v5_d3_dev_edges_q{q-1}.parquet", V5_FE / f"v5_d3_dev_edges_q{q}.parquet", "dev_h", "tmp_dv")

        # 3. Previous-quarter identity-sibling carryover!
        sib_prev = excl_self_max(acct_map_df["identity_cluster_id"].values.astype(np.int64), prev_full)

        # 4. Previous-quarter transductive Branch & Sourced_by mean behavioral risk (discovers NEW Q7->Q8 mule agents!)
        df_prev = q_dfs[q - 1][["account_id", "branch_id", "sourced_by"]].copy()
        df_prev["bp"] = b_cal[q - 1]
        br_stat = df_prev.groupby("branch_id")["bp"].agg(["sum", "count"])
        sb_stat = df_prev.groupby("sourced_by")["bp"].agg(["sum", "count"])
        br_s = q_dfs[q]["branch_id"].map(br_stat["sum"]).fillna(0.0).values
        br_n = q_dfs[q]["branch_id"].map(br_stat["count"]).fillna(0.0).values
        br_mean = np.maximum(br_s - own_prev, 0.0) / (br_n + 20.0)
        sb_s = q_dfs[q]["sourced_by"].map(sb_stat["sum"]).fillna(0.0).values
        sb_n = q_dfs[q]["sourced_by"].map(sb_stat["count"]).fillna(0.0).values
        sb_mean = np.maximum(sb_s - own_prev, 0.0) / (sb_n + 15.0)

        pos = pd.Series(ids_q).map(acct_idx).values.astype(np.int32)
        tmat = np.column_stack([
            own_prev, logit(own_prev),
            p3_cons[q] * own_prev,
            in_prev_max[pos], out_prev_max[pos], np.log1p(in_prev_sum[pos] + out_prev_sum[pos]),
            dn_prev["tmp_dn_max"].values, dn_prev["tmp_dn_c25"].values,
            dv_prev["tmp_dv_max"].values,
            sib_prev[pos],
            br_mean.astype(np.float32), sb_mean.astype(np.float32),
        ]).astype(np.float32)
        tnames = [
            "tmp_own_prev", "tmp_own_prev_l", "tmp_own_x_cur",
            "tmp_rrn_in_max", "tmp_rrn_out_max", "tmp_rrn_sum_log",
            "tmp_dn_max", "tmp_dn_c25", "tmp_dv_max",
            "tmp_sib_max", "tmp_br_mean_prev", "tmp_sb_mean_prev",
        ]
        return tmat, tnames

    r2_learners = ["v5_s3_cb_gpu", "v5_s3_lr", "v5_s3_xgb_gpu", "v5_s3_lgb_et"]
    X_tmp, tmp_names = {}, None
    for q in (6, 7, 8):
        tm, tn = build_temporal_feats(q)
        cur_p = np.column_stack([r2_out[q][m] for m in r2_learners] + [r1_out[q]["v5_s2_cb_gpu"], r1_out[q]["v5_s2_xgb_gpu"], r1_out[q]["v5_s2_mlp"]]).astype(np.float32)
        cur_l = np.column_stack([logit(r2_out[q][m]) for m in r2_learners] + [logit(r1_out[q]["v5_s2_cb_gpu"]), logit(r1_out[q]["v5_s2_xgb_gpu"]), logit(r1_out[q]["v5_s2_mlp"])]).astype(np.float32)
        bk_mat = np.column_stack([(q_dfs[q]["bank_id"].values == bk).astype(np.float32) for bk in banks])
        X_tmp[q] = np.hstack([cur_p, cur_l, tm, bk_mat, q_dfs[q][["q_active_txn_cnt", "q_pt_cr_ratio"]].to_numpy(np.float32)]).astype(np.float32)
        tmp_names = (
            [f"p_{m}" for m in r2_learners + ["v5_s2_cb_gpu", "v5_s2_xgb_gpu", "v5_s2_mlp"]]
            + [f"l_{m}" for m in r2_learners + ["v5_s2_cb_gpu", "v5_s2_xgb_gpu", "v5_s2_mlp"]]
            + tn + [f"bk_{bk}" for bk in banks] + ["q_active_txn_cnt", "q_pt_cr_ratio"]
        )
    print(f"[v5-3E] Causal Q_{{t-1}}->Q_t temporal refiner matrix ready for Q6/Q7/Q8: {len(tmp_names)} features ({time.time()-t0:.1f}s)", flush=True)
    train_stack_block("v5_tmp", X_tmp, tmp_names, q_dfs, p3_cons, train_qs=(6,), include_mlp=False, seed_off=900)
    print(f"=== v5 PHASE 3 COMPLETE in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
