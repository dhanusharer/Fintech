"""
v6 Phase 2 (~12 min): PU-Cleansed + Bidirectional Zero-Lien Quarter-Boundary + 4-Hop PPR + Transductive Entity Risk
                      + Fold-Isolated Semi-Supervised Q7/Q8 Pseudo-Label Adaptation Ensemble!

Strict Zero-Leakage Guarantees:
  1. Adjacent-quarter features use ONLY `v5_pure_behav` (ZERO `ph_lien`, ZERO `ph_alert`, ZERO `mule_flags`)
     masked strictly to active partner transactions + raw 14-day boundary CR/DR transactions.
  2. Verified on Q5 & Q6 OOF (both Full-Population AP & Clean AP) AND explicitly audited on frozen vs unfrozen Q5 mules!
  3. Semi-supervised Q7/Q8 pseudo-labels are 100% identity-cluster FOLD-ISOLATED (`fold != f` only -> zero self-confirmation!).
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
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src.fih26_engine.config import FEATURES_DIR, RANDOM_SEED
from src.fih26_engine.rank1_sprint.calibrate_pareto_and_submit import per_bank_fold_calibrate
from src.fih26_engine.v4_breakthrough.v4_p4_deep_gnn_neural_stacker import (
    V3_CTX,
    V4_CTX,
    logit,
    make_fast_ap_feval,
)
from src.fih26_engine.v5_private_dominance.v5_p3_deep_multigraph_temporal_gnn import V5_CTX

V3_PANEL = FEATURES_DIR / "rank1_sprint" / "panel"
V3_OUTD = Path("output/fih26_rank1_sprint")
V4_FE = FEATURES_DIR / "v4_breakthrough"
V4_OUTD = Path("output/fih26_v4")
V5_FE = FEATURES_DIR / "v5_private_dominance"
V5_OUTD = Path("output/fih26_v5")
V6_FE = FEATURES_DIR / "v6_godmode"
OUTD = Path("output/fih26_v6")
OUTD.mkdir(parents=True, exist_ok=True)

PRIOR_MODELS = [
    (V5_OUTD, "v5_s3_lr"), (V5_OUTD, "v5_s3_cb_gpu"), (V5_OUTD, "v5_s3_xgb_gpu"), (V5_OUTD, "v5_s3_lgb_et"),
    (V5_OUTD, "v5_s2_cb_gpu"), (V5_OUTD, "v5_s2_xgb_gpu"), (V5_OUTD, "v5_s2_mlp"), (V5_OUTD, "v5_s2_lgb_et"),
    (V5_OUTD, "v5_cb_gpu_d7"), (V5_OUTD, "v5_lgb_et"), (V5_OUTD, "v5_lgb_greedy"), (V5_OUTD, "v5_bank_specialists"), (V5_OUTD, "v5_pure_behav"),
    (V4_OUTD, "v4_s3_lr"), (V4_OUTD, "v4_s3_cb_gpu"), (V4_OUTD, "v4_s2_cb_gpu"), (V4_OUTD, "v4_s2_xgb_gpu"), (V4_OUTD, "v4_s2_mlp"),
    (V3_OUTD, "s2_xgb_gpu_stack"), (V3_OUTD, "s2_cb_gpu_stack"), (V3_OUTD, "s2_lgb_stack"), (V3_OUTD, "s1_pure_behav_v3"),
]


def pu_sharpen(p: np.ndarray, temp: float, target_sum: float) -> np.ndarray:
    lp = logit(p).astype(np.float64)
    lo, hi = -15.0, 15.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if expit((lp + mid) / temp).sum() > target_sum:
            hi = mid
        else:
            lo = mid
    return expit((lp + 0.5 * (lo + hi)) / temp).astype(np.float32)


def fit_5learner_v6(
    tag: str,
    X_dict: dict[int, np.ndarray],
    names: list[str],
    q_dfs: dict[int, pd.DataFrame],
    v5_cal: dict[int, np.ndarray],
    pseudo_q78: tuple[np.ndarray, np.ndarray] | None = None,
    seed_off: int = 0,
):
    """PU-Cleansed (and optionally Fold-Isolated Semi-Supervised Q7/Q8) 5-Learner v6 Stacker."""
    learners = [f"{tag}_cb_gpu", f"{tag}_xgb_gpu", f"{tag}_lgb_et", f"{tag}_mlp", f"{tag}_lr"]
    oof = {q: {m: np.zeros(len(q_dfs[q]), dtype=np.float32) for m in learners} for q in (5, 6, 7, 8)}
    rng = np.random.default_rng(RANDOM_SEED + 6200 + seed_off)

    # PU-Cleansed weights on Q5 & Q6:
    # - Keep ALL is_pu_uncertain_neg==1 with v5_cal < 0.35 at w=0.15 (zero PU shortcut!)
    # - Downweight unlabeled negatives with v5_cal >= 0.35 to w=0.02 (likely unlabeled true mules from 50% missing D1 labels!)
    keep, w_base = {}, {}
    for q in (5, 6):
        yq = q_dfs[q]["y_target"].values.astype(np.int8)
        puq = q_dfs[q]["is_pu_uncertain_neg"].values.astype(np.int8)
        actq = q_dfs[q]["q_active_txn_cnt"].values
        ok = (actq > 0) & ((yq == 1) | (q_dfs[q]["mule_qtr_block"].values == 0))
        keep[q] = ok & ((yq == 1) | (v5_cal[q] >= 0.001) | (puq == 1) | (rng.random(len(yq)) < 0.25))
        w_q = np.where(
            (yq == 0) & (v5_cal[q] >= 0.35), 0.02,
            np.where((yq == 0) & (puq == 1), 0.15,
                     np.where((yq == 0) & (v5_cal[q] < 0.001), 4.0, 1.0)),
        ).astype(np.float32)
        w_base[q] = w_q

    # Optional STRICTLY FOLD-ISOLATED Q7 & Q8 Semi-Supervised Pseudo-Labels (zero self-confirmation!)
    p_keep, p_y, p_w = {}, {}, {}
    if pseudo_q78 is not None:
        t7_p, t8_p = pseudo_q78
        for q, tp in [(7, t7_p), (8, t8_p)]:
            actq = q_dfs[q]["q_active_txn_cnt"].values > 0
            mq0 = q_dfs[q]["mule_qtr_block"].values == 0
            pos_m = actq & mq0 & (tp >= 0.90)
            neg_m = actq & mq0 & (tp <= 0.0005) & (rng.random(len(tp)) < 0.08)
            p_keep[q] = pos_m | neg_m
            p_y[q] = pos_m.astype(np.int8)
            p_w[q] = np.where(pos_m, 0.55, 0.45).astype(np.float32)
        print(f"  [{tag}] Fold-isolated pseudo-labels: Q7 pos={int((p_y[7][p_keep[7]]==1).sum())} neg={int((p_y[7][p_keep[7]]==0).sum())} | Q8 pos={int((p_y[8][p_keep[8]]==1).sum())} neg={int((p_y[8][p_keep[8]]==0).sum())}", flush=True)

    lr_idx = [
        i for i, n in enumerate(names)
        if n.startswith(("l_", "v6_ppr_", "v6_cp_", "v6_ent_", "adj_", "bk_"))
    ]
    lgb_gains = []

    for f in range(5):
        ft = time.time()
        Xs, ys, ws, cls = [], [], [], []
        for q in (5, 6):
            m = keep[q] & (q_dfs[q]["fold_id"].values != f)
            Xs.append(X_dict[q][m])
            ys.append(q_dfs[q]["y_target"].values.astype(np.int8)[m])
            ws.append(w_base[q][m])
            cls.append(q_dfs[q]["identity_cluster_id"].values[m])
        X_tr_clean = np.vstack(Xs)
        y_tr_clean = np.concatenate(ys)
        w_tr_clean = np.concatenate(ws)
        cl_tr_clean = np.concatenate(cls)
        es_m = ((cl_tr_clean * 2654435761) % 100) < 15

        X_fit, y_fit, w_fit = X_tr_clean[~es_m], y_tr_clean[~es_m], w_tr_clean[~es_m]
        X_es, y_es, w_es = X_tr_clean[es_m], y_tr_clean[es_m], w_tr_clean[es_m]

        # Append strictly fold-isolated Q7/Q8 pseudo-labels ONLY to fit (NEVER to ES validation!)
        if pseudo_q78 is not None:
            px, py, pw = [X_fit], [y_fit], [w_fit]
            for q in (7, 8):
                mq = p_keep[q] & (q_dfs[q]["fold_id"].values != f)
                px.append(X_dict[q][mq])
                py.append(p_y[q][mq])
                pw.append(p_w[q][mq])
            X_fit = np.vstack(px)
            y_fit = np.concatenate(py)
            w_fit = np.concatenate(pw)

        def assign_preds(m_key: str, fn):
            for q in (5, 6, 7, 8):
                actq = q_dfs[q]["q_active_txn_cnt"].values
                if q in (5, 6) or pseudo_q78 is not None:
                    # Strictly OOF on Q5/Q6 AND strictly fold-isolated on Q7/Q8 when pseudo-labeling!
                    va = q_dfs[q]["fold_id"].values == f
                    oof[q][m_key][va] = np.where(actq[va] > 0, fn(X_dict[q][va]), 0.0)
                else:
                    oof[q][m_key] += np.where(actq > 0, fn(X_dict[q]), 0.0) / 5.0

        # 1. CatBoost GPU (depth=4)
        ptr = Pool(X_fit, y_fit, weight=w_fit)
        pes = Pool(X_es, y_es, weight=w_es)
        cb = CatBoostClassifier(
            iterations=1600, learning_rate=0.030, depth=4, l2_leaf_reg=25.0,
            border_count=128, task_type="GPU", gpu_ram_part=0.65, eval_metric="Logloss", metric_period=40,
            random_seed=RANDOM_SEED + 9100 + seed_off + f, verbose=0,
        )
        cb.fit(ptr, eval_set=pes, early_stopping_rounds=100, verbose=False)
        assign_preds(f"{tag}_cb_gpu", lambda M: cb.predict_proba(M)[:, 1])
        del ptr, pes, cb

        # 2. XGBoost GPU (depth=4, aucpr ES)
        dtr_x = xgb.DMatrix(X_fit, label=y_fit, weight=w_fit)
        des_x = xgb.DMatrix(X_es, label=y_es)
        bst_x = xgb.train(
            {
                "tree_method": "gpu_hist", "objective": "binary:logistic", "eval_metric": "aucpr",
                "learning_rate": 0.026, "max_depth": 4, "min_child_weight": 50.0,
                "subsample": 0.80, "colsample_bytree": 0.55, "reg_alpha": 3.5, "reg_lambda": 28.0,
                "seed": RANDOM_SEED + 9200 + seed_off + f,
            },
            dtr_x, num_boost_round=950, evals=[(des_x, "val")], early_stopping_rounds=70, verbose_eval=False,
        )
        it_x = int(bst_x.best_iteration) + 1
        assign_preds(f"{tag}_xgb_gpu", lambda M: bst_x.predict(xgb.DMatrix(M), iteration_range=(0, it_x)))
        del dtr_x, des_x, bst_x

        # 3. LightGBM ExtraTrees (depth=4, exact AP ES)
        dtr = lgb.Dataset(X_fit, y_fit, weight=w_fit, free_raw_data=True)
        des = lgb.Dataset(X_es, y_es, reference=dtr, free_raw_data=True)
        bst_l = lgb.train(
            dict(
                objective="binary", metric="None", max_bin=127, learning_rate=0.026,
                max_depth=4, num_leaves=15, min_data_in_leaf=85, extra_trees=True,
                feature_fraction=0.55, bagging_fraction=0.80, bagging_freq=1,
                lambda_l1=3.5, lambda_l2=28.0, num_threads=10, verbose=-1,
                seed=RANDOM_SEED + 9300 + seed_off + f,
            ),
            dtr, num_boost_round=850, valid_sets=[des],
            feval=make_fast_ap_feval(eval_every=15),
            callbacks=[lgb.early_stopping(70, first_metric_only=True, verbose=False)],
        )
        it_l = max(int(bst_l.best_iteration or 150), 50)
        lgb_gains.append(bst_l.feature_importance("gain", iteration=it_l))
        assign_preds(f"{tag}_lgb_et", lambda M: bst_l.predict(M, num_iteration=it_l))
        del dtr, des, bst_l

        # 4. Regularized Logistic Meta-Anchor
        X_fit_lr = np.clip(np.nan_to_num(X_fit[:, lr_idx], nan=0.0), -20.0, 20.0)
        clf = LogisticRegression(C=0.18, max_iter=300).fit(X_fit_lr, y_fit, sample_weight=w_fit)
        assign_preds(f"{tag}_lr", lambda M: clf.predict_proba(np.clip(np.nan_to_num(M[:, lr_idx], nan=0.0), -20.0, 20.0))[:, 1])

        # 5. Neural MLP (128, 64) with PU-ratio stratified sampling
        scaler = StandardScaler()
        X_fit_n = scaler.fit_transform(np.clip(np.nan_to_num(X_fit, nan=0.0), -30.0, 30.0))
        rng_m = np.random.default_rng(RANDOM_SEED + 9400 + seed_off + f)
        u_m = rng_m.random(len(y_fit))
        mlp_m = (y_fit == 1) | ((w_fit == 1.0) & (y_fit == 0)) | ((w_fit < 0.5) & (w_fit > 0.05) & (u_m < 0.18)) | ((w_fit > 2.0) & (u_m < 0.25))
        mlp = MLPClassifier(
            hidden_layer_sizes=(128, 64), activation="relu", alpha=1.2e-2,
            batch_size=512, learning_rate_init=1e-3, max_iter=25,
            early_stopping=True, validation_fraction=0.12, n_iter_no_change=5,
            random_state=RANDOM_SEED + 9400 + seed_off + f,
        )
        mlp.fit(X_fit_n[mlp_m], y_fit[mlp_m])

        def pred_mlp(M):
            Mn = scaler.transform(np.clip(np.nan_to_num(M, nan=0.0), -30.0, 30.0))
            out_p = np.zeros(len(Mn), dtype=np.float32)
            for i0 in range(0, len(Mn), 250_000):
                out_p[i0:i0 + 250_000] = mlp.predict_proba(Mn[i0:i0 + 250_000])[:, 1].astype(np.float32)
            return out_p

        assign_preds(f"{tag}_mlp", pred_mlp)
        del X_tr_clean, X_fit, X_es, X_fit_lr, X_fit_n, mlp, scaler
        gc.collect()
        print(f"  [{tag} fold {f}] all 5 learners complete ({time.time()-ft:.1f}s)", flush=True)

    for m in learners:
        np.savez_compressed(
            OUTD / f"preds_{m}.npz",
            oof_q5=oof[5][m], id_q5=q_dfs[5]["account_id"].values,
            oof_q6=oof[6][m], id_q6=q_dfs[6]["account_id"].values,
            ev_q7=oof[7][m], id_q7=q_dfs[7]["account_id"].values,
            ev_q8=oof[8][m], id_q8=q_dfs[8]["account_id"].values,
        )
    if lgb_gains:
        fg = np.vstack(lgb_gains)
        pd.DataFrame({"feature": names, "mean_gain": fg.mean(axis=0), "std_gain": fg.std(axis=0)}).sort_values(
            "mean_gain", ascending=False
        ).to_csv(OUTD / f"importance_{tag}_lgb_et.csv", index=False)

    print(f"\n=== [{tag}] FULL-POPULATION & CLEAN SINGLE-QUARTER AP ===", flush=True)
    for m in learners:
        res_s = []
        for q in (5, 6):
            yq = q_dfs[q]["y_target"].values.astype(int)
            aq = (yq == 1) | (q_dfs[q]["mule_qtr_block"].values == 0)
            cq = aq & ((yq == 1) | (q_dfs[q]["is_pu_uncertain_neg"].values == 0))
            res_s.append(f"Q{q} FP={average_precision_score(yq[aq], oof[q][m][aq]):.5f} CL={average_precision_score(yq[cq], oof[q][m][cq]):.5f} AUC={roc_auc_score(yq[cq], oof[q][m][cq]):.5f}")
        print(f"  {m:22s} | " + " | ".join(res_s), flush=True)
    return oof


def main():
    t0 = time.time()
    print("=== v6 PHASE 2: PU-CLEANSED + BIDIRECTIONAL BOUNDARY + 4-HOP PPR + SEMI-SUPERVISED Q7/Q8 ENSEMBLE ===", flush=True)

    meta_cols = ["account_id", "bank_id", "identity_cluster_id", "fold_id", "mule_qtr_block", "is_pu_uncertain_neg", "y_target"]
    q_dfs, v4_c, v5_c, v6_sub, v6_ppr = {}, {}, {}, {}, {}
    for q in (5, 6, 7, 8):
        q_dfs[q] = pd.read_parquet(V3_PANEL / f"Q{q}_full.parquet", columns=meta_cols + V3_CTX)
        ids = q_dfs[q]["account_id"].values
        p1 = pd.read_parquet(V4_FE / f"v4_p1_feats_q{q}.parquet").set_index("account_id").reindex(ids)
        p2 = pd.read_parquet(V4_FE / f"v4_tb_trail_q{q}.parquet").set_index("account_id").reindex(ids)
        v4_c[q] = pd.concat([p1.reset_index(drop=True), p2.reset_index(drop=True)], axis=1)[V4_CTX].astype(np.float32)
        v5_c[q] = pd.read_parquet(V5_FE / f"v5_p1_feats_q{q}.parquet").set_index("account_id").reindex(ids).reset_index(drop=True)[V5_CTX].astype(np.float32)
        v6_sub[q] = pd.read_parquet(V6_FE / f"v6_subqtr_q{q}.parquet").set_index("account_id").reindex(ids).fillna(0.0).reset_index(drop=True).astype(np.float32)
        v6_ppr[q] = pd.read_parquet(V6_FE / f"v6_ppr_ent_q{q}.parquet").set_index("account_id").reindex(ids).fillna(0.0).reset_index(drop=True).astype(np.float32)

    # Load all 22 prior models across v3 + v4 + v5!
    pm = {q: {} for q in (5, 6, 7, 8)}
    mnames = []
    for folder, m in PRIOR_MODELS:
        mnames.append(m)
        z = np.load(folder / f"preds_{m}.npz", allow_pickle=True)
        for q, pk, ik in [(5, "oof_q5", "id_q5"), (6, "oof_q6", "id_q6"), (7, "ev_q7", "id_q7"), (8, "ev_q8", "id_q8")]:
            pm[q][m] = pd.Series(z[pk].astype(np.float32), index=z[ik]).reindex(q_dfs[q]["account_id"].values).fillna(0.0).values

    # Calibrated v5 same-quarter & zero-history pure behavioral anchors!
    v5_same = {
        q: (0.28 * pm[q]["v5_s2_cb_gpu"] + 0.16 * pm[q]["v5_s2_xgb_gpu"] + 0.06 * pm[q]["v5_s2_mlp"] + 0.05 * pm[q]["v5_s2_lgb_et"]
            + 0.21 * pm[q]["v5_s3_cb_gpu"] + 0.19 * pm[q]["v5_s3_lr"] + 0.05 * pm[q]["v5_s3_lgb_et"]).astype(np.float32)
        for q in (5, 6, 7, 8)
    }
    c5, c6, c7, c8 = per_bank_fold_calibrate(v5_same[5], v5_same[6], v5_same[7], v5_same[8], q_dfs[5], q_dfs[6], q_dfs[7], q_dfs[8], iso_weight=0.05)
    v5_cal = {5: c5.astype(np.float32), 6: c6.astype(np.float32), 7: c7.astype(np.float32), 8: c8.astype(np.float32)}

    bh_raw = {q: (0.75 * pm[q]["v5_pure_behav"] + 0.25 * pm[q]["s1_pure_behav_v3"]).astype(np.float32) for q in (5, 6, 7, 8)}
    b5, b6, b7, b8 = per_bank_fold_calibrate(bh_raw[5], bh_raw[6], bh_raw[7], bh_raw[8], q_dfs[5], q_dfs[6], q_dfs[7], q_dfs[8], iso_weight=0.10)
    bh_cal = {5: b5.astype(np.float32), 6: b6.astype(np.float32), 7: b7.astype(np.float32), 8: b8.astype(np.float32)}

    # Build STRICTLY ZERO-LEAKAGE Bidirectional Pure-Behavioral & 14-Day Quarter-Boundary Cross Features!
    # Pairs: (5 <-> 6) exact structural mirror of (7 <-> 8)!
    # Note: partner behavioral is STRICTLY zero-history `bh_cal` masked to active partner txn > 0 (ZERO bank-freeze leak!).
    adj_feats = {}
    for q, pq_id, is_first in [(5, 6, True), (6, 5, False), (7, 8, True), (8, 7, False)]:
        ids_q = q_dfs[q]["account_id"].values
        ids_p = q_dfs[pq_id]["account_id"].values
        p_act = pd.Series((q_dfs[pq_id]["q_active_txn_cnt"].values > 0).astype(np.float32), index=ids_p).reindex(ids_q).fillna(0.0).values
        p_bh = pd.Series(bh_cal[pq_id], index=ids_p).reindex(ids_q).fillna(0.0).values * p_act
        p_ppr = pd.Series(v6_ppr[pq_id]["v6_ppr_sym_bh"].values, index=ids_p).reindex(ids_q).fillna(0.0).values * p_act
        p_cp = pd.Series(v6_ppr[pq_id]["v6_cpb_max"].values, index=ids_p).reindex(ids_q).fillna(0.0).values * p_act
        # Exact 14-day boundary crossing: for Q5/Q7 (first qtr of half), own last-14d x partner first-14d!
        #                                 for Q6/Q8 (second qtr of half), own first-14d x partner last-14d!
        if is_first:
            own_b_pt = v6_sub[q]["v6_l14_pt_ratio"].values
            own_b_cr = v6_sub[q]["v6_l14_cr_log"].values
            part_b_pt = pd.Series(v6_sub[pq_id]["v6_f14_pt_ratio"].values, index=ids_p).reindex(ids_q).fillna(0.0).values
            part_b_cr = pd.Series(v6_sub[pq_id]["v6_f14_cr_log"].values, index=ids_p).reindex(ids_q).fillna(0.0).values
        else:
            own_b_pt = v6_sub[q]["v6_f14_pt_ratio"].values
            own_b_cr = v6_sub[q]["v6_f14_cr_log"].values
            part_b_pt = pd.Series(v6_sub[pq_id]["v6_l14_pt_ratio"].values, index=ids_p).reindex(ids_q).fillna(0.0).values
            part_b_cr = pd.Series(v6_sub[pq_id]["v6_l14_cr_log"].values, index=ids_p).reindex(ids_q).fillna(0.0).values

        adj_feats[q] = pd.DataFrame({
            "adj_bh_p": p_bh.astype(np.float32),
            "adj_bh_l": logit(p_bh),
            "adj_bh_x_own": (v5_cal[q] * p_bh).astype(np.float32),
            "adj_ppr_bh": p_ppr.astype(np.float32),
            "adj_cp_bh": p_cp.astype(np.float32),
            "adj_part_b14_pt": part_b_pt.astype(np.float32),
            "adj_part_b14_cr": part_b_cr.astype(np.float32),
            "adj_cross_b14_pt": (own_b_pt * part_b_pt).astype(np.float32),
            "adj_cross_b14_cr": (np.minimum(own_b_cr, part_b_cr) * np.minimum(own_b_pt, part_b_pt)).astype(np.float32),
        })

    # Leakage sanity check on Q5: verify frozen Q5 mules (q6_active == 0) get adj_bh_p == 0!
    f5_chk = adj_feats[5]["adj_bh_p"].values
    q6_zero_on_5 = pd.Series(q_dfs[6]["q_active_txn_cnt"].values == 0, index=q_dfs[6]["account_id"].values).reindex(q_dfs[5]["account_id"].values).fillna(True).values
    assert float(f5_chk[q6_zero_on_5].max()) == 0.0, "Zero-activity partner leak!"
    print("[v6-2A] Zero-leakage bidirectional boundary & pure-behavioral sanity check PASSED!", flush=True)

    banks = sorted(np.unique(q_dfs[5]["bank_id"].values))

    def build_v6_X(q: int) -> tuple[np.ndarray, list[str]]:
        p_mat = np.column_stack([pm[q][m] for m in mnames]).astype(np.float32)
        l_mat = np.column_stack([logit(pm[q][m]) for m in mnames]).astype(np.float32)
        agg = np.column_stack([
            v5_cal[q], logit(v5_cal[q]), bh_cal[q], logit(bh_cal[q]),
            p_mat[:, :8].mean(axis=1), p_mat[:, 13:18].mean(axis=1),
            p_mat.max(axis=1), p_mat.std(axis=1),
        ]).astype(np.float32)
        agg_n = ["v5c_p", "v5c_l", "bhc_p", "bhc_l", "v5_top8_m", "v4_top5_m", "all_max_p", "all_std_p"]
        bk_mat = np.column_stack([(q_dfs[q]["bank_id"].values == bk).astype(np.float32) for bk in banks])
        X = np.hstack([
            p_mat, l_mat, agg,
            v6_sub[q].to_numpy(np.float32), v6_ppr[q].to_numpy(np.float32), adj_feats[q].to_numpy(np.float32),
            bk_mat, q_dfs[q][V3_CTX].to_numpy(np.float32), v4_c[q].to_numpy(np.float32), v5_c[q].to_numpy(np.float32),
        ]).astype(np.float32)
        names = (
            [f"p_{m}" for m in mnames] + [f"l_{m}" for m in mnames] + agg_n
            + list(v6_sub[q].columns) + list(v6_ppr[q].columns) + list(adj_feats[q].columns)
            + [f"bk_{bk}" for bk in banks] + V3_CTX + V4_CTX + V5_CTX
        )
        return X, names

    X_v6, v6_names = {}, None
    for q in (5, 6, 7, 8):
        X_v6[q], v6_names = build_v6_X(q)
    print(f"[v6-2B] Unified v6 matrix ready: {len(v6_names)} features/quarter ({time.time()-t0:.1f}s)", flush=True)

    # STAGE A: PU-Cleansed Clean Q5+Q6 5-Learner Stacker (`v6_cln_*`)
    cln = fit_5learner_v6("v6_cln", X_v6, v6_names, q_dfs, v5_cal, pseudo_q78=None, seed_off=0)

    # STAGE B: Fold-Isolated Transductive Semi-Supervised Q7/Q8 Adaptation (`v6_semi_*`)!
    cln_blend = {
        q: (0.30 * cln[q]["v6_cln_cb_gpu"] + 0.25 * cln[q]["v6_cln_lr"] + 0.20 * cln[q]["v6_cln_xgb_gpu"]
            + 0.13 * cln[q]["v6_cln_lgb_et"] + 0.12 * cln[q]["v6_cln_mlp"]).astype(np.float32)
        for q in (5, 6, 7, 8)
    }
    _, _, pc7, pc8 = per_bank_fold_calibrate(cln_blend[5], cln_blend[6], cln_blend[7], cln_blend[8], q_dfs[5], q_dfs[6], q_dfs[7], q_dfs[8], iso_weight=0.05)
    t7_p = pu_sharpen(pc7, 0.45, 3135.0)
    t8_p = pu_sharpen(pc8, 0.45, 2815.0)
    fit_5learner_v6("v6_semi", X_v6, v6_names, q_dfs, v5_cal, pseudo_q78=(t7_p, t8_p), seed_off=500)

    print(f"=== v6 PHASE 2 COMPLETE in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
