"""
v5 Phase 2: Build Unified ~655-Feature v5 Matrix (386 v3 + 154 v4 + ~115 v5 D3/Shell/D2B/C/D + within-bank ranks
            & specialized v5 Shell/D3 ECOD heads) + S5 & D3/negative_registry Fold-Isolated Label Enrichment
            -> Train 5 Diverse, VRAM-Safe 5-Fold Stage-1 Models:
               1. v5_cb_gpu_d7       (CatBoost GPU depth 7, gpu_ram_part=0.65)
               2. v5_lgb_et          (LightGBM ExtraTrees num_leaves=127, exact AP ES)
               3. v5_lgb_greedy      (LightGBM Greedy num_leaves=63, path_smooth=12)
               4. v5_bank_specialists (4 Dedicated Bank Specialists: Meridian, Sahyadri, Swift, Unnati+Deccan)
               5. v5_pure_behav      (ZERO ph_lien/ph_alert Pure Behavioral+D3+Shell+TrackB LGB-ET -> unlocks
                                      100% zero-leakage causal Q_{t-1}->Q_t temporal persistence in Phase 3!)
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from src.fih26_engine.config import D3_ROOT, FEATURES_DIR, RANDOM_SEED, posix
from src.fih26_engine.models.train_track_a_d1 import compute_fold_oof_eb_encodings
from src.fih26_engine.v4_breakthrough.v4_p3_train_v4_stage1 import (
    EB_IN,
    build_v4_delta_for_quarter,
    load_s5_extra_gold_mules,
    log_dual_metrics,
    make_fast_ap_feval,
    stream_predict_v4,
)

V3_PANEL = FEATURES_DIR / "rank1_sprint" / "panel"
V5_FE = FEATURES_DIR / "v5_private_dominance"
OUTD = Path("output/fih26_v5")
OUTD.mkdir(parents=True, exist_ok=True)


def load_d3_negreg_gold_mules() -> dict[str, int]:
    """Load D3/payees/negative_registry.parquet (strictly <= 2025-09-30 Q1..Q6!) -> {account_id: qtr_id} for train fit_sel only!"""
    con = duckdb.connect()
    p = posix(D3_ROOT / "payees" / "negative_registry.parquet")
    df = con.execute(
        f"""
        SELECT account_id,
               CASE
                   WHEN listed_ts < TIMESTAMP '2024-07-01' THEN 1
                   WHEN listed_ts < TIMESTAMP '2024-10-01' THEN 2
                   WHEN listed_ts < TIMESTAMP '2025-01-01' THEN 3
                   WHEN listed_ts < TIMESTAMP '2025-04-01' THEN 4
                   WHEN listed_ts < TIMESTAMP '2025-07-01' THEN 5
                   ELSE 6
               END::INT AS qtr_id
        FROM read_parquet('{p}')
        WHERE source = 'shared_list'
        """
    ).df()
    con.close()
    return dict(zip(df["account_id"].values, df["qtr_id"].values))


def _ecod_v5(mat: np.ndarray, grp: np.ndarray) -> np.ndarray:
    n, d = mat.shape
    sc = np.zeros(n, dtype=np.float32)
    for g in np.unique(grp):
        idx = np.flatnonzero(grp == g)
        m = len(idx)
        if m < 5:
            continue
        acc = np.zeros(m, dtype=np.float32)
        for j in range(d):
            v = np.nan_to_num(mat[idx, j], nan=0.0)
            rk = rankdata(v, method="average") / (m + 1.0)
            acc += (-np.log(np.clip(1.0 - rk, 1e-5, 1.0))).astype(np.float32)
        sc[idx] = acc / d
    return sc


def build_v5_combined_delta(q: int, ref_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Combine v4 deltas (+154 cols) + v5 Phase-1 D3/Shell/D2B/C/D features (~105 cols) + v5 ranks & ECOD (+14 cols)!"""
    d4, _ = build_v4_delta_for_quarter(q, ref_df)
    ids = ref_df["account_id"].values
    p5 = pd.read_parquet(V5_FE / f"v5_p1_feats_q{q}.parquet").set_index("account_id").reindex(ids).reset_index(drop=True)
    for c in p5.columns:
        p5[c] = p5[c].astype(np.float32)

    bk = ref_df["bank_id"].values
    pf = ref_df["product_family_code"].values if "product_family_code" in ref_df.columns else np.zeros(len(ref_df), dtype=np.int32)
    grp = np.array([f"{b}_{int(x)}" for b, x in zip(bk, pf)], dtype=object)

    def bk_pct(vals: np.ndarray) -> np.ndarray:
        out = np.zeros(len(vals), dtype=np.float32)
        v0 = np.nan_to_num(vals.astype(np.float32), nan=0.0)
        for b in np.unique(bk):
            m = bk == b
            out[m] = (rankdata(v0[m], method="average") / (m.sum() + 1.0)).astype(np.float32)
        return out

    # Unified exact CR->DR rapid turnaround across ALL 5 banks (Meridian D2B + Unnati D2C + Deccan D2D + Sahyadri/Swift!)
    is_c = bk == "BNK_3KC40AK69X"
    is_d = bk == "BNK_0D317PCJEW"
    r1h_all5 = np.where(is_c, np.nan_to_num(p5["d2c_true_r1h_cnt"].values, nan=0.0),
               np.where(is_d, np.nan_to_num(p5["d2d_true_r1h_cnt"].values, nan=0.0),
                        np.nan_to_num(d4["v4_u_true_r1h_cnt"].values, nan=0.0))).astype(np.float32)
    r1h_sh_all5 = np.where(is_c, np.nan_to_num(p5["d2c_true_r1h_amt_sh"].values, nan=0.0),
                  np.where(is_d, np.nan_to_num(p5["d2d_true_r1h_amt_sh"].values, nan=0.0),
                           np.nan_to_num(d4["v4_u_true_r1h_amt_sh"].values, nan=0.0))).astype(np.float32)

    syn5 = {}
    syn5["v5_all5_true_r1h_cnt"] = r1h_all5
    syn5["v5_all5_true_r1h_sh"] = r1h_sh_all5
    syn5["v5_bk_rk_cr_over_inc"] = bk_pct(p5["v5_cr_over_qtr_inc"].values)
    syn5["v5_bk_rk_day_pt_amt"] = bk_pct(p5["v5_max_day_pt_amt_log"].values)
    syn5["v5_bk_rk_day_pt_ratio"] = bk_pct(p5["v5_max_day_pt_ratio"].values)
    syn5["v5_bk_rk_shell_a"] = bk_pct(p5["v5_shell_score_a"].values)
    syn5["v5_bk_rk_cr_ucp"] = bk_pct(p5["v5_cr_ucp"].values)
    syn5["v5_bk_rk_net_payees"] = bk_pct(p5["d3_net_n_payees"].values)
    syn5["v5_bk_rk_dbal_cv"] = bk_pct(p5["d2b_dbal_cv"].values)
    syn5["v5_bk_rk_qtr_surge"] = bk_pct(p5["v5_cr_over_prev_qtr"].values)

    # Specialized v5 Shell-Mule ECOD + D3 Digital-Takeover ECOD!
    ec_shell = _ecod_v5(np.column_stack([
        np.log1p(np.clip(p5["v5_cr_over_qtr_inc"].values, 0, 500)),
        p5["v5_max_day_pt_ratio"].values,
        p5["v5_max_day_pt_amt_log"].values,
        np.log1p(np.clip(p5["v5_cr_ucp"].values, 0, 5000)),
        p5["v5_big_pt_days_25k"].values,
        p5["v5_max_mo_pt_ratio"].values,
    ]), grp)
    ec_d3 = _ecod_v5(np.column_stack([
        p5["d3_risky_bind_qtr_cnt"].values,
        np.log1p(np.clip(p5["d3_max_dev_shared_accts"].values, 0, 500)),
        p5["d3_ev_paste_cnt"].values,
        p5["d3_ev_a11y_cnt"].values,
        p5["d3_new_payee_cnt"].values,
        p5["d3_mob_chg_qtr_cnt"].values,
    ]), grp)
    syn5["v5_ecod_shell_mule"] = ec_shell
    syn5["v5_ecod_d3_takeover"] = ec_d3
    syn5["v5_ecod_shell_x_tb"] = (ec_shell * np.log1p(np.clip(d4["tb_rx_2hop_amt_log"].values, 0, 20) + np.clip(d4["v4_rrn_in_hipt_amt_sh"].values, 0, 2))).astype(np.float32)
    syn5["v5_ecod_d3_x_pt"] = (ec_d3 * np.clip(p5["v5_max_day_pt_ratio"].values + np.nan_to_num(ref_df["q_pt_cr_ratio"].values, nan=0.0), 0, 2)).astype(np.float32)

    comb = pd.concat([d4, p5, pd.DataFrame(syn5)], axis=1)
    return comb, list(comb.columns)


def run_global_v5(
    model: str,
    train_df: pd.DataFrame,
    v3_cols: list[str],
    v5_delta_cols: list[str],
    eval_metas: dict[int, pd.DataFrame],
    eval_deltas: dict[int, pd.DataFrame],
    s5_gold_set: set[str],
    nr_gold_map: dict[str, int],
    threads: int = 12,
) -> dict:
    out_npz = OUTD / f"preds_{model}.npz"
    if out_npz.exists():
        z = np.load(out_npz, allow_pickle=True)
        print(f"=== [{model}] ALREADY FINISHED — loaded cached ===", flush=True)
        return log_dual_metrics(model, eval_metas[5], z["oof_q5"], eval_metas[6], z["oof_q6"])

    t0 = time.time()
    eb_names = ["oof_sourced_by_eb_risk", "oof_branch_eb_risk", "oof_sourced_by_x_channel"]
    all_feat_cols = v3_cols + v5_delta_cols
    fnames = all_feat_cols + eb_names

    y_base = train_df["y_target"].values.astype(np.int8)
    folds_tr = train_df["fold_id"].values.astype(np.int8)
    cl_tr = train_df["identity_cluster_id"].values.astype(np.int64)
    es_hold = ((cl_tr * 2654435761) % 100) < 12

    is_s5_gold = (
        (y_base == 0)
        & train_df["account_id"].isin(s5_gold_set).values
        & (train_df["q_pt_cr_ratio"].values >= 0.15)
    )
    nr_q_arr = pd.Series(train_df["account_id"].values).map(nr_gold_map).fillna(-1).values.astype(np.int32)
    is_nr_gold = (
        (y_base == 0)
        & (nr_q_arr == train_df["qtr_id"].values.astype(np.int32))
        & (train_df["q_active_txn_cnt"].values > 0)
    )
    print(
        f"=== [{model}] START | train={len(train_df):,} | feats={len(fnames)} | "
        f"S5_gold={int(is_s5_gold.sum())} | D3_NR_gold={int(is_nr_gold.sum())} ===",
        flush=True,
    )

    oof_q5 = np.zeros(len(eval_metas[5]), dtype=np.float32)
    oof_q6 = np.zeros(len(eval_metas[6]), dtype=np.float32)
    ev_q7 = np.zeros(len(eval_metas[7]), dtype=np.float32)
    ev_q8 = np.zeros(len(eval_metas[8]), dtype=np.float32)
    fold_gains = []

    ck = OUTD / f"ckpt_{model}"
    ck.mkdir(exist_ok=True)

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
        w_tr = np.load(V3_PANEL / f"w_clean_fold{f}.npy").copy()
        y_tr = y_base[tr_idx].copy()

        fit_sel = ~es_hold[tr_idx]
        s5_in_fit = is_s5_gold[tr_idx] & fit_sel
        nr_in_fit = is_nr_gold[tr_idx] & fit_sel
        y_tr[s5_in_fit] = 1
        w_tr[s5_in_fit] = 0.65
        y_tr[nr_in_fit] = 1
        w_tr[nr_in_fit] = 0.75

        tr_df_eb = train_df.iloc[tr_idx][EB_IN + ["y_target"]]
        eb_tr, eb_q5, eb_q7, _ = compute_fold_oof_eb_encodings(tr_df_eb, eval_metas[5].loc[va5, EB_IN], eval_metas[7][EB_IN])
        _, eb_q6, eb_q8, _ = compute_fold_oof_eb_encodings(tr_df_eb, eval_metas[6].loc[va6, EB_IN], eval_metas[8][EB_IN])

        X_tr = np.hstack([train_df.iloc[tr_idx][all_feat_cols].to_numpy(dtype=np.float32, copy=True), eb_tr])
        fold_gain = np.zeros(len(fnames), dtype=np.float64)

        if model == "v5_cb_gpu_d7":
            from catboost import CatBoostClassifier, Pool
            ptr = Pool(X_tr[fit_sel], y_tr[fit_sel], weight=w_tr[fit_sel])
            pes = Pool(X_tr[~fit_sel], y_tr[~fit_sel], weight=w_tr[~fit_sel])
            del X_tr
            gc.collect()
            cb = CatBoostClassifier(
                iterations=2400, learning_rate=0.045, depth=7, l2_leaf_reg=10.0,
                border_count=128, task_type="GPU", gpu_ram_part=0.65, eval_metric="Logloss", metric_period=40,
                random_seed=RANDOM_SEED + 5100 + 29 * f, verbose=0,
            )
            cb.fit(ptr, eval_set=pes, early_stopping_rounds=120, verbose=False)
            it = int(cb.get_best_iteration() or 500) + 1
            pred_fn = lambda M: cb.predict_proba(M)[:, 1]
            fold_gain = np.asarray(cb.get_feature_importance(), dtype=np.float64)
            del ptr, pes
        else:
            import lightgbm as lgb
            base_p = dict(
                objective="binary", metric="None", max_bin=127, subsample_for_bin=140_000,
                bagging_freq=1, num_threads=threads, verbose=-1, feature_pre_filter=False,
            )
            if model in ("v5_lgb_et", "v5_pure_behav"):
                p = dict(
                    base_p, learning_rate=0.042, num_leaves=127, min_data_in_leaf=30, extra_trees=True,
                    feature_fraction=0.33, bagging_fraction=0.80, lambda_l1=2.5, lambda_l2=10.0,
                    seed=RANDOM_SEED + (5200 if model == "v5_lgb_et" else 5500) + 29 * f,
                )
                max_r = 1000
            elif model == "v5_lgb_greedy":
                p = dict(
                    base_p, learning_rate=0.042, num_leaves=63, min_data_in_leaf=55,
                    feature_fraction=0.38, bagging_fraction=0.85, lambda_l1=2.0, lambda_l2=10.0,
                    path_smooth=12.0, seed=RANDOM_SEED + 5300 + 29 * f,
                )
                max_r = 900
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

        p5 = stream_predict_v4(5, V3_PANEL / "Q5_full.parquet", v3_cols, eval_deltas[5], v5_delta_cols, pred_fn, eb_q5, row_mask=va5)
        p6 = stream_predict_v4(6, V3_PANEL / "Q6_full.parquet", v3_cols, eval_deltas[6], v5_delta_cols, pred_fn, eb_q6, row_mask=va6)
        p7 = stream_predict_v4(7, V3_PANEL / "Q7_full.parquet", v3_cols, eval_deltas[7], v5_delta_cols, pred_fn, eb_q7)
        p8 = stream_predict_v4(8, V3_PANEL / "Q8_full.parquet", v3_cols, eval_deltas[8], v5_delta_cols, pred_fn, eb_q8)
        del pred_fn
        if model == "v5_cb_gpu_d7":
            del cb
        else:
            del bst
        gc.collect()

        np.savez_compressed(cp, q5=p5, q6=p6, q7=p7, q8=p8, it=it, gain=fold_gain)
        oof_q5[va5] = p5
        oof_q6[va6] = p6
        ev_q7 += p7 / 5.0
        ev_q8 += p8 / 5.0
        fold_gains.append(fold_gain)

        y5v, y6v = eval_metas[5].loc[va5, "y_target"].values, eval_metas[6].loc[va6, "y_target"].values
        a5v = (y5v == 1) | (eval_metas[5].loc[va5, "mule_qtr_block"].values == 0)
        a6v = (y6v == 1) | (eval_metas[6].loc[va6, "mule_qtr_block"].values == 0)
        c5v = a5v & ((y5v == 1) | (eval_metas[5].loc[va5, "is_pu_uncertain_neg"].values == 0))
        c6v = a6v & ((y6v == 1) | (eval_metas[6].loc[va6, "is_pu_uncertain_neg"].values == 0))
        print(
            f"  [{model} f{f}] it={it:4d} | FULL_POP Q5={average_precision_score(y5v[a5v], p5[a5v]):.4f} Q6={average_precision_score(y6v[a6v], p6[a6v]):.4f} | "
            f"CLEAN Q5={average_precision_score(y5v[c5v], p5[c5v]):.4f} Q6={average_precision_score(y6v[c6v], p6[c6v]):.4f} ({time.time()-ft:.1f}s)",
            flush=True,
        )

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
    return log_dual_metrics(model, eval_metas[5], oof_q5, eval_metas[6], oof_q6)


def run_v5_bank_specialists(
    train_df: pd.DataFrame,
    v3_cols: list[str],
    v5_delta_cols: list[str],
    eval_metas: dict[int, pd.DataFrame],
    eval_deltas: dict[int, pd.DataFrame],
    s5_gold_set: set[str],
    nr_gold_map: dict[str, int],
    threads: int = 12,
) -> dict:
    out_npz = OUTD / "preds_v5_bank_specialists.npz"
    if out_npz.exists():
        z = np.load(out_npz, allow_pickle=True)
        print("=== [v5_bank_specialists] ALREADY FINISHED — loaded cached ===", flush=True)
        return log_dual_metrics("v5_bank_specialists", eval_metas[5], z["oof_q5"], eval_metas[6], z["oof_q6"])

    import lightgbm as lgb
    from catboost import CatBoostClassifier, Pool

    t0 = time.time()
    all_feat_cols = v3_cols + v5_delta_cols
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
    y_base = train_df["y_target"].values.astype(np.int8)
    cl_tr = train_df["identity_cluster_id"].values.astype(np.int64)
    es_hold = ((cl_tr * 2654435761) % 100) < 12
    is_s5_gold = (y_base == 0) & train_df["account_id"].isin(s5_gold_set).values & (train_df["q_pt_cr_ratio"].values >= 0.15)
    nr_q_arr = pd.Series(train_df["account_id"].values).map(nr_gold_map).fillna(-1).values.astype(np.int32)
    is_nr_gold = (y_base == 0) & (nr_q_arr == train_df["qtr_id"].values.astype(np.int32)) & (train_df["q_active_txn_cnt"].values > 0)

    ck = OUTD / "ckpt_v5_bank_specialists"
    ck.mkdir(exist_ok=True)
    print("=== [v5_bank_specialists] Training 4 Dedicated v5 Bank Specialists (LGB-ET + CatBoost-GPU) ===", flush=True)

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
            w_all_f = np.load(V3_PANEL / f"w_clean_fold{f}.npy")
            tr_idx = np.flatnonzero(tr_all_m & in_g_tr)
            w_tr = w_all_f[in_g_tr[tr_all_m]].copy()
            y_tr = y_base[tr_idx].copy()
            fit_sel = ~es_hold[tr_idx]
            s5_in = is_s5_gold[tr_idx] & fit_sel
            nr_in = is_nr_gold[tr_idx] & fit_sel
            y_tr[s5_in] = 1
            w_tr[s5_in] = 0.65
            y_tr[nr_in] = 1
            w_tr[nr_in] = 0.75

            tr_df_eb = train_df.iloc[tr_idx][EB_IN + ["y_target"]]
            eb_tr, eb_q5, eb_q7, _ = compute_fold_oof_eb_encodings(tr_df_eb, eval_metas[5].loc[va5, EB_IN], eval_metas[7].loc[in_g_7, EB_IN])
            _, eb_q6, eb_q8, _ = compute_fold_oof_eb_encodings(tr_df_eb, eval_metas[6].loc[va6, EB_IN], eval_metas[8].loc[in_g_8, EB_IN])

            X_tr = np.hstack([train_df.iloc[tr_idx][all_feat_cols].to_numpy(dtype=np.float32, copy=True), eb_tr])

            n_lv = 63 if gname == "unnati_deccan" else 95
            min_d = 20 if gname == "unnati_deccan" else 28
            dtr = lgb.Dataset(X_tr[fit_sel], y_tr[fit_sel], weight=w_tr[fit_sel], free_raw_data=True)
            des = lgb.Dataset(X_tr[~fit_sel], y_tr[~fit_sel], reference=dtr, free_raw_data=True)
            bst = lgb.train(
                dict(
                    objective="binary", metric="None", max_bin=127, learning_rate=0.04,
                    num_leaves=n_lv, min_data_in_leaf=min_d, extra_trees=True,
                    feature_fraction=0.35, bagging_fraction=0.80, bagging_freq=1,
                    lambda_l1=2.0, lambda_l2=10.0, num_threads=threads, verbose=-1,
                    seed=RANDOM_SEED + 5600 + 17 * f, feature_pre_filter=False,
                ),
                dtr, num_boost_round=950, valid_sets=[des],
                feval=make_fast_ap_feval(eval_every=20),
                callbacks=[lgb.early_stopping(80, first_metric_only=True, verbose=False)],
            )
            it_l = max(int(bst.best_iteration or bst.current_iteration()), 80)

            ptr = Pool(X_tr[fit_sel], y_tr[fit_sel], weight=w_tr[fit_sel])
            pes = Pool(X_tr[~fit_sel], y_tr[~fit_sel], weight=w_tr[~fit_sel])
            del X_tr, dtr, des
            gc.collect()
            cb = CatBoostClassifier(
                iterations=1800, learning_rate=0.042, depth=6, l2_leaf_reg=10.0,
                border_count=128, task_type="GPU", gpu_ram_part=0.65, eval_metric="Logloss", metric_period=40,
                random_seed=RANDOM_SEED + 5700 + 17 * f, verbose=0,
            )
            cb.fit(ptr, eval_set=pes, early_stopping_rounds=100, verbose=False)
            del ptr, pes

            pred_fn = lambda M: 0.55 * bst.predict(M, num_iteration=it_l) + 0.45 * cb.predict_proba(M)[:, 1]
            p5 = stream_predict_v4(5, V3_PANEL / "Q5_full.parquet", v3_cols, eval_deltas[5], v5_delta_cols, pred_fn, eb_q5, row_mask=va5)
            p6 = stream_predict_v4(6, V3_PANEL / "Q6_full.parquet", v3_cols, eval_deltas[6], v5_delta_cols, pred_fn, eb_q6, row_mask=va6)
            p7 = stream_predict_v4(7, V3_PANEL / "Q7_full.parquet", v3_cols, eval_deltas[7], v5_delta_cols, pred_fn, eb_q7, row_mask=in_g_7)
            p8 = stream_predict_v4(8, V3_PANEL / "Q8_full.parquet", v3_cols, eval_deltas[8], v5_delta_cols, pred_fn, eb_q8, row_mask=in_g_8)
            del pred_fn, cb, bst
            gc.collect()

            np.savez_compressed(cp, q5=p5, q6=p6, q7=p7, q8=p8)
            oof_q5[va5] = p5
            oof_q6[va6] = p6
            ev_q7[in_g_7] += p7 / 5.0
            ev_q8[in_g_8] += p8 / 5.0

        y5g = eval_metas[5].loc[in_g_5, "y_target"].values
        c5g = (y5g == 1) | ((eval_metas[5].loc[in_g_5, "is_pu_uncertain_neg"].values == 0) & (eval_metas[5].loc[in_g_5, "mule_qtr_block"].values == 0))
        y6g = eval_metas[6].loc[in_g_6, "y_target"].values
        c6g = (y6g == 1) | ((eval_metas[6].loc[in_g_6, "is_pu_uncertain_neg"].values == 0) & (eval_metas[6].loc[in_g_6, "mule_qtr_block"].values == 0))
        print(
            f"  [v5-specialist:{gname:14s}] CLEAN Q5={average_precision_score(y5g[c5g], oof_q5[in_g_5][c5g]):.5f} | "
            f"Q6={average_precision_score(y6g[c6g], oof_q6[in_g_6][c6g]):.5f} ({time.time()-gt:.1f}s)",
            flush=True,
        )

    np.savez_compressed(
        out_npz,
        oof_q5=oof_q5, id_q5=eval_metas[5]["account_id"].values,
        oof_q6=oof_q6, id_q6=eval_metas[6]["account_id"].values,
        ev_q7=ev_q7, id_q7=eval_metas[7]["account_id"].values,
        ev_q8=ev_q8, id_q8=eval_metas[8]["account_id"].values,
    )
    print(f"  [v5_bank_specialists] total runtime: {(time.time()-t0)/60:.1f} min", flush=True)
    return log_dual_metrics("v5_bank_specialists", eval_metas[5], oof_q5, eval_metas[6], oof_q6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["v5_cb_gpu_d7", "v5_lgb_et", "v5_lgb_greedy", "v5_bank_specialists", "v5_pure_behav"])
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    fn = json.loads((V3_PANEL / "feature_names.json").read_text())
    v3_all = fn["all_base"]
    v3_behav = fn["pure_behav_base"]

    meta_cols_eval = [
        "account_id", "bank_id", "branch_id", "sourced_by", "is_highrisk_open_channel",
        "identity_cluster_id", "fold_id", "mule_qtr_block", "is_pu_uncertain_neg", "y_target",
        "q_active_txn_cnt", "q_pt_cr_ratio", "md_pt_3d_ratio", "fpk_legit_d4_anchor",
        "rapid_cr_dr_1h_cnt", "rapid_cr_dr_15m_cnt", "u_r1h_amt_share", "min_gap_s",
        "cr_amt", "dr_amt", "cr_cnt", "dr_cnt", "amt_mean", "amt_std", "amt_max",
        "amt_p50", "amt_p99", "active_days", "span_days", "both_cr_dr_days",
        "merch_dr_amt", "indiv_cr_amt", "indiv_dr_amt", "bal_p10", "bal_p50", "bal_p90",
        "bal_min", "bal_max", "acct_age_at_qend_days", "d4_fd_amt_log", "rrn_rx_scam_sum_score",
        "own_vpa_in_max_dp", "md_cr_to_cash_2d_ratio", "q_csr2_pagerank", "d2b_eod_drain_ratio",
        "near_50k_cnt", "tight_50k_cnt", "round_1k_cnt", "round_5k_cnt", "round_10k_cnt",
        "n_distinct_amts", "upi_amt", "imps_amt", "max_month_amt", "max_month_cnt",
        "max_day_cr_amt", "max_day_dr_amt", "failed_cnt", "reversed_cnt", "product_family_code",
    ]
    eval_metas = {q: pd.read_parquet(V3_PANEL / f"Q{q}_full.parquet", columns=meta_cols_eval) for q in (5, 6, 7, 8)}
    eval_deltas = {}
    v5_delta_cols = None
    for q in (5, 6, 7, 8):
        eval_deltas[q], v5_delta_cols = build_v5_combined_delta(q, eval_metas[q])
    print(f"Prepared eval v5 deltas: +{len(v5_delta_cols)} features (v4+v5) across Q5..Q8 ({time.time()-t0:.1f}s)", flush=True)

    train_df = pd.read_parquet(V3_PANEL / "Q_train.parquet")
    tr_deltas = []
    for q in range(1, 7):
        sub_tr = train_df[train_df["qtr_id"] == q]
        d_q, _ = build_v5_combined_delta(q, sub_tr)
        d_q.index = sub_tr.index
        tr_deltas.append(d_q)
    tr_delta_all = pd.concat(tr_deltas).reindex(train_df.index)
    train_df = pd.concat([train_df, tr_delta_all], axis=1)
    del tr_deltas, tr_delta_all
    gc.collect()
    (OUTD / "v5_feature_names.json").write_text(json.dumps({
        "v3_all": v3_all, "v3_behav": v3_behav, "v5_delta_cols": v5_delta_cols
    }, indent=2))
    print(f"Loaded v5 Q_train {train_df.shape} (total={len(v3_all)+len(v5_delta_cols)} feats, {time.time()-t0:.1f}s)", flush=True)

    s5_gold_set = load_s5_extra_gold_mules()
    nr_gold_map = load_d3_negreg_gold_mules()
    print(f"Loaded gold enrichment sets: S5={len(s5_gold_set):,}, D3_negreg_shared={len(nr_gold_map):,}", flush=True)

    summary = []
    for m in args.models:
        if m == "v5_bank_specialists":
            summary.append(run_v5_bank_specialists(train_df, v3_all, v5_delta_cols, eval_metas, eval_deltas, s5_gold_set, nr_gold_map, threads=args.threads))
        elif m == "v5_pure_behav":
            summary.append(run_global_v5(m, train_df, v3_behav, v5_delta_cols, eval_metas, eval_deltas, s5_gold_set, nr_gold_map, threads=args.threads))
        else:
            summary.append(run_global_v5(m, train_df, v3_all, v5_delta_cols, eval_metas, eval_deltas, s5_gold_set, nr_gold_map, threads=args.threads))

    (OUTD / "v5_stage1_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"=== v5 PHASE 2 COMPLETE in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
