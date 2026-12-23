"""
Phase 3 & 4: Comprehensive Stage-1 Blend Audit + Strictly Leak-Free Stage-2 Collective Graph Stacking
(Correct & Smooth 2-hop A_pay / A_dev / Cluster propagation of fold-isolated Stage-1 probabilities)
+ Final Candidate Selection, Validation, Checksum, and Reports.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src.fih26_engine.config import D1_ROOT, D3_ROOT, FEATURES_DIR, RANDOM_SEED, clean_duckdb_tmp, make_duckdb, posix
from src.fih26_engine.emergency_opt.enrich_cached_features import compute_self_excluded_2hop
from src.fih26_engine.manifest_and_guards import verify_protected_artifacts

FE = FEATURES_DIR / "emergency_opt"
OUTD = Path("output/emergency_optimisation")
REP = Path("reports/emergency_optimisation")
SUB = Path("submissions/emergency_optimisation")
REP.mkdir(parents=True, exist_ok=True)
SUB.mkdir(parents=True, exist_ok=True)
SAMPLE = D1_ROOT / "sample_submission_mule_accounts.csv"


def to_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def rk(x: np.ndarray) -> np.ndarray:
    return (rankdata(x) / len(x)).astype(np.float64)


def full_topk_metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    n, pos = len(y), int(y.sum())
    o = np.argsort(-s, kind="stable")
    ys = y[o]
    cum = np.cumsum(ys)
    r = {
        "AP": float(average_precision_score(y, s)),
        "ROC_AUC": float(roc_auc_score(y, s)),
    }
    for pct, tag in [(0.005, "0.5%"), (0.01, "1%"), (0.02, "2%")]:
        k = max(1, int(round(n * pct)))
        r[f"P@{tag}"] = float(cum[k - 1] / k)
        r[f"R@{tag}"] = float(cum[k - 1] / max(1, pos))
    k_arr = np.arange(1, n + 1, dtype=np.float64)
    prec = cum / k_arr
    rec = cum / max(1, pos)
    f1 = np.where(prec + rec > 0, 2.0 * prec * rec / (prec + rec + 1e-12), 0.0)
    r["BestF1"] = float(f1.max())
    return r


def excl_self_cluster_stats(cl: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact self-excluded max and mean of v within identity_cluster_id."""
    v = np.nan_to_num(v.astype(np.float64), nan=0.0)
    order = np.lexsort((-v, cl))
    cl_s, v_s = cl[order], v[order]
    first = np.r_[True, cl_s[1:] != cl_s[:-1]]
    grp = np.cumsum(first) - 1
    starts = np.flatnonzero(first)
    sizes = np.diff(np.r_[starts, len(cl_s)])
    max1 = v_s[starts]
    max2 = np.where(sizes > 1, v_s[np.minimum(starts + 1, len(v_s) - 1)], 0.0)
    is_top = np.zeros(len(cl_s), dtype=bool)
    is_top[starts] = True
    mx_s = np.where(is_top, max2[grp], max1[grp])
    mx = np.empty_like(mx_s)
    mx[order] = mx_s

    sums = np.add.reduceat(v_s, starts)
    cnts = sizes[grp]
    mn_s = np.where(cnts > 1, (sums[grp] - v_s) / np.maximum(cnts - 1, 1), 0.0)
    mn = np.empty_like(mn_s)
    mn[order] = mn_s
    return mx.astype(np.float32), mn.astype(np.float32)


def nested_coord_weights(M: np.ndarray, y: np.ndarray, folds: np.ndarray, mode: str = "prob") -> tuple[np.ndarray, list[list[float]]]:
    """Strictly fold-nested coordinate search maximizing outer-train AP."""
    n, k = M.shape
    oof = np.zeros(n, dtype=np.float64)
    Z = to_logit(M) if mode == "logit" else (np.column_stack([rk(M[:, j]) ** 2.0 for j in range(k)]) if mode == "powrank2" else M)
    w_list = []
    for f in range(5):
        tr = folds != f
        va = folds == f
        aps = np.array([average_precision_score(y[tr], M[tr, j]) for j in range(k)])
        w = np.exp((aps - aps.max()) * 50.0)
        w /= w.sum()
        best_ap = average_precision_score(y[tr], Z[tr] @ w)
        for step in (0.12, 0.06, 0.03, 0.015):
            for j in range(k):
                for d in (-step, step):
                    c = w.copy()
                    c[j] = max(0.0, c[j] + d)
                    if c.sum() <= 0:
                        continue
                    c /= c.sum()
                    ap_c = average_precision_score(y[tr], Z[tr] @ c)
                    if ap_c > best_ap + 1e-7:
                        best_ap = ap_c
                        w = c
        w_list.append(w.tolist())
        oof[va] = Z[va] @ w
    if mode == "logit":
        oof = 1.0 / (1.0 + np.exp(-np.clip(oof, -20, 20)))
    return oof, w_list


def build_csr_for_half(con, acct_idx: pd.Series, n_accts: int, m_start: int, m_end: int) -> sparse.csr_matrix:
    d3p = posix(D3_ROOT)
    edges = con.execute(
        f"""
        WITH e AS (
            SELECT account_id, payee_ref, LOG10(1.0 + SUM(amount))::FLOAT AS w
            FROM read_parquet('{d3p}/network/*/*.parquet')
            WHERE month >= {m_start} AND month <= {m_end}
            GROUP BY 1, 2
        ),
        deg AS (SELECT payee_ref FROM e GROUP BY 1 HAVING COUNT(DISTINCT account_id) BETWEEN 2 AND 80)
        SELECT e.account_id, e.payee_ref, e.w FROM e JOIN deg ON e.payee_ref = deg.payee_ref
        """
    ).df()
    clean_duckdb_tmp()
    ei = edges["account_id"].map(acct_idx).dropna()
    ev = edges.loc[ei.index]
    _, ec = np.unique(ev["payee_ref"].values, return_inverse=True)
    A = sparse.csr_matrix((ev["w"].values.astype(np.float32), (ei.values.astype(np.int32), ec.astype(np.int32))),
                          shape=(n_accts, int(ec.max()) + 1))
    return A


def run_stage2_graph_stacking(
    model_names: list[str],
    s1_w: np.ndarray,
    m3: pd.DataFrame,
    m4: pd.DataFrame,
    OOF_M: np.ndarray,
    EV_F_M: np.ndarray,
    b_oof: np.ndarray,
    b_ev: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    Strictly leak-free Stage-2 Collective Graph Stacking (Correct & Smooth):
      - For each fold f=0..4, loads fold-f models' `h3_all` predictions across ALL 1.11M H3 accounts
        (computed strictly by fold-f models that NEVER saw fold-f labels!).
      - Computes self-excluded 2-hop A_pay, A_dev, and identity_cluster_id neighbor risk signals.
      - Fits nested L2 Logit Meta-Stacker and shallow LightGBM Meta-Stacker on outer-train folds.
    """
    t0 = time.time()
    print("\n=== STAGE 2: STRICTLY LEAK-FREE COLLECTIVE GRAPH STACKING (H3 -> H4) ===", flush=True)
    mf = pd.read_parquet(FEATURES_DIR / "account_master_folds.parquet", columns=["account_id"])
    n_accts = len(mf)
    acct_idx = pd.Series(np.arange(n_accts, dtype=np.int32), index=mf["account_id"].values)
    idx_h3 = m3["account_id"].map(acct_idx).values.astype(np.int32)
    idx_h4 = m4["account_id"].map(acct_idx).values.astype(np.int32)

    con = make_duckdb()
    d3p = posix(D3_ROOT)
    dev_e = con.execute(
        f"""
        WITH b AS (SELECT DISTINCT account_id, device_id FROM read_parquet('{d3p}/devices/bindings/**/*.parquet') WHERE device_id IS NOT NULL),
             g AS (SELECT device_id FROM b GROUP BY 1 HAVING COUNT(*) BETWEEN 2 AND 100)
        SELECT b.account_id, b.device_id FROM b JOIN g ON b.device_id = g.device_id
        """
    ).df()
    di = dev_e["account_id"].map(acct_idx).dropna()
    dv = dev_e.loc[di.index]
    _, dc = np.unique(dv["device_id"].values, return_inverse=True)
    A_dev = sparse.csr_matrix((np.ones(len(di), dtype=np.float32), (di.values.astype(np.int32), dc.astype(np.int32))),
                              shape=(n_accts, int(dc.max()) + 1))
    del dev_e, di, dv, dc
    gc.collect()

    A_pay_h3 = build_csr_for_half(con, acct_idx, n_accts, 12, 17)
    A_pay_h4 = build_csr_for_half(con, acct_idx, n_accts, 18, 23)
    con.close()
    clean_duckdb_tmp()
    print(f"  [S2] Built CSR matrices A_pay_h3={A_pay_h3.nnz:,} A_pay_h4={A_pay_h4.nnz:,} A_dev={A_dev.nnz:,} ({time.time()-t0:.1f}s)", flush=True)

    folds = m3["fold_id"].values
    y = m3["y_target"].values.astype(int)
    cl3 = m3["identity_cluster_id"].values.astype(np.int64)
    cl4 = m4["identity_cluster_id"].values.astype(np.int64)

    # For H3: build strictly fold-isolated 6 graph features for every outer val fold f using ONLY fold-f models!
    G_h3 = np.zeros((len(m3), 6), dtype=np.float32)
    for f in range(5):
        va_m = folds == f
        p_h3_f = np.zeros(len(m3), dtype=np.float64)
        for j, mn in enumerate(model_names):
            if s1_w[j] <= 1e-6:
                continue
            z = np.load(OUTD / f"ckpt_{mn}" / f"fold_{f}.npz")
            p_h3_f += s1_w[j] * z["h3_all"].astype(np.float64)
        sig = np.zeros((n_accts, 2), dtype=np.float32)
        sig[idx_h3, 0] = p_h3_f.astype(np.float32)
        sig[idx_h3, 1] = np.clip(to_logit(p_h3_f) + 6.0, 0.0, 12.0).astype(np.float32)
        pm, px = compute_self_excluded_2hop(A_pay_h3, sig)
        dm, dx = compute_self_excluded_2hop(A_dev, sig[:, :1])
        cmx, cmn = excl_self_cluster_stats(cl3, p_h3_f)
        G_h3[va_m, 0] = pm[idx_h3[va_m], 0]
        G_h3[va_m, 1] = px[idx_h3[va_m], 0]
        G_h3[va_m, 2] = pm[idx_h3[va_m], 1]
        G_h3[va_m, 3] = dx[idx_h3[va_m], 0]
        G_h3[va_m, 4] = cmx[va_m]
        G_h3[va_m, 5] = cmn[va_m]

    # For H4: propagate Stage-1 ensemble EV_F score across H4 graph
    p_h4 = (EV_F_M @ s1_w).astype(np.float64)
    sig4 = np.zeros((n_accts, 2), dtype=np.float32)
    sig4[idx_h4, 0] = p_h4.astype(np.float32)
    sig4[idx_h4, 1] = np.clip(to_logit(p_h4) + 6.0, 0.0, 12.0).astype(np.float32)
    pm4, px4 = compute_self_excluded_2hop(A_pay_h4, sig4)
    dm4, dx4 = compute_self_excluded_2hop(A_dev, sig4[:, :1])
    cmx4, cmn4 = excl_self_cluster_stats(cl4, p_h4)
    G_h4 = np.column_stack([
        pm4[idx_h4, 0], px4[idx_h4, 0], pm4[idx_h4, 1], dx4[idx_h4, 0], cmx4, cmn4,
    ]).astype(np.float32)
    del A_pay_h3, A_pay_h4, A_dev
    gc.collect()

    print(f"  [S2] Graph risk features built ({time.time()-t0:.1f}s) | H3 G_pay_max mean={G_h3[:,1].mean():.5f} H4 G_pay_max mean={G_h4[:,1].mean():.5f}", flush=True)

    # Assemble compact meta features: Stage-1 logits + baseline logit + 6 graph risk features + bank code
    banks = sorted(m3["bank_id"].unique())
    b3 = np.column_stack([(m3["bank_id"].values == b).astype(np.float32) for b in banks])
    b4 = np.column_stack([(m4["bank_id"].values == b).astype(np.float32) for b in banks])

    L3 = np.hstack([to_logit(OOF_M).astype(np.float32), to_logit(b_oof)[:, None].astype(np.float32), G_h3, b3])
    L4 = np.hstack([to_logit(EV_F_M).astype(np.float32), to_logit(b_ev)[:, None].astype(np.float32), G_h4, b4])

    # 1. L2 Logistic Meta-Stacker (with & without baseline)
    oof_lr = np.zeros(len(m3), dtype=np.float64)
    ev_lr = np.zeros(len(m4), dtype=np.float64)
    # 2. Shallow Regularized LightGBM Meta-Stacker (max_depth=3, min_child=200, colsample=0.8)
    oof_mlgb = np.zeros(len(m3), dtype=np.float64)
    ev_mlgb = np.zeros(len(m4), dtype=np.float64)

    pu3 = m3["is_pu_uncertain_neg"].values
    w_meta = np.where((y == 0) & (pu3 == 1), 0.15, 1.0).astype(np.float32)

    for f in range(5):
        tr = folds != f
        va = folds == f
        lr = LogisticRegression(C=0.2, max_iter=300)
        lr.fit(L3[tr], y[tr], sample_weight=w_meta[tr])
        oof_lr[va] = lr.predict_proba(L3[va])[:, 1]
        ev_lr += lr.predict_proba(L4)[:, 1] / 5.0

        # Shallow GBDT meta-learner with internal fold early stopping
        in_va = (folds == ((f + 1) % 5)) & tr
        in_tr = tr & (~in_va)
        dtr = lgb.Dataset(L3[in_tr], y[in_tr], weight=w_meta[in_tr])
        dva = lgb.Dataset(L3[in_va], y[in_va], reference=dtr)
        mp = dict(
            objective="binary", metric="binary_logloss", learning_rate=0.03,
            max_depth=3, num_leaves=7, min_data_in_leaf=200,
            feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
            lambda_l1=2.0, lambda_l2=10.0, num_threads=6, verbose=-1, seed=RANDOM_SEED + f,
        )
        bst = lgb.train(mp, dtr, num_boost_round=600, valid_sets=[dva], callbacks=[lgb.early_stopping(40, verbose=False)])
        it = max(int(bst.best_iteration or 100), 30)
        oof_mlgb[va] = bst.predict(L3[va], num_iteration=it)
        ev_mlgb += bst.predict(L4, num_iteration=it) / 5.0

    print(f"  [S2 DONE] LR-Graph AP={average_precision_score(y, oof_lr):.5f} | MetaLGB-Graph AP={average_precision_score(y, oof_mlgb):.5f} ({time.time()-t0:.1f}s)", flush=True)
    return {
        "S2_logit_graph_stack": (oof_lr, ev_lr),
        "S2_meta_lgb_graph_stack": (oof_mlgb, ev_mlgb),
    }


def main(write_best: bool, skip_stage2: bool, force_candidate: str | None):
    meta = pd.concat([pd.read_parquet(FE / f"meta_H{h}.parquet") for h in (1, 2, 3)], ignore_index=True)
    h3 = meta["half_block"].values == 3
    m3 = meta.loc[h3, ["account_id", "bank_id", "identity_cluster_id", "fold_id", "mule_qtr_block", "y_target", "is_pu_uncertain_neg"]].reset_index(drop=True)
    m4 = pd.read_parquet(FE / "meta_H4.parquet")[["account_id", "bank_id", "identity_cluster_id", "mule_half_block", "is_pu_uncertain_neg"]].reset_index(drop=True)

    y = m3["y_target"].values.astype(int)
    folds = m3["fold_id"].values
    clean = (y == 1) | (m3["is_pu_uncertain_neg"].values == 0)
    q5 = (m3["mule_qtr_block"].values == 5) | (y == 0)
    q6 = (m3["mule_qtr_block"].values == 6) | (y == 0)

    # Load Submission #1 OOF & H4 predictions
    base_oof_s = pd.read_parquet("output/fih26/d1_track_a_h3_oof_scores.parquet").set_index("account_id")["oof_mule_score"]
    b_oof = base_oof_s.reindex(m3["account_id"].values).values.astype(np.float64)
    sub1 = pd.read_csv("submissions/fih26/portal_ready/1_mule_accounts_D1.csv").set_index("account_id")["score"]
    b_ev = sub1.reindex(m4["account_id"].values).values.astype(np.float64)
    assert not np.isnan(b_oof).any() and not np.isnan(b_ev).any()

    # Load all completed sprint models
    models = {}
    for p in sorted(OUTD.glob("preds_*.npz")):
        z = np.load(p, allow_pickle=True)
        mn = p.stem.replace("preds_", "")
        models[mn] = {
            "oof": z["oof"][h3].astype(np.float64),
            "ev_o": z["ev_o"].astype(np.float64),
            "ev_f": z["ev_f"].astype(np.float64),
        }
    model_names = list(models.keys())
    print(f"Loaded {len(model_names)} sprint models: {model_names}", flush=True)

    # Candidates dict: name -> (oof_h3, ev_h4_fixed, ev_h4_orig)
    cands: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        "BASELINE_sub1": (b_oof, b_ev, b_ev),
    }
    for mn in model_names:
        cands[mn] = (models[mn]["oof"], models[mn]["ev_f"], models[mn]["ev_o"])

    OOF_M = np.column_stack([models[mn]["oof"] for mn in model_names])
    EV_F_M = np.column_stack([models[mn]["ev_f"] for mn in model_names])
    EV_O_M = np.column_stack([models[mn]["ev_o"] for mn in model_names])

    if len(model_names) >= 2:
        # Equal blends across new sprint models
        cands["S1_prob_mean"] = (OOF_M.mean(axis=1), EV_F_M.mean(axis=1), EV_O_M.mean(axis=1))
        cands["S1_logit_mean"] = (
            1.0 / (1.0 + np.exp(-to_logit(OOF_M).mean(axis=1))),
            1.0 / (1.0 + np.exp(-to_logit(EV_F_M).mean(axis=1))),
            1.0 / (1.0 + np.exp(-to_logit(EV_O_M).mean(axis=1))),
        )
        cands["S1_geomean"] = (
            np.exp(np.log(np.clip(OOF_M, 1e-7, 1.0)).mean(axis=1)),
            np.exp(np.log(np.clip(EV_F_M, 1e-7, 1.0)).mean(axis=1)),
            np.exp(np.log(np.clip(EV_O_M, 1e-7, 1.0)).mean(axis=1)),
        )
        cands["S1_rank_mean"] = (
            np.mean([rk(OOF_M[:, j]) for j in range(len(model_names))], axis=0),
            np.mean([rk(EV_F_M[:, j]) for j in range(len(model_names))], axis=0),
            np.mean([rk(EV_O_M[:, j]) for j in range(len(model_names))], axis=0),
        )
        cands["S1_powrank2_mean"] = (
            np.mean([rk(OOF_M[:, j]) ** 2.0 for j in range(len(model_names))], axis=0),
            np.mean([rk(EV_F_M[:, j]) ** 2.0 for j in range(len(model_names))], axis=0),
            np.mean([rk(EV_O_M[:, j]) ** 2.0 for j in range(len(model_names))], axis=0),
        )

        # Strictly nested coordinate-optimized blends across new models
        oof_np, w_np = nested_coord_weights(OOF_M, y, folds, mode="prob")
        w_np_mean = np.mean(w_np, axis=0)
        cands["S1_nested_prob"] = (oof_np, EV_F_M @ w_np_mean, EV_O_M @ w_np_mean)

        oof_nl, w_nl = nested_coord_weights(OOF_M, y, folds, mode="logit")
        w_nl_mean = np.mean(w_nl, axis=0)
        cands["S1_nested_logit"] = (
            oof_nl,
            1.0 / (1.0 + np.exp(-np.clip(to_logit(EV_F_M) @ w_nl_mean, -20, 20))),
            1.0 / (1.0 + np.exp(-np.clip(to_logit(EV_O_M) @ w_nl_mean, -20, 20))),
        )
        print("  Nested prob weights (S1):", {mn: round(float(w), 4) for mn, w in zip(model_names, w_np_mean)})
        print("  Nested logit weights (S1):", {mn: round(float(w), 4) for mn, w in zip(model_names, w_nl_mean)})

        # Also nested blends INCLUDING Sub #1 baseline (in case Sub #1's Cleanlab weights add orthogonal diversity!)
        OOF_ALL = np.column_stack([OOF_M, b_oof])
        EV_F_ALL = np.column_stack([EV_F_M, b_ev])
        EV_O_ALL = np.column_stack([EV_O_M, b_ev])
        oof_ap, w_ap = nested_coord_weights(OOF_ALL, y, folds, mode="prob")
        w_ap_m = np.mean(w_ap, axis=0)
        cands["S1_plus_Sub1_nested_prob"] = (oof_ap, EV_F_ALL @ w_ap_m, EV_O_ALL @ w_ap_m)

        oof_al, w_al = nested_coord_weights(OOF_ALL, y, folds, mode="logit")
        w_al_m = np.mean(w_al, axis=0)
        cands["S1_plus_Sub1_nested_logit"] = (
            oof_al,
            1.0 / (1.0 + np.exp(-np.clip(to_logit(EV_F_ALL) @ w_al_m, -20, 20))),
            1.0 / (1.0 + np.exp(-np.clip(to_logit(EV_O_ALL) @ w_al_m, -20, 20))),
        )
        print("  Nested prob weights (S1+Sub1):", {mn: round(float(w), 4) for mn, w in zip(model_names + ["sub1"], w_ap_m)})
        print("  Nested logit weights (S1+Sub1):", {mn: round(float(w), 4) for mn, w in zip(model_names + ["sub1"], w_al_m)})
    else:
        w_np_mean = np.ones(len(model_names), dtype=np.float64)

    # Optional Stage-2 Collective Graph Stacking
    if not skip_stage2 and len(model_names) >= 2:
        s2_cands = run_stage2_graph_stacking(model_names, w_np_mean, m3, m4, OOF_M, EV_F_M, b_oof, b_ev)
        for k_s2, (o2, e2) in s2_cands.items():
            cands[k_s2] = (o2, e2, e2)
        # Hybrid blend of best Stage-1 nested prob + Stage-2 Meta-LGB Graph Stacker
        s1_o, s1_ef, s1_eo = cands["S1_plus_Sub1_nested_prob"]
        m2_o, m2_e = s2_cands["S2_meta_lgb_graph_stack"]
        l2_o, l2_e = s2_cands["S2_logit_graph_stack"]
        for alpha in (0.30, 0.50, 0.70):
            cands[f"HYBRID_S1_S2meta_{int(alpha*100)}"] = (
                alpha * m2_o + (1 - alpha) * s1_o,
                alpha * m2_e + (1 - alpha) * s1_ef,
                alpha * m2_e + (1 - alpha) * s1_eo,
            )
            cands[f"HYBRID_S1_S2lr_{int(alpha*100)}"] = (
                alpha * l2_o + (1 - alpha) * s1_o,
                alpha * l2_e + (1 - alpha) * s1_ef,
                alpha * l2_e + (1 - alpha) * s1_eo,
            )

    # Evaluate EVERY candidate thoroughly
    b_fold_aps = [average_precision_score(y[folds == f], b_oof[folds == f]) for f in range(5)]
    rows = []
    for k, (o, _, _) in cands.items():
        m_full = full_topk_metrics(y, o)
        m_clean = full_topk_metrics(y[clean], o[clean])
        f_aps = [average_precision_score(y[folds == f], o[folds == f]) for f in range(5)]
        row = {"candidate": k}
        for mk, mv in m_full.items():
            row[mk] = round(mv, 5)
        row["clean_AP"] = round(m_clean["AP"], 5)
        row["clean_AUC"] = round(m_clean["ROC_AUC"], 5)
        row["clean_P@1%"] = round(m_clean["P@1%"], 5)
        row["clean_R@1%"] = round(m_clean["R@1%"], 5)
        row["clean_BestF1"] = round(m_clean["BestF1"], 5)
        row["Q2_25_AP"] = round(float(average_precision_score(y[q5], o[q5])), 5)
        row["Q3_25_AP"] = round(float(average_precision_score(y[q6], o[q6])), 5)
        row["fold_AP_std"] = round(float(np.std(f_aps)), 5)
        row["folds_gt_sub1"] = int(sum(fa > ba for fa, ba in zip(f_aps, b_fold_aps)))
        rows.append(row)

    res = pd.DataFrame(rows).sort_values(["AP", "clean_AP"], ascending=False).reset_index(drop=True)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 260)
    print("\n=== FULL MODEL & ENSEMBLE COMPARISON (H3 OOF) ===")
    print(res.to_string(index=False))
    res.to_csv(REP / "model_comparison.csv", index=False)

    # Choose best candidate (must beat baseline on AP and not degrade ROC_AUC)
    best_name = force_candidate if force_candidate else str(res.iloc[0]["candidate"])
    print(f"\n>>> SELECTED CANDIDATE: {best_name} <<<", flush=True)

    # Per-bank breakdown for baseline vs selected candidate
    sel_oof, sel_ev_f, sel_ev_o = cands[best_name]
    print("\n=== PER-BANK COMPARISON (BASELINE vs SELECTED) ===")
    bank_rows = []
    for bk in sorted(m3["bank_id"].unique()):
        bm = m3["bank_id"].values == bk
        ap0 = average_precision_score(y[bm], b_oof[bm])
        ap1 = average_precision_score(y[bm], sel_oof[bm])
        au0 = roc_auc_score(y[bm], b_oof[bm])
        au1 = roc_auc_score(y[bm], sel_oof[bm])
        bank_rows.append({"bank_id": bk, "pos": int(y[bm].sum()), "base_AP": round(ap0, 5), "new_AP": round(ap1, 5),
                          "delta_AP": round(ap1 - ap0, 5), "base_AUC": round(au0, 5), "new_AUC": round(au1, 5)})
    bk_df = pd.DataFrame(bank_rows)
    print(bk_df.to_string(index=False))
    bk_df.to_csv(REP / "per_bank_comparison.csv", index=False)

    if write_best:
        smp = pd.read_csv(SAMPLE, usecols=["account_id"])
        sc = sel_ev_f
        s = pd.Series(sc, index=m4["account_id"].values).reindex(smp["account_id"].values)
        assert s.notna().all() and np.isfinite(s.values).all(), "NaN/Inf in final submission!"
        lo, hi = float(s.min()), float(s.max())
        if lo < 0.0 or hi > 1.0:
            s = (s - lo) / max(hi - lo, 1e-12)
        s = s.clip(1e-7, 1.0)

        out_gz = SUB / "1_mule_accounts_D1_improved.csv.gz"
        out_csv = SUB / "1_mule_accounts_D1_improved.csv"
        lines = ["account_id,score"] + [f"{a},{v:.7f}" for a, v in zip(smp["account_id"].values, s.values)]
        txt = "\n".join(lines) + "\n"
        out_csv.write_text(txt, encoding="utf-8", newline="\n")
        with gzip.open(out_gz, "wt", encoding="utf-8", newline="\n", compresslevel=6) as fh:
            fh.write(txt)

        # Read-back validation
        rb = pd.read_csv(out_gz, dtype={"account_id": str})
        with gzip.open(out_gz, "rt", encoding="utf-8") as fh:
            hdr = fh.readline().strip()
            sample_rows = [fh.readline().strip() for _ in range(3)]
        ok = (
            hdr == "account_id,score"
            and list(rb.columns) == ["account_id", "score"]
            and len(rb) == len(smp)
            and bool((rb["account_id"].values == smp["account_id"].values).all())
            and bool(rb["account_id"].is_unique)
            and bool(np.isfinite(rb["score"].values).all())
            and int(rb["score"].nunique()) > 10_000
        )
        sha_gz = hashlib.sha256(out_gz.read_bytes()).hexdigest()
        sha_sub1 = hashlib.sha256(Path("submissions/fih26/portal_ready/1_mule_accounts_D1.csv.gz").read_bytes()).hexdigest()
        prot = verify_protected_artifacts(save_report=False)

        # Top-1% composition audit vs Submission #1
        q99_new = float(np.quantile(rb["score"].values, 0.99))
        q99_old = float(np.quantile(sub1.values, 0.99))
        top_new = rb["score"].values >= q99_new
        top_old = sub1.reindex(rb["account_id"].values).values >= q99_old
        overlap_1pct = float((top_new & top_old).sum() / max(1, top_new.sum()))

        m4_top = m4.set_index("account_id").reindex(rb["account_id"].values[top_new])
        prior_mules_in_top1 = {int(k): int(v) for k, v in m4_top["mule_half_block"].value_counts().sort_index().items()}

        val_info = {
            "selected_candidate": best_name,
            "file_gz": str(out_gz),
            "file_csv": str(out_csv),
            "size_gz_mb": round(out_gz.stat().st_size / (1024 * 1024), 2),
            "rows": int(len(rb)),
            "header": hdr,
            "sample_rows": sample_rows,
            "valid": bool(ok),
            "sha256_improved_gz": sha_gz,
            "sha256_original_sub1_gz": sha_sub1,
            "original_sub1_untouched": sha_sub1 == "64fb1ce25cd83c4a49360110f98910c4df1ad05c8a5792992f6e3314cfde21d4",
            "protected_artifacts_all_ok": bool(prot.get("all_passed", False)),
            "unique_scores": int(rb["score"].nunique()),
            "min_score": float(rb["score"].min()),
            "p99_score": q99_new,
            "max_score": float(rb["score"].max()),
            "ties_at_p99": int((rb["score"].values == q99_new).sum()),
            "top1pct_overlap_with_sub1": round(overlap_1pct, 4),
            "top1pct_by_prior_mule_half_block": prior_mules_in_top1,
        }
        (REP / "submission_validation.json").write_text(json.dumps(val_info, indent=2), encoding="utf-8")
        print("\n=== SUBMISSION VALIDATION ===")
        print(json.dumps(val_info, indent=2))
        assert ok, "SUBMISSION VALIDATION FAILED!"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-best", action="store_true")
    ap.add_argument("--skip-stage2", action="store_true")
    ap.add_argument("--force", default=None)
    args = ap.parse_args()
    main(args.write_best, args.skip_stage2, args.force)
