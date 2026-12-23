"""
Step 4 & 5: Per-Bank Platt Calibration + Clean-AP Nested Multi-Family Fusion + Symmetric Quarterly (p_Q7 + p_Q8)
Hybrid + Full PR Curve Plot + Complete Validation + AP Optimisation Report.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from src.fih26_engine.config import D1_ROOT, FEATURES_DIR
from src.fih26_engine.manifest_and_guards import verify_protected_artifacts

FE_H = FEATURES_DIR / "emergency_opt"
FE_Q = FEATURES_DIR / "emergency_ap_quarterly"
OUT_S1 = Path("output/emergency_optimisation")
OUT_AP = Path("output/emergency_ap_optimisation")
REP = Path("reports/emergency_ap_optimisation")
SUB = Path("submissions/emergency_ap_optimisation")
REP.mkdir(parents=True, exist_ok=True)
SUB.mkdir(parents=True, exist_ok=True)
SAMPLE = D1_ROOT / "sample_submission_mule_accounts.csv"


def to_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def pr_summary(y: np.ndarray, s: np.ndarray) -> dict:
    n, pos = len(y), int(y.sum())
    o = np.argsort(-s, kind="stable")
    ys = y[o]
    cum = np.cumsum(ys)
    res = {
        "AP": float(average_precision_score(y, s)),
        "ROC_AUC": float(roc_auc_score(y, s)),
    }
    for pct, tag in [(0.0005, "0.05%"), (0.001, "0.1%"), (0.0025, "0.25%"), (0.005, "0.5%"),
                     (0.01, "1%"), (0.02, "2%"), (0.05, "5%"), (0.10, "10%"), (0.20, "20%")]:
        k = max(1, int(round(n * pct)))
        tp = int(cum[k - 1])
        res[f"P@{tag}"] = float(tp / k)
        res[f"R@{tag}"] = float(tp / max(1, pos))
    k_arr = np.arange(1, n + 1, dtype=np.float64)
    p_arr, r_arr = cum / k_arr, cum / max(1, pos)
    f1 = np.where(p_arr + r_arr > 0, 2 * p_arr * r_arr / (p_arr + r_arr + 1e-12), 0.0)
    res["BestF1"] = float(f1.max())
    return res


def nested_bank_platt(oof: np.ndarray, ev: np.ndarray, y: np.ndarray, folds: np.ndarray,
                      banks_tr: np.ndarray, banks_ev: np.ndarray, clean_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strictly fold-nested per-bank Platt calibration on clean labels -> equalizes P(y=1|x) across all 5 banks."""
    o_cal = np.zeros_like(oof, dtype=np.float64)
    e_cal = np.zeros_like(ev, dtype=np.float64)
    lo, le = to_logit(oof), to_logit(ev)
    for f in range(5):
        for bk in np.unique(banks_tr):
            tr = (folds != f) & (banks_tr == bk) & clean_mask
            va = (folds == f) & (banks_tr == bk)
            ev_b = banks_ev == bk
            lr = LogisticRegression(C=1.0)
            lr.fit(lo[tr][:, None], y[tr])
            o_cal[va] = lr.predict_proba(lo[va][:, None])[:, 1]
            e_cal[ev_b] += lr.predict_proba(le[ev_b][:, None])[:, 1] / 5.0
    return o_cal, e_cal


def nested_coord_weights(M: np.ndarray, y: np.ndarray, folds: np.ndarray, eval_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, k = M.shape
    oof = np.zeros(n, dtype=np.float64)
    ws = []
    for f in range(5):
        tr = (folds != f) & eval_mask
        va = folds == f
        aps = np.array([average_precision_score(y[tr], M[tr, j]) for j in range(k)])
        w = np.exp((aps - aps.max()) * 50.0)
        w /= w.sum()
        best = average_precision_score(y[tr], M[tr] @ w)
        for step in (0.12, 0.06, 0.03, 0.015):
            for j in range(k):
                for d in (-step, step):
                    c = w.copy()
                    c[j] = max(0.0, c[j] + d)
                    if c.sum() <= 0:
                        continue
                    c /= c.sum()
                    v = average_precision_score(y[tr], M[tr] @ c)
                    if v > best + 1e-7:
                        best, w = v, c
        ws.append(w)
        oof[va] = M[va] @ w
    return oof, np.mean(ws, axis=0)


def main():
    t0 = time.time()
    # 1. Load H3 / H4 metadata aligned to H3 OOF & H4 eval
    meta_h = pd.concat([pd.read_parquet(FE_H / f"meta_H{h}.parquet") for h in (1, 2, 3)], ignore_index=True)
    h3_mask = meta_h["half_block"].values == 3
    m3 = meta_h.loc[h3_mask].reset_index(drop=True)
    m4 = pd.read_parquet(FE_H / "meta_H4.parquet").reset_index(drop=True)
    ids3 = m3["account_id"].values
    ids4 = m4["account_id"].values
    y3 = m3["y_target"].values.astype(int)
    f3 = m3["fold_id"].values
    b3 = m3["bank_id"].values
    b4 = m4["bank_id"].values
    clean3 = (y3 == 1) | (m3["is_pu_uncertain_neg"].values == 0)
    q5_mask3 = clean3 & ((m3["mule_qtr_block"].values == 5) | (y3 == 0))
    q6_mask3 = clean3 & ((m3["mule_qtr_block"].values == 6) | (y3 == 0))

    # Load Submission #1 & Submission #2
    sub1_oof = pd.read_parquet("output/fih26/d1_track_a_h3_oof_scores.parquet").set_index("account_id")["oof_mule_score"].reindex(ids3).values.astype(np.float64)
    sub1_ev = pd.read_csv("submissions/fih26/portal_ready/1_mule_accounts_D1.csv", dtype={"account_id": str}).set_index("account_id")["score"].reindex(ids4).values.astype(np.float64)
    sub2_ev = pd.read_csv("submissions/emergency_optimisation/1_mule_accounts_D1_improved.csv.gz", dtype={"account_id": str}).set_index("account_id")["score"].reindex(ids4).values.astype(np.float64)

    # Load all H-level models (4 from previous sprint + xgb_hist_ap + sub1)
    h_models = {}
    for mn in ["cb_gpu_d6", "cb_gpu_d8", "lgb_et_pu2", "lgb_et_143_origpu"]:
        p = OUT_S1 / f"preds_{mn}.npz"
        if p.exists():
            z = np.load(p, allow_pickle=True)
            h_models[mn] = (z["oof"][h3_mask].astype(np.float64), z["ev_f"].astype(np.float64))
    p_xgb = OUT_AP / "preds_xgb_hist_ap.npz"
    if p_xgb.exists():
        z = np.load(p_xgb, allow_pickle=True)
        h_models["xgb_hist_ap"] = (z["oof"][h3_mask].astype(np.float64), z["ev_f"].astype(np.float64))
    h_models["sub1"] = (sub1_oof, sub1_ev)
    h_names = list(h_models.keys())
    print(f"Loaded {len(h_names)} H-level models: {h_names}", flush=True)

    # Build H-level Clean-AP Nested Blend + Per-Bank Platt Calibration
    M_h3 = np.column_stack([h_models[k][0] for k in h_names])
    M_h4 = np.column_stack([h_models[k][1] for k in h_names])
    h3_blend_raw, w_h = nested_coord_weights(M_h3, y3, f3, clean3)
    h4_blend_raw = M_h4 @ w_h
    print("H-level Clean-AP weights:", {k: round(float(w), 4) for k, w in zip(h_names, w_h)}, flush=True)

    h3_blend_cal, h4_blend_cal = nested_bank_platt(h3_blend_raw, h4_blend_raw, y3, f3, b3, b4, clean3)

    # 2. Load Quarterly Models (q_cb_gpu + q_lgb_et) & align to ids3 (Q5, Q6) and ids4 (Q7, Q8)
    q_models = {}
    for qm in ["q_cb_gpu", "q_lgb_et"]:
        p = OUT_AP / f"preds_{qm}.npz"
        if p.exists():
            z = np.load(p, allow_pickle=True)
            s5 = pd.Series(z["oof_q5"].astype(np.float64), index=z["id_q5"]).reindex(ids3).fillna(0.0).values
            s6 = pd.Series(z["oof_q6"].astype(np.float64), index=z["id_q6"]).reindex(ids3).fillna(0.0).values
            s7 = pd.Series(z["ev_q7"].astype(np.float64), index=z["id_q7"]).reindex(ids4).fillna(0.0).values
            s8 = pd.Series(z["ev_q8"].astype(np.float64), index=z["id_q8"]).reindex(ids4).fillna(0.0).values
            q_models[qm] = (s5, s6, s7, s8)
    q_names = list(q_models.keys())
    print(f"Loaded {len(q_names)} Quarterly models: {q_names}", flush=True)

    # Load quarterly active flags for exact zero-txn masking
    act5 = pd.read_parquet(FE_Q / "meta_Q5_full.parquet", columns=["account_id", "q_active_txn_cnt"]).set_index("account_id")["q_active_txn_cnt"].reindex(ids3).fillna(0).values
    act6 = pd.read_parquet(FE_Q / "meta_Q6_full.parquet", columns=["account_id", "q_active_txn_cnt"]).set_index("account_id")["q_active_txn_cnt"].reindex(ids3).fillna(0).values
    act7 = pd.read_parquet(FE_Q / "meta_Q7_full.parquet", columns=["account_id", "q_active_txn_cnt"]).set_index("account_id")["q_active_txn_cnt"].reindex(ids4).fillna(0).values
    act8 = pd.read_parquet(FE_Q / "meta_Q8_full.parquet", columns=["account_id", "q_active_txn_cnt"]).set_index("account_id")["q_active_txn_cnt"].reindex(ids4).fillna(0).values

    # Combine quarterly models & apply strictly symmetric per-bank Platt calibration (fit pooled on Q5+Q6 outer-train folds!)
    y_q5 = (m3["mule_qtr_block"].values == 5).astype(int)
    y_q6 = (m3["mule_qtr_block"].values == 6).astype(int)
    if len(q_names) >= 2:
        # Optimize Q-model weights strictly nested on pooled Q5+Q6 Clean-Neg AP
        MQ_tr = np.vstack([
            np.column_stack([q_models[k][0] for k in q_names]),
            np.column_stack([q_models[k][1] for k in q_names]),
        ])
        yQ_tr = np.concatenate([y_q5, y_q6])
        fQ_tr = np.concatenate([f3, f3])
        cQ_tr = np.concatenate([q5_mask3, q6_mask3])
        _, w_q = nested_coord_weights(MQ_tr, yQ_tr, fQ_tr, cQ_tr)
        print("Quarterly Clean-AP weights:", {k: round(float(w), 4) for k, w in zip(q_names, w_q)}, flush=True)
    else:
        w_q = np.ones(len(q_names), dtype=np.float64)

    p5_raw = sum(w * q_models[k][0] for w, k in zip(w_q, q_names))
    p6_raw = sum(w * q_models[k][1] for w, k in zip(w_q, q_names))
    p7_raw = sum(w * q_models[k][2] for w, k in zip(w_q, q_names))
    p8_raw = sum(w * q_models[k][3] for w, k in zip(w_q, q_names))

    # Per-bank Platt calibration for Quarterly probabilities (fit strictly on pooled active Q5+Q6 outer-train folds, applied symmetrically to Q5, Q6, Q7, Q8!)
    p5_cal = np.zeros_like(p5_raw)
    p6_cal = np.zeros_like(p6_raw)
    p7_cal = np.zeros_like(p7_raw)
    p8_cal = np.zeros_like(p8_raw)
    l5, l6, l7, l8 = to_logit(p5_raw), to_logit(p6_raw), to_logit(p7_raw), to_logit(p8_raw)
    for f in range(5):
        for bk in np.unique(b3):
            tr5 = (f3 != f) & (b3 == bk) & q5_mask3 & (act5 > 0)
            tr6 = (f3 != f) & (b3 == bk) & q6_mask3 & (act6 > 0)
            X_fit = np.concatenate([l5[tr5], l6[tr6]])[:, None]
            y_fit = np.concatenate([y_q5[tr5], y_q6[tr6]])
            lr = LogisticRegression(C=1.0)
            lr.fit(X_fit, y_fit)
            va_b = (f3 == f) & (b3 == bk)
            ev_b = b4 == bk
            p5_cal[va_b] = np.where(act5[va_b] > 0, lr.predict_proba(l5[va_b][:, None])[:, 1], 0.0)
            p6_cal[va_b] = np.where(act6[va_b] > 0, lr.predict_proba(l6[va_b][:, None])[:, 1], 0.0)
            p7_cal[ev_b] += np.where(act7[ev_b] > 0, lr.predict_proba(l7[ev_b][:, None])[:, 1], 0.0) / 5.0
            p8_cal[ev_b] += np.where(act8[ev_b] > 0, lr.predict_proba(l8[ev_b][:, None])[:, 1], 0.0) / 5.0

    # Symmetric Quarterly Expected Active Quarters score: (p_a + p_b) / 2
    q_h3_sum_raw = 0.5 * (p5_raw + p6_raw)
    q_h4_sum_raw = 0.5 * (p7_raw + p8_raw)
    q_h3_sum_cal = 0.5 * (p5_cal + p6_cal)
    q_h4_sum_cal = 0.5 * (p7_cal + p8_cal)

    # Evaluate ALL candidates thoroughly (including single-quarter Q5 & Q6 Clean AP!)
    cands = {
        "Sub1_baseline": (sub1_oof, sub1_ev),
        "lgb_et_143_origpu": h_models["lgb_et_143_origpu"],
        "H_blend_raw": (h3_blend_raw, h4_blend_raw),
        "H_blend_BankPlatt": (h3_blend_cal, h4_blend_cal),
        "Q_sum_raw_(pA+pB)": (q_h3_sum_raw, q_h4_sum_raw),
        "Q_sum_BankPlatt_(pA+pB)": (q_h3_sum_cal, q_h4_sum_cal),
    }
    if "xgb_hist_ap" in h_models:
        cands["xgb_hist_ap"] = h_models["xgb_hist_ap"]
    for qm in q_names:
        cands[f"{qm}_sum"] = (0.5 * (q_models[qm][0] + q_models[qm][1]), 0.5 * (q_models[qm][2] + q_models[qm][3]))

    # Symmetric Hybrids: alpha * Q_sum_cal + (1 - alpha) * H_blend_cal (both raw-scale & bank-calibrated!)
    for alpha in (0.25, 0.40, 0.50, 0.60, 0.75):
        cands[f"SYM_HYBRID_Q{int(alpha*100)}_H{int((1-alpha)*100)}_cal"] = (
            alpha * q_h3_sum_cal + (1.0 - alpha) * h3_blend_cal,
            alpha * q_h4_sum_cal + (1.0 - alpha) * h4_blend_cal,
        )
        cands[f"SYM_HYBRID_Q{int(alpha*100)}_H{int((1-alpha)*100)}_raw"] = (
            alpha * q_h3_sum_raw + (1.0 - alpha) * h3_blend_raw,
            alpha * q_h4_sum_raw + (1.0 - alpha) * h4_blend_raw,
        )

    rows = []
    for name, (o, _) in cands.items():
        mc = pr_summary(y3[clean3], o[clean3])
        mf_s = pr_summary(y3, o)
        ap_q5c = float(average_precision_score(y_q5[q5_mask3], o[q5_mask3]))
        ap_q6c = float(average_precision_score(y_q6[q6_mask3], o[q6_mask3]))
        mean_q_ap = 0.5 * (ap_q5c + ap_q6c)
        rows.append({
            "candidate": name,
            "Mean_Q5Q6_CleanAP": round(mean_q_ap, 5),
            "Q5_CleanAP": round(ap_q5c, 5),
            "Q6_CleanAP": round(ap_q6c, 5),
            "H3_CleanAP": round(mc["AP"], 5),
            "H3_FullAP": round(mf_s["AP"], 5),
            "Clean_AUC": round(mc["ROC_AUC"], 5),
            "cP@0.1%": round(mc["P@0.1%"], 4),
            "cP@0.25%": round(mc["P@0.25%"], 4),
            "cP@0.5%": round(mc["P@0.5%"], 4),
            "cP@1%": round(mc["P@1%"], 4),
            "cR@1%": round(mc["R@1%"], 4),
            "cR@2%": round(mc["R@2%"], 4),
            "cR@5%": round(mc["R@5%"], 4),
            "cBestF1": round(mc["BestF1"], 5),
        })

    # Also log single-quarter specialist OOF AP (p5_cal on Q5 alone, p6_cal on Q6 alone) to prove quarterly model quality!
    print(f"\n[Quarterly Specialist Check] p5_cal on Q5 CleanAP={average_precision_score(y_q5[q5_mask3], p5_cal[q5_mask3]):.5f} | "
          f"p6_cal on Q6 CleanAP={average_precision_score(y_q6[q6_mask3], p6_cal[q6_mask3]):.5f}", flush=True)

    res = pd.DataFrame(rows).sort_values(["Mean_Q5Q6_CleanAP", "H3_CleanAP"], ascending=False).reset_index(drop=True)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 260)
    print("\n=== FULL AP-FIRST CANDIDATE COMPARISON (SORTED BY MEAN SINGLE-QUARTER CLEAN AP!) ===")
    print(res.to_string(index=False))
    res.to_csv(REP / "model_comparison.csv", index=False)

    best_name = str(res.iloc[0]["candidate"])
    best_oof, best_ev = cands[best_name]
    print(f"\n>>> SELECTED BEST CANDIDATE: {best_name} <<<", flush=True)

    # Full PR-curve comparison plot (Sub1 vs lgb_et_143 vs Best Candidate on H3 Clean-Neg & Q5/Q6 Clean-Neg)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (title, yv, mask) in zip(
        axes,
        [("H3 Full 6-Month Clean-Neg PR Curve", y3, clean3),
         ("Single-Quarter Public-Mirror (Q5) Clean-Neg PR Curve", y_q5, q5_mask3)],
    ):
        for lbl, sc, ls in [
            ("Sub #1 Baseline", sub1_oof, "--"),
            ("Sub #2 H-Ensemble (H_blend_raw)", h3_blend_raw, "-."),
            (f"Best ({best_name})", best_oof, "-"),
        ]:
            pr, rc, _ = precision_recall_curve(yv[mask], sc[mask])
            ap = average_precision_score(yv[mask], sc[mask])
            ax.plot(rc, pr, linestyle=ls, linewidth=2.0, label=f"{lbl} (AP={ap:.4f})")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower left", fontsize=8.5)
    plt.tight_layout()
    plot_p = REP / "pr_curve_comparison.png"
    plt.savefig(plot_p, dpi=140)
    plt.close()

    # Apply train-serve parity guard for the 6,938 already-flagged H1-H3 accounts (zero hard exclusion!)
    smp = pd.read_csv(SAMPLE, usecols=["account_id"])
    ids_smp = smp["account_id"].values
    s_best = pd.Series(best_ev, index=ids4).reindex(ids_smp).values.astype(np.float64)
    s_sub1 = pd.Series(sub1_ev, index=ids4).reindex(ids_smp).values.astype(np.float64)
    s_sub2 = pd.Series(sub2_ev, index=ids4).reindex(ids_smp).values.astype(np.float64)
    prior_flag = pd.Series(m4["mule_half_block"].values > 0, index=ids4).reindex(ids_smp).fillna(False).values

    # Normalize to (0, 1] first if needed, then parity guard on prior-flagged accounts
    lo, hi = float(np.nanmin(s_best)), float(np.nanmax(s_best))
    if lo < 0.0 or hi > 1.0:
        s_best = (s_best - lo) / max(hi - lo, 1e-12)
    s_fin = np.where(prior_flag, np.minimum(s_best, np.minimum(s_sub1, s_sub2)), s_best)
    s_fin = np.clip(s_fin, 1e-7, 1.0)
    assert np.isfinite(s_fin).all() and len(s_fin) == len(smp)

    out_gz = SUB / "1_mule_accounts_D1_AP_improved.csv.gz"
    out_csv = SUB / "1_mule_accounts_D1_AP_improved.csv"
    txt = "account_id,score\n" + "\n".join(f"{a},{v:.7f}" for a, v in zip(ids_smp, s_fin)) + "\n"
    out_csv.write_text(txt, encoding="utf-8", newline="\n")
    with gzip.open(out_gz, "wt", encoding="utf-8", newline="\n", compresslevel=6) as fh:
        fh.write(txt)

    # Full read-back validation
    rb = pd.read_csv(out_gz, dtype={"account_id": str})
    with gzip.open(out_gz, "rt", encoding="utf-8") as fh:
        hdr = fh.readline().strip()
    ok = (
        hdr == "account_id,score"
        and len(rb) == 1_151_692
        and bool((rb["account_id"].values == ids_smp).all())
        and bool(rb["account_id"].is_unique)
        and bool(np.isfinite(rb["score"].values).all())
        and int(rb["score"].nunique()) > 50_000
    )
    sha_gz = hashlib.sha256(out_gz.read_bytes()).hexdigest()
    prot = verify_protected_artifacts(save_report=False)

    # Check Q7 / Q8 / BOTH composition in Top 0.25% & Top 1% of our new submission!
    import duckdb
    con = duckdb.connect()
    q_h4 = con.execute("""
    SELECT account_id,
           SUM(CASE WHEN qtr_id=7 THEN day_passthrough_amt / (cr_amt + 1.0) ELSE 0 END) AS q7_pt,
           SUM(CASE WHEN qtr_id=8 THEN day_passthrough_amt / (cr_amt + 1.0) ELSE 0 END) AS q8_pt,
           SUM(CASE WHEN qtr_id=7 THEN txn_cnt ELSE 0 END) AS q7_cnt,
           SUM(CASE WHEN qtr_id=8 THEN txn_cnt ELSE 0 END) AS q8_cnt
    FROM read_parquet('features/fih26/txn_quarterly_d1_full/*.parquet')
    WHERE qtr_id IN (7, 8) GROUP BY 1
    """).df()
    con.close()
    chk = rb.merge(q_h4, on="account_id", how="left").fillna(0).sort_values("score", ascending=False).reset_index(drop=True)
    q_comp = {}
    for k, lbl in [(1000, "Top_1000"), (2879, "Top_0.25%"), (5758, "Top_0.5%"), (11517, "Top_1.0%")]:
        t = chk.head(k)
        q_comp[lbl] = {
            "Q7_only_pt": int(((t["q7_pt"] > 0.15) & (t["q7_pt"] > 2 * t["q8_pt"])).sum()),
            "Q8_only_pt": int(((t["q8_pt"] > 0.15) & (t["q8_pt"] > 2 * t["q7_pt"])).sum()),
            "BOTH_pt": int(((t["q7_pt"] > 0.15) & (t["q8_pt"] > 0.15)).sum()),
            "Q7_zero_cnt": int((t["q7_cnt"] == 0).sum()),
            "Q8_zero_cnt": int((t["q8_cnt"] == 0).sum()),
        }

    q99 = float(np.quantile(rb["score"].values, 0.99))
    val = {
        "selected_candidate": best_name,
        "file_gz": str(out_gz),
        "size_gz_mb": round(out_gz.stat().st_size / (1024 * 1024), 2),
        "rows": int(len(rb)),
        "header": hdr,
        "valid": bool(ok),
        "sha256": sha_gz,
        "unique_scores": int(rb["score"].nunique()),
        "min_score": float(rb["score"].min()),
        "p99_score": q99,
        "max_score": float(rb["score"].max()),
        "ties_at_p99": int((rb["score"].values == q99).sum()),
        "top1pct_overlap_with_sub2": round(float(((rb["score"].values >= q99) & (s_sub2 >= np.quantile(s_sub2, 0.99))).sum() / max(1, (rb["score"].values >= q99).sum())), 4),
        "quarterly_composition": q_comp,
        "pr_curve_plot": str(plot_p),
        "protected_audit": prot,
    }
    (REP / "submission_validation.json").write_text(json.dumps(val, indent=2), encoding="utf-8")
    print("\n=== SUBMISSION VALIDATION & Q7/Q8/BOTH COMPOSITION ===")
    print(json.dumps({k: v for k, v in val.items() if k != "protected_audit"}, indent=2))
    assert ok, "VALIDATION FAILED!"
    print(f"[DONE fuse_calibrate_and_submit] in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
