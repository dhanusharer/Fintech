"""
Phase 6: Per-Bank Fold-Isolated Calibration, Unfiltered (Q5 Public-Mirror vs Q6 Private-Mirror)
         Pareto Frontier Audit, Comprehensive Bank Progression Report, & Non-Destructive
         Read-Back Validated Submission Generation (Strategies A, B, and C).

Strictly zero overwrites of prior verified submissions (#1-#4) or protected 11/11 legacy artifacts!
"""
from __future__ import annotations

import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src.fih26_engine.config import D1_ROOT, D5_ROOT, FEATURES_DIR
from src.fih26_engine.manifest_and_guards import verify_protected_artifacts

PANEL = FEATURES_DIR / "rank1_sprint" / "panel"
OUTD = Path("output/fih26_rank1_sprint")
REP = Path("reports/fih26_rank1_sprint")
SUB = Path("submissions/fih26/rank1_sprint")
for d in (REP, SUB):
    d.mkdir(parents=True, exist_ok=True)

SMP_D1 = D1_ROOT / "sample_submission_mule_accounts.csv"
SMP_D5 = D5_ROOT / "sample_submission_mule_accounts.csv"


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pr_metrics(y: np.ndarray, s: np.ndarray, folds: np.ndarray | None = None) -> dict:
    n, pos = len(y), int(y.sum())
    o = np.argsort(-s, kind="stable")
    ys = y[o]
    cum = np.cumsum(ys)
    k025 = max(1, int(round(n * 0.0025)))
    k100 = max(1, int(round(n * 0.01)))
    res = {
        "AP": float(average_precision_score(y, s)),
        "AUC": float(roc_auc_score(y, s)),
        "P@0.25%": float(cum[k025 - 1] / k025),
        "P@1%": float(cum[k100 - 1] / k100),
        "R@1%": float(cum[k100 - 1] / max(1, pos)),
    }
    if folds is not None:
        f_aps = [float(average_precision_score(y[folds == f], s[folds == f])) for f in range(5)]
        res["fold_mean"] = float(np.mean(f_aps))
        res["fold_std"] = float(np.std(f_aps))
        for f, fa in enumerate(f_aps):
            res[f"f{f}"] = round(fa, 5)
    return res


def per_bank_fold_calibrate(
    s5: np.ndarray, s6: np.ndarray, s7: np.ndarray, s8: np.ndarray,
    m5: pd.DataFrame, m6: pd.DataFrame, m7: pd.DataFrame, m8: pd.DataFrame,
    iso_weight: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fold-isolated per-bank Platt + Isotonic calibration -> aligned true posterior across all 5 banks!"""
    y5 = m5["y_target"].values.astype(int)
    y6 = m6["y_target"].values.astype(int)
    f5 = m5["fold_id"].values.astype(int)
    f6 = m6["fold_id"].values.astype(int)
    b5, b6, b7, b8 = m5["bank_id"].values, m6["bank_id"].values, m7["bank_id"].values, m8["bank_id"].values
    a5, a6, a7, a8 = m5["q_active_txn_cnt"].values, m6["q_active_txn_cnt"].values, m7["q_active_txn_cnt"].values, m8["q_active_txn_cnt"].values

    # CRITICAL FIX: Keep ALL is_pu_uncertain_neg==1 rows with weight 0.20 (NEVER delete PU negatives!)
    # so per-bank Platt/Isotonic calibration reflects true full-population probabilities!
    ok5 = (a5 > 0) & ((y5 == 1) | (m5["mule_qtr_block"].values == 0))
    ok6 = (a6 > 0) & ((y6 == 1) | (m6["mule_qtr_block"].values == 0))
    pu5 = m5["is_pu_uncertain_neg"].values.astype(int)
    pu6 = m6["is_pu_uncertain_neg"].values.astype(int)

    l5, l6, l7, l8 = logit(s5), logit(s6), logit(s7), logit(s8)
    c5, c6 = np.zeros_like(s5, dtype=np.float64), np.zeros_like(s6, dtype=np.float64)
    c7, c8 = np.zeros_like(s7, dtype=np.float64), np.zeros_like(s8, dtype=np.float64)

    for bk in sorted(np.unique(b5)):
        for f in range(5):
            tr5 = ok5 & (b5 == bk) & (f5 != f)
            tr6 = ok6 & (b6 == bk) & (f6 != f)
            va5 = (b5 == bk) & (f5 == f)
            va6 = (b6 == bk) & (f6 == f)
            ev7 = (b7 == bk)
            ev8 = (b8 == bk)

            x_l = np.concatenate([l5[tr5], l6[tr6]])[:, None]
            x_p = np.concatenate([s5[tr5], s6[tr6]])
            y_t = np.concatenate([y5[tr5], y6[tr6]])
            pu_t = np.concatenate([pu5[tr5], pu6[tr6]])
            sw_t = np.where((y_t == 0) & (pu_t == 1), 0.20, 1.0)

            platt = LogisticRegression(C=1.0).fit(x_l, y_t, sample_weight=sw_t)
            iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip").fit(x_p, y_t, sample_weight=sw_t)

            def cal_fn(lv, pv, actv):
                pp = platt.predict_proba(lv[:, None])[:, 1]
                pi = iso.predict(pv)
                return np.where(actv > 0, (1.0 - iso_weight) * pp + iso_weight * pi, 0.0)

            c5[va5] = cal_fn(l5[va5], s5[va5], a5[va5])
            c6[va6] = cal_fn(l6[va6], s6[va6], a6[va6])
            c7[ev7] += cal_fn(l7[ev7], s7[ev7], a7[ev7]) / 5.0
            c8[ev8] += cal_fn(l8[ev8], s8[ev8], a8[ev8]) / 5.0

    return c5, c6, c7, c8


def write_and_validate_sub(
    out_gz: Path,
    ids_eval: np.ndarray,
    scores_eval: np.ndarray,
    smp_ids: np.ndarray,
    label: str,
) -> dict:
    s = pd.Series(scores_eval.astype(np.float64), index=ids_eval).reindex(smp_ids).values
    assert np.isfinite(s).all(), f"[{label}] Non-finite scores!"
    lo, hi = float(np.min(s)), float(np.max(s))
    if lo < 0.0 or hi > 1.0:
        s = (s - lo) / max(hi - lo, 1e-12)
    s = np.clip(s, 1e-7, 1.0 - 1e-7)

    df_out = pd.DataFrame({"account_id": smp_ids, "score": np.round(s, 7)})
    with gzip.open(out_gz, "wt", encoding="utf-8", newline="") as gz:
        df_out.to_csv(gz, index=False)

    # Strict Read-Back Validation!
    rb = pd.read_csv(out_gz, dtype={"account_id": str})
    assert len(rb) == len(smp_ids), f"[{label}] Row mismatch: {len(rb)} vs {len(smp_ids)}"
    assert list(rb.columns) == ["account_id", "score"], f"[{label}] Bad columns: {list(rb.columns)}"
    assert (rb["account_id"].values == smp_ids).all(), f"[{label}] ID order mismatch!"
    assert rb["score"].notna().all() and np.isfinite(rb["score"].values).all(), f"[{label}] NaN/Inf on readback!"
    n_uniq = int(rb["score"].nunique())
    top5p = rb["score"].nlargest(int(len(rb) * 0.01)).values
    top1_ties = int(len(top5p) - len(np.unique(top5p)))
    sha = sha256_file(out_gz)
    meta = {
        "label": label,
        "path": str(out_gz).replace("\\", "/"),
        "rows": int(len(rb)),
        "size_mb": round(out_gz.stat().st_size / (1024 * 1024), 2),
        "unique_scores": n_uniq,
        "top1pct_ties": top1_ties,
        "min_score": float(rb["score"].min()),
        "max_score": float(rb["score"].max()),
        "p99_score": float(np.quantile(rb["score"].values, 0.99)),
        "sha256": sha,
        "validated": True,
    }
    print(f"  [VALIDATED SUB] {out_gz.name:54s} | rows={meta['rows']:,} | uniq={n_uniq:,} | sha={sha[:14]}...", flush=True)
    return meta


def main():
    t0 = time.time()
    print("=== PHASE 6: PER-BANK CALIBRATION, UNFILTERED PARETO AUDIT & VALIDATED SUBMISSIONS ===", flush=True)

    meta_cols = [
        "account_id", "bank_id", "fold_id", "mule_qtr_block", "mule_half_block",
        "is_pu_uncertain_neg", "y_target", "q_active_txn_cnt", "q_pt_cr_ratio", "md_pt_3d_ratio",
    ]
    m5 = pd.read_parquet(PANEL / "Q5_full.parquet", columns=meta_cols)
    m6 = pd.read_parquet(PANEL / "Q6_full.parquet", columns=meta_cols)
    m7 = pd.read_parquet(PANEL / "Q7_full.parquet", columns=meta_cols)
    m8 = pd.read_parquet(PANEL / "Q8_full.parquet", columns=meta_cols)

    # Align Q5 and Q6 onto a common H3 evaluation index (`ids_h3 = m6.account_id`, superset of m5!)
    # Note: accounts opened in Q6 have p5 = 0.0 (zero activity in Q5) — exact mirror of accounts opened in Q8!
    ids_h3 = m6["account_id"].values
    ids_h4 = m7["account_id"].values
    # Align m8 explicitly to m7's account_id order (DuckDB preserve_insertion_order=false can permute row order!)
    m8 = m8.set_index("account_id").loc[ids_h4].reset_index()
    assert (m7["account_id"].values == m8["account_id"].values).all(), "Q7/Q8 account_id alignment mismatch!"

    def load_aligned(name: str, folder: Path = OUTD) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        z = np.load(folder / f"preds_{name}.npz", allow_pickle=True)
        return (
            pd.Series(z["oof_q5"].astype(np.float64), index=z["id_q5"]).reindex(m5["account_id"].values).fillna(0.0).values,
            pd.Series(z["oof_q6"].astype(np.float64), index=z["id_q6"]).reindex(m6["account_id"].values).fillna(0.0).values,
            pd.Series(z["ev_q7"].astype(np.float64), index=z["id_q7"]).reindex(ids_h4).fillna(0.0).values,
            pd.Series(z["ev_q8"].astype(np.float64), index=z["id_q8"]).reindex(ids_h4).fillna(0.0).values,
        )

    # Load Fixed PU-Aware Stage-2 Directed RRN GNN models + Stage-1 models
    s2_lgb = load_aligned("s2_lgb_stack")
    s2_cb = load_aligned("s2_cb_gpu_stack")
    s2_xgb = load_aligned("s2_xgb_gpu_stack")
    s2_lr = load_aligned("s2_bank_platt_lr")
    s1_behav = load_aligned("s1_pure_behav_v3")
    s1_et = load_aligned("s1_lgb_et_v3")
    s1_spec = load_aligned("s1_bank_specialists")
    s1_cb = load_aligned("s1_cb_gpu_d7_v3")
    s1_xgb = load_aligned("s1_xgb_gpu_v3")
    s1_gr = load_aligned("s1_lgb_greedy_v3")
    s1_rk = load_aligned("s1_cb_gpu_rank_v3")
    s1_cons = tuple(
        0.26 * s1_et[i] + 0.20 * s1_cb[i] + 0.16 * s1_gr[i] + 0.16 * s1_spec[i]
        + 0.10 * s1_behav[i] + 0.07 * s1_xgb[i] + 0.05 * s1_rk[i]
        for i in range(4)
    )

    y5_tr = m5["y_target"].values.astype(int)
    y6_tr = m6["y_target"].values.astype(int)
    a5_tr = (y5_tr == 1) | (m5["mule_qtr_block"].values == 0)
    a6_tr = (y6_tr == 1) | (m6["mule_qtr_block"].values == 0)
    c5_tr = a5_tr & ((y5_tr == 1) | (m5["is_pu_uncertain_neg"].values == 0))
    c6_tr = a6_tr & ((y6_tr == 1) | (m6["is_pu_uncertain_neg"].values == 0))

    # Candidate blends of Fixed PU-Aware Stage-2 + Stage-1 (evaluated on BOTH FULL-POPULATION & CLEAN AP!)
    s2_prob = tuple(0.35 * s2_lgb[i] + 0.25 * s2_cb[i] + 0.25 * s2_xgb[i] + 0.15 * s2_lr[i] for i in range(4))
    s2_prob_xgb = tuple(0.25 * s2_lgb[i] + 0.25 * s2_cb[i] + 0.35 * s2_xgb[i] + 0.15 * s2_lr[i] for i in range(4))
    s2_logit = tuple(expit(0.25 * logit(s2_lgb[i]) + 0.28 * logit(s2_cb[i]) + 0.35 * logit(s2_xgb[i]) + 0.12 * logit(s2_lr[i])) for i in range(4))
    s2_logit_eq = tuple(expit(0.30 * logit(s2_lgb[i]) + 0.30 * logit(s2_cb[i]) + 0.30 * logit(s2_xgb[i]) + 0.10 * logit(s2_lr[i])) for i in range(4))
    s2_no_lr = tuple(expit(0.30 * logit(s2_lgb[i]) + 0.32 * logit(s2_cb[i]) + 0.38 * logit(s2_xgb[i])) for i in range(4))

    cands_blend = [
        ("Stage1_All7_Only", s1_cons),
        ("S2_Prob_35LGB_25CB_25XGB_15LR", s2_prob),
        ("S2_Prob_25LGB_25CB_35XGB_15LR", s2_prob_xgb),
        ("S2_Logit_25LGB_28CB_35XGB_12LR", s2_logit),
        ("S2_Logit_30LGB_30CB_30XGB_10LR", s2_logit_eq),
        ("S2_Logit_30LGB_32CB_38XGB", s2_no_lr),
        ("S2_85_S1_15_Logit", tuple(expit(0.85 * logit(s2_logit[i]) + 0.15 * logit(s1_cons[i])) for i in range(4))),
        ("S2_85_Behav_15_Logit", tuple(expit(0.85 * logit(s2_logit[i]) + 0.15 * logit(s1_behav[i])) for i in range(4))),
    ]
    best_bname, best_btup, best_bscore = None, None, -1.0
    for bname, btup in cands_blend:
        fp5 = average_precision_score(y5_tr[a5_tr], btup[0][a5_tr])
        fp6 = average_precision_score(y6_tr[a6_tr], btup[1][a6_tr])
        cp5 = average_precision_score(y5_tr[c5_tr], btup[0][c5_tr])
        cp6 = average_precision_score(y6_tr[c6_tr], btup[1][c6_tr])
        fp_m = 0.5 * (fp5 + fp6)
        cp_m = 0.5 * (cp5 + cp6)
        # Joint score rewards BOTH full-population AP (primary anti-PU-shortcut guard) AND clean AP!
        jscore = 0.60 * fp_m + 0.40 * cp_m
        print(f"  [Blend] {bname:30s} | FULL_POP Q5={fp5:.5f} Q6={fp6:.5f} M={fp_m:.5f} | CLEAN Q5={cp5:.5f} Q6={cp6:.5f} M={cp_m:.5f}", flush=True)
        if jscore > best_bscore:
            best_bscore, best_bname, best_btup = jscore, bname, btup
    print(f"  [Blend Selected] {best_bname} (joint={best_bscore:.5f})", flush=True)
    raw5, raw6, raw7, raw8 = best_btup

    # Per-bank fold-isolated PU-aware Platt+Isotonic calibration: pick optimal iso_weight on FULL_POP + CLEAN!
    best_iso, best_cal, best_cap = 0.0, None, -1.0
    for iw in (0.0, 0.10, 0.20):
        cc5, cc6, cc7, cc8 = per_bank_fold_calibrate(raw5, raw6, raw7, raw8, m5, m6, m7, m8, iso_weight=iw)
        fp_i = 0.5 * (average_precision_score(y5_tr[a5_tr], cc5[a5_tr]) + average_precision_score(y6_tr[a6_tr], cc6[a6_tr]))
        cp_i = 0.5 * (average_precision_score(y5_tr[c5_tr], cc5[c5_tr]) + average_precision_score(y6_tr[c6_tr], cc6[c6_tr]))
        sc_i = 0.60 * fp_i + 0.40 * cp_i
        print(f"  [Per-Bank Calib iso={iw:.2f}] FULL_POP Mean={fp_i:.5f} | CLEAN Mean={cp_i:.5f}", flush=True)
        if sc_i > best_cap:
            best_cap, best_iso, best_cal = sc_i, iw, (cc5, cc6, cc7, cc8)
    cal5, cal6, cal7, cal8 = best_cal
    print(f"  [Per-Bank Calib Selected] iso_weight={best_iso:.2f}", flush=True)

    # Also calibrate pure behavioral model cleanly for prior-flagged accounts (ZERO ph_lien/ph_alert inflation!)
    bcal5, bcal6, bcal7, bcal8 = per_bank_fold_calibrate(
        s1_behav[0], s1_behav[1], s1_behav[2], s1_behav[3], m5, m6, m7, m8, iso_weight=0.20
    )

    # Exact symmetric prior-flagged handling proven by TASKS.md + Sub#3->#4 audit:
    # Accounts flagged in an EARLIER quarter have huge ph_lien_log_amt even after bank freeze.
    # For immediately preceding quarter (q-1 -> q): score 100% by pure current-quarter behavioral+graph (`bcal`, ZERO ph_lien!).
    # For older prior-flagged accounts (<= q-2): down-scale `0.35 * bcal` (prevents stale frozen accounts polluting Top 3,000!).
    mq5, mq6, mq7 = m5["mule_qtr_block"].values, m6["mule_qtr_block"].values, m7["mule_qtr_block"].values
    p5_clean = np.where((mq5 > 0) & (mq5 <= 3), 0.35 * bcal5, np.where(mq5 == 4, bcal5, cal5))
    p6_clean = np.where((mq6 > 0) & (mq6 <= 4), 0.35 * bcal6, np.where(mq6 == 5, bcal6, cal6))
    p7_clean = np.where((mq7 > 0) & (mq7 <= 5), 0.35 * bcal7, np.where(mq7 == 6, bcal7, cal7))
    p8_clean = np.where((mq7 > 0) & (mq7 <= 5), 0.35 * bcal8, np.where(mq7 == 6, 0.50 * bcal8, cal8))

    # Align Q5 calibrated scores onto H3 index (m6) for joint (Q5 Public-Mirror, Q6 Private-Mirror) Pareto!
    p5_on_h3 = pd.Series(p5_clean, index=m5["account_id"].values).reindex(ids_h3).fillna(0.0).values
    p6_on_h3 = p6_clean.copy()

    # Load Submission #4 baseline (`SYM_35_SuperQ6_65_HBankPlatt`, live 0.696 AP!) for exact apples-to-apples comparison!
    sub4_ev = pd.read_csv("submissions/fih26/d1/1_mule_accounts_D1_improved.csv.gz", dtype={"account_id": str}).set_index("account_id")["score"].reindex(ids_h4).fillna(0.0).values
    # Compare single-quarter v2 baseline (`q_lgb_et_v2`) on the EXACT same clean Q5/Q6 splits!
    v2_p5, v2_p6, _, _ = load_aligned("q_lgb_et_v2", folder=Path("output/fih26_ap_sprint"))

    # 1. Single-Quarter Bank-by-Bank Progression Report (TRUE apples-to-apples new-mule Clean AP)!
    y5, y6 = m5["y_target"].values.astype(int), m6["y_target"].values.astype(int)
    f5, f6 = m5["fold_id"].values.astype(int), m6["fold_id"].values.astype(int)
    c5 = (y5 == 1) | ((m5["is_pu_uncertain_neg"].values == 0) & (m5["mule_qtr_block"].values == 0))
    c6 = (y6 == 1) | ((m6["is_pu_uncertain_neg"].values == 0) & (m6["mule_qtr_block"].values == 0))

    d5_set = set(pd.read_csv(SMP_D5, usecols=["account_id"])["account_id"].values)
    d5_m5 = c5 & m5["account_id"].isin(d5_set).values
    d5_m6 = c6 & m6["account_id"].isin(d5_set).values

    prog_rows = []
    for name, a5, a6 in [
        ("Prev_Sub4_SingleQ_(q_lgb_et_v2)", v2_p5, v2_p6),
        ("Stage1_LGB_ET_v3_(New_RRN+D2B+D4)", s1_et[0], s1_et[1]),
        ("Stage1_Bank_Specialists", s1_spec[0], s1_spec[1]),
        ("Stage1_7Model_Consensus", s1_cons[0], s1_cons[1]),
        ("Stage2_Fixed_DirectedRRN_GNN", s2_logit[0], s2_logit[1]),
        ("Stage2_Selected_Blend_Raw", raw5, raw6),
        ("Stage2_PerBank_Calib_FINAL", cal5, cal6),
    ]:
        r5 = pr_metrics(y5[c5], a5[c5], f5[c5])
        r6 = pr_metrics(y6[c6], a6[c6], f6[c6])
        fp5 = float(average_precision_score(y5[a5_tr], a5[a5_tr]))
        fp6 = float(average_precision_score(y6[a6_tr], a6[a6_tr]))
        row = {
            "stage": name,
            "FullPop_MeanAP": round(0.5 * (fp5 + fp6), 5),
            "FullPop_Q5": round(fp5, 5), "FullPop_Q6": round(fp6, 5),
            "Mean_CleanAP": round(0.5 * (r5["AP"] + r6["AP"]), 5),
            "Q5_CleanAP": round(r5["AP"], 5), "Q6_CleanAP": round(r6["AP"], 5),
            "Q5_AUC": round(r5["AUC"], 5), "Q6_AUC": round(r6["AUC"], 5),
            "Q5_R@1%": round(r5["R@1%"], 4), "Q6_R@1%": round(r6["R@1%"], 4),
            "D5_Q5_AP": round(float(average_precision_score(y5[d5_m5], a5[d5_m5])), 5),
            "D5_Q6_AP": round(float(average_precision_score(y6[d5_m6], a6[d5_m6])), 5),
        }
        for bk in sorted(np.unique(m5["bank_id"].values)):
            b5m = c5 & (m5["bank_id"].values == bk)
            b6m = c6 & (m6["bank_id"].values == bk)
            ap_b = 0.5 * (average_precision_score(y5[b5m], a5[b5m]) + average_precision_score(y6[b6m], a6[b6m]))
            row[bk] = round(float(ap_b), 4)
        prog_rows.append(row)

    prog_df = pd.DataFrame(prog_rows)
    prog_df.to_csv(REP / "bank_progression.csv", index=False)
    print("\n=== SINGLE-QUARTER BANK-BY-BANK PROGRESSION (Sub #4 v2 -> Stage-1 -> Stage-2 Directed RRN GNN) ===")
    print(prog_df.to_string(index=False))

    # 2. EXACT UNFILTERED 5-FOLD OOF (Q5 Public-Mirror vs Q6 Private-Mirror) PARETO FRONTIER!
    # Here: y5_h3 = 1 iff mule_qtr_block == 5 (Q6 mules are 0 — exact Public mirror!)
    #       y6_h3 = 1 iff mule_qtr_block == 6 (Q5 mules are 0 — exact Private mirror!)
    #       clean_h3 = all clean non-mules (mq==0 & pu==0) + Q5 mules + Q6 mules (excluding already-frozen Q1..Q4 mules from clean_h3 OR keep separate!)
    mq_h3 = m6["mule_qtr_block"].values
    y5_h3 = (mq_h3 == 5).astype(int)
    y6_h3 = (mq_h3 == 6).astype(int)
    yh3_any = ((mq_h3 == 5) | (mq_h3 == 6)).astype(int)
    clean_h3 = (yh3_any == 1) | ((m6["is_pu_uncertain_neg"].values == 0) & (mq_h3 == 0))
    f_h3 = m6["fold_id"].values

    # Live H4 activity/purity proxies
    z7 = m7["q_active_txn_cnt"].values == 0
    z8 = m8["q_active_txn_cnt"].values == 0
    b4 = m7["bank_id"].values

    fusion_grid = [
        ("StratA_Symmetric_50_50_g35", 0.50, 0.50, 0.35),
        ("StratA_Symmetric_50_50_g50", 0.50, 0.50, 0.50),
        ("StratA_Union_Prob", -1.0, -1.0, 0.0),
        ("StratB_BalancedPub_60_40_g35", 0.60, 0.40, 0.35),
        ("StratB_BalancedPub_68_32_g35", 0.68, 0.32, 0.35),
        ("StratB_BalancedPub_75_25_g30", 0.75, 0.25, 0.30),
        ("StratC_MaxPub_85_15_g25", 0.85, 0.15, 0.25),
        ("StratC_MaxPub_92_08_g20", 0.92, 0.08, 0.20),
        ("StratC_PureQ7_100_00", 1.00, 0.00, 0.00),
    ]

    pareto_rows = []
    eval_scores_map = {}
    for fname, wA, wB, gam in fusion_grid:
        if wA < 0:
            s_h3 = 1.0 - (1.0 - p5_on_h3) * (1.0 - p6_on_h3)
            s_h4 = 1.0 - (1.0 - p7_clean) * (1.0 - p8_clean)
        else:
            s_h3 = wA * p5_on_h3 + wB * p6_on_h3 + gam * (p5_on_h3 * p6_on_h3)
            s_h4 = wA * p7_clean + wB * p8_clean + gam * (p7_clean * p8_clean)
            if wA >= 0.85:
                # For Max-Public strategy, ensure zero-Q7-txn accounts never enter Top 3,500
                s_h4 = np.where(z7, s_h4 * 0.05, s_h4)
                z5_h3 = pd.Series(m5["q_active_txn_cnt"].values == 0, index=m5["account_id"].values).reindex(ids_h3).fillna(True).values
                s_h3 = np.where(z5_h3, s_h3 * 0.05, s_h3)

        eval_scores_map[fname] = s_h4
        r_pub = pr_metrics(y5_h3[clean_h3], s_h3[clean_h3], f_h3[clean_h3])
        r_prv = pr_metrics(y6_h3[clean_h3], s_h3[clean_h3], f_h3[clean_h3])
        r_h3 = pr_metrics(yh3_any[clean_h3], s_h3[clean_h3], f_h3[clean_h3])

        o4 = np.argsort(-s_h4, kind="stable")
        top3k = o4[:3134]
        top1p = o4[:11517]
        sub4_top3k = set(np.argsort(-sub4_ev, kind="stable")[:3134])
        pareto_rows.append({
            "strategy": fname,
            "Unfilt_Q5_PubAP": round(r_pub["AP"], 5),
            "Unfilt_Q6_PrvAP": round(r_prv["AP"], 5),
            "Min_Pub_Prv_AP": round(min(r_pub["AP"], r_prv["AP"]), 5),
            "Mean_Pub_Prv_AP": round(0.5 * (r_pub["AP"] + r_prv["AP"]), 5),
            "H3_Union_AP": round(r_h3["AP"], 5),
            "Q5_R@1%": round(r_pub["R@1%"], 4),
            "Q6_R@1%": round(r_prv["R@1%"], 4),
            "ovSub4@3134": int(len(set(top3k) & sub4_top3k)),
            "Top3k_q7pt": round(float(m7["q_pt_cr_ratio"].values[top3k].mean()), 3),
            "Top3k_q8pt": round(float(m8["q_pt_cr_ratio"].values[top3k].mean()), 3),
            "Top3k_puNeg": int((m7["is_pu_uncertain_neg"].values[top3k] == 1).sum()),
            "Top3k_Q7z0": int(z7[top3k].sum()),
            "Top3k_Deccan": int((b4[top3k] == "BNK_0D317PCJEW").sum()),
            "Top3k_Unnati": int((b4[top3k] == "BNK_3KC40AK69X").sum()),
            "Top3k_Meridian": int((b4[top3k] == "BNK_39NSYXAQ6V").sum()),
        })

    pareto_df = pd.DataFrame(pareto_rows)
    pareto_df.to_csv(REP / "pareto_q5_q6_report.csv", index=False)
    print("\n=== EXACT UNFILTERED 5-FOLD OOF PUBLIC (Q5) vs PRIVATE (Q6) PARETO FRONTIER ===")
    print(pareto_df.to_string(index=False))

    # 3. Write & Read-Back Validate ALL THREE Non-Destructive Candidate Submissions + D5 Lite!
    smp_d1 = pd.read_csv(SMP_D1, usecols=["account_id"])["account_id"].values
    smp_d5 = pd.read_csv(SMP_D5, usecols=["account_id"])["account_id"].values

    # Pick best symmetric variant by Mean_Pub_Prv_AP among StratA candidates
    a_cands = [r for r in pareto_rows if r["strategy"].startswith("StratA_")]
    best_a = max(a_cands, key=lambda r: (r["Mean_Pub_Prv_AP"], r["H3_Union_AP"]))["strategy"]

    print(f"\n=== WRITING & VALIDATING NON-DESTRUCTIVE SUBMISSIONS (Best Symmetric = {best_a}) ===")
    sub_meta = []
    sub_meta.append(write_and_validate_sub(
        SUB / "1_mule_accounts_D1_rank1_strategyA_symmetric.csv.gz",
        ids_h4, eval_scores_map[best_a], smp_d1, f"StrategyA_{best_a}",
    ))
    sub_meta.append(write_and_validate_sub(
        SUB / "1_mule_accounts_D1_rank1_strategyB_balanced_pub.csv.gz",
        ids_h4, eval_scores_map["StratB_BalancedPub_68_32_g35"], smp_d1, "StrategyB_68_32_g35",
    ))
    sub_meta.append(write_and_validate_sub(
        SUB / "1_mule_accounts_D1_rank1_strategyC_max_public.csv.gz",
        ids_h4, eval_scores_map["StratC_MaxPub_92_08_g20"], smp_d1, "StrategyC_92_08_g20",
    ))
    sub_meta.append(write_and_validate_sub(
        SUB / "D5_mule_accounts_rank1_symmetric.csv.gz",
        ids_h4, eval_scores_map[best_a], smp_d5, f"D5_Lite_{best_a}",
    ))

    # Verify 11/11 protected legacy artifacts!
    prot = verify_protected_artifacts(save_report=False)
    assert prot["all_match"], f"PROTECTED ARTIFACT MISMATCH: {prot}"
    print(f"\nPROTECTED SHA-256 INTEGRITY: {prot['matched']}/{prot['total']} MATCH!", flush=True)

    # Save complete validation & summary JSON
    summary = {
        "best_symmetric_strategy": best_a,
        "protected_sha256": f"{prot['matched']}/{prot['total']} MATCH",
        "submissions": sub_meta,
        "bank_progression": prog_rows,
        "pareto_frontier": pareto_rows,
    }
    (REP / "rank1_sprint_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"=== PHASE 6 COMPLETE in {(time.time()-t0):.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
