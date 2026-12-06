"""
v5 Phase 4: Exact Progression Audit (Sub#4 -> v3 [0.900/0.309] -> v4 [0.913/0.491] -> v5 Grandmaster!),
            Temporal Causal Refiner OOF Validation Gate, PU-Decompressed Temperature-Sharpened Variational
            Pareto Frontier Solver (anchored strictly to LIVE 0.913 Public / 0.491 Private!),
            Non-Destructive Read-Back Validated Submissions (`submissions/fih26/v5/`), and 11/11 Protected SHA-256 Check!
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score

from src.fih26_engine.config import D1_ROOT, D5_ROOT, FEATURES_DIR
from src.fih26_engine.manifest_and_guards import verify_protected_artifacts
from src.fih26_engine.rank1_sprint.calibrate_pareto_and_submit import (
    per_bank_fold_calibrate,
    pr_metrics,
    write_and_validate_sub,
)

V3_PANEL = FEATURES_DIR / "rank1_sprint" / "panel"
V3_OUTD = Path("output/fih26_rank1_sprint")
V4_OUTD = Path("output/fih26_v4")
V5_OUTD = Path("output/fih26_v5")
REP = Path("reports/fih26_v5")
SUB = Path("submissions/fih26/v5")
for d in (REP, SUB):
    d.mkdir(parents=True, exist_ok=True)

SMP_D1 = D1_ROOT / "sample_submission_mule_accounts.csv"
SMP_D5 = D5_ROOT / "sample_submission_mule_accounts.csv"


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def pu_decompress_sharpen(p: np.ndarray, temp: float, target_sum: float) -> np.ndarray:
    """PU-Debiased temperature sharpening in logit space preserving exact expected true-mule count!"""
    lp = logit(p)
    lo, hi = -15.0, 15.0
    for _ in range(42):
        mid = 0.5 * (lo + hi)
        if expit((lp + mid) / temp).sum() > target_sum:
            hi = mid
        else:
            lo = mid
    return expit((lp + 0.5 * (lo + hi)) / temp)


def exact_eap(s: np.ndarray, p_true: np.ndarray) -> float:
    o = np.argsort(-s, kind="stable")
    po = p_true[o]
    cum = np.cumsum(po)
    r = np.arange(1, len(po) + 1, dtype=np.float64)
    return float(np.sum(po * (1.0 + (cum - po)) / r) / np.sum(po))


def main():
    t0 = time.time()
    print("=== v5 PHASE 4: FULL AUDIT, TEMPORAL GATE, PU-DEBIASED VARIATIONAL PARETO & VALIDATED v5 SUBMISSIONS ===", flush=True)

    mcols = [
        "account_id", "bank_id", "fold_id", "mule_qtr_block",
        "is_pu_uncertain_neg", "y_target", "q_active_txn_cnt", "q_pt_cr_ratio",
    ]
    m5 = pd.read_parquet(V3_PANEL / "Q5_full.parquet", columns=mcols)
    m6 = pd.read_parquet(V3_PANEL / "Q6_full.parquet", columns=mcols)
    m7 = pd.read_parquet(V3_PANEL / "Q7_full.parquet", columns=mcols)
    m8 = pd.read_parquet(V3_PANEL / "Q8_full.parquet", columns=mcols).set_index("account_id").loc[m7["account_id"].values].reset_index()

    ids_h3 = m6["account_id"].values
    ids_h4 = m7["account_id"].values

    def ld(name: str, folder: Path = V5_OUTD, has_q5: bool = True):
        z = np.load(folder / f"preds_{name}.npz", allow_pickle=True)
        q5 = pd.Series(z["oof_q5"].astype(np.float64), index=z["id_q5"]).reindex(m5["account_id"].values).fillna(0.0).values if has_q5 else None
        q6 = pd.Series(z["oof_q6"].astype(np.float64), index=z["id_q6"]).reindex(m6["account_id"].values).fillna(0.0).values
        q7 = pd.Series(z["ev_q7"].astype(np.float64), index=z["id_q7"]).reindex(ids_h4).fillna(0.0).values
        q8 = pd.Series(z["ev_q8"].astype(np.float64), index=z["id_q8"]).reindex(ids_h4).fillna(0.0).values
        return q5, q6, q7, q8

    # Prior anchors: Sub#4 (v2), v3 (0.900), v4 (0.913/0.491)!
    v2_et = ld("q_lgb_et_v2", Path("output/fih26_ap_sprint"))
    v3_s2 = tuple(
        0.25 * a + 0.25 * b + 0.35 * c + 0.15 * d
        for a, b, c, d in zip(
            ld("s2_lgb_stack", V3_OUTD), ld("s2_cb_gpu_stack", V3_OUTD),
            ld("s2_xgb_gpu_stack", V3_OUTD), ld("s2_bank_platt_lr", V3_OUTD),
        )
    )
    v4_s5 = tuple(
        0.30 * a + 0.18 * b + 0.08 * c + 0.22 * d + 0.22 * e
        for a, b, c, d, e in zip(
            ld("v4_s2_cb_gpu", V4_OUTD), ld("v4_s2_xgb_gpu", V4_OUTD),
            ld("v4_s2_mlp", V4_OUTD), ld("v4_s3_cb_gpu", V4_OUTD), ld("v4_s3_lr", V4_OUTD),
        )
    )
    v4_core = tuple(0.90 * v4_s5[i] + 0.10 * v3_s2[i] for i in range(4))

    # v5 Stage-1, Round-1 (5 learners incl. MLP), Round-2 (4 learners), and Causal Temporal Refiner (Q6/Q7/Q8)!
    v5_s1_cb, v5_s1_et, v5_s1_gr, v5_s1_sp, v5_bh = (
        ld("v5_cb_gpu_d7"), ld("v5_lgb_et"), ld("v5_lgb_greedy"), ld("v5_bank_specialists"), ld("v5_pure_behav")
    )
    v3_bh = ld("s1_pure_behav_v3", V3_OUTD)
    behav_blend = tuple(0.75 * v5_bh[i] + 0.25 * v3_bh[i] for i in range(4))

    r1_cb, r1_xgb, r1_lgb, r1_mlp, r1_lr = (
        ld("v5_s2_cb_gpu"), ld("v5_s2_xgb_gpu"), ld("v5_s2_lgb_et"), ld("v5_s2_mlp"), ld("v5_s2_lr")
    )
    r2_cb, r2_xgb, r2_lgb, r2_lr = (
        ld("v5_s3_cb_gpu"), ld("v5_s3_xgb_gpu"), ld("v5_s3_lgb_et"), ld("v5_s3_lr")
    )
    tmp_cb, tmp_xgb, tmp_lgb, tmp_lr = (
        ld("v5_tmp_cb_gpu", has_q5=False), ld("v5_tmp_xgb_gpu", has_q5=False),
        ld("v5_tmp_lgb_et", has_q5=False), ld("v5_tmp_lr", has_q5=False),
    )

    y5, y6 = m5["y_target"].values.astype(int), m6["y_target"].values.astype(int)
    f5, f6 = m5["fold_id"].values.astype(int), m6["fold_id"].values.astype(int)
    a5_m = (y5 == 1) | (m5["mule_qtr_block"].values == 0)
    a6_m = (y6 == 1) | (m6["mule_qtr_block"].values == 0)
    c5_m = a5_m & ((y5 == 1) | (m5["is_pu_uncertain_neg"].values == 0))
    c6_m = a6_m & ((y6 == 1) | (m6["is_pu_uncertain_neg"].values == 0))

    # 1. Select optimal same-quarter v5 Core blend on BOTH Full-Pop & Clean AP!
    s5_r1 = tuple(0.32 * r1_cb[i] + 0.24 * r1_xgb[i] + 0.16 * r1_lgb[i] + 0.14 * r1_mlp[i] + 0.14 * r1_lr[i] for i in range(4))
    s5_r2 = tuple(0.36 * r2_cb[i] + 0.36 * r2_lr[i] + 0.14 * r2_xgb[i] + 0.14 * r2_lgb[i] for i in range(4))
    s5_sup5 = tuple(0.30 * r1_cb[i] + 0.18 * r1_xgb[i] + 0.08 * r1_mlp[i] + 0.22 * r2_cb[i] + 0.22 * r2_lr[i] for i in range(4))
    s5_sup6 = tuple(0.28 * r1_cb[i] + 0.16 * r1_xgb[i] + 0.06 * r1_mlp[i] + 0.05 * r1_lgb[i] + 0.21 * r2_cb[i] + 0.19 * r2_lr[i] + 0.05 * r2_lgb[i] for i in range(4))
    s5_v4_85_15 = tuple(0.85 * s5_sup6[i] + 0.15 * v4_core[i] for i in range(4))
    s5_v4_75_25 = tuple(0.75 * s5_sup6[i] + 0.25 * v4_core[i] for i in range(4))
    s5_top7_v4 = tuple(
        0.22 * r1_cb[i] + 0.12 * r1_xgb[i] + 0.08 * r1_lgb[i] + 0.06 * r1_mlp[i]
        + 0.16 * r2_cb[i] + 0.24 * r2_lr[i] + 0.12 * v4_core[i]
        for i in range(4)
    )
    s5_logit = tuple(expit(0.85 * logit(s5_sup6[i]) + 0.15 * logit(v4_core[i])) for i in range(4))

    cands = [
        ("v4_FINAL_Core_(0.913/0.491)", v4_core),
        ("v5_R1_4Graph_5Learner", s5_r1),
        ("v5_R2_IterGNN", s5_r2),
        ("v5_Super5_MLP", s5_sup5),
        ("v5_Super6_FullDiv", s5_sup6),
        ("v5_Top7_Plus_v4_Prob", s5_top7_v4),
        ("v5_85_v4_15_Prob", s5_v4_85_15),
        ("v5_75_v4_25_Prob", s5_v4_75_25),
        ("v5_85_v4_15_Logit", s5_logit),
    ]
    best_name, best_tup, best_j = None, None, -1.0
    for nm, tup in cands:
        fp5, fp6 = average_precision_score(y5[a5_m], tup[0][a5_m]), average_precision_score(y6[a6_m], tup[1][a6_m])
        cp5, cp6 = average_precision_score(y5[c5_m], tup[0][c5_m]), average_precision_score(y6[c6_m], tup[1][c6_m])
        js = 0.58 * 0.5 * (fp5 + fp6) + 0.42 * 0.5 * (cp5 + cp6)
        print(f"  [Blend] {nm:28s} | FULL_POP Q5={fp5:.5f} Q6={fp6:.5f} M={0.5*(fp5+fp6):.5f} | CLEAN Q5={cp5:.5f} Q6={cp6:.5f} M={0.5*(cp5+cp6):.5f}", flush=True)
        if nm != "v4_FINAL_Core_(0.913/0.491)" and js > best_j:
            best_j, best_name, best_tup = js, nm, tup
    print(f"  [Selected Same-Q v5 Core] {best_name} (joint={best_j:.5f})", flush=True)

    # 2. STRICT OOF VALIDATION GATE FOR CAUSAL TEMPORAL REFINER (Q5->Q6 -> Q6->Q7 & Q7->Q8)!
    # Use clean regularized v5_tmp_lr (0.3305 FP / 0.7494 CL!) + v5_tmp_cb_gpu (0.3174 FP / 0.7401 CL!) — zero overfit trees!
    tmp_blend = (
        None,
        0.78 * tmp_lr[1] + 0.22 * tmp_cb[1],
        0.78 * tmp_lr[2] + 0.22 * tmp_cb[2],
        0.78 * tmp_lr[3] + 0.22 * tmp_cb[3],
    )
    best_tw, best_tj = 0.0, 0.58 * average_precision_score(y6[a6_m], best_tup[1][a6_m]) + 0.42 * average_precision_score(y6[c6_m], best_tup[1][c6_m])
    print("\n=== CAUSAL TEMPORAL REFINER OOF GATE (Q5->Q6, ZERO-LEAKAGE) ===")
    for tw in (0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90):
        q6_t = (1.0 - tw) * best_tup[1] + tw * tmp_blend[1]
        fp6, cp6 = average_precision_score(y6[a6_m], q6_t[a6_m]), average_precision_score(y6[c6_m], q6_t[c6_m])
        tj = 0.58 * fp6 + 0.42 * cp6
        print(f"  temporal_w={tw:.2f} | Q6 FULL_POP={fp6:.5f} | Q6 CLEAN={cp6:.5f} | joint={tj:.5f}", flush=True)
        if tj > best_tj + 1e-5:
            best_tj, best_tw = tj, tw
    print(f"  [Temporal Gate Selected] temporal_w={best_tw:.2f}", flush=True)

    final_tup = (
        best_tup[0],
        (1.0 - best_tw) * best_tup[1] + best_tw * tmp_blend[1],
        (1.0 - best_tw) * best_tup[2] + best_tw * tmp_blend[2],
        (1.0 - best_tw) * best_tup[3] + best_tw * tmp_blend[3],
    )

    # 3. Complete Bank-by-Bank Progression Table (Sub#4 -> v3 -> v4 -> v5)!
    d5_set = set(pd.read_csv(SMP_D5, usecols=["account_id"])["account_id"].values)
    d5_m5 = c5_m & m5["account_id"].isin(d5_set).values
    d5_m6 = c6_m & m6["account_id"].isin(d5_set).values
    v5_s1_cons = tuple(0.32 * v5_s1_cb[i] + 0.28 * v5_s1_et[i] + 0.22 * v5_s1_gr[i] + 0.18 * v5_s1_sp[i] for i in range(4))

    prog_rows = []
    for nm, a5, a6 in [
        ("Sub4_SingleQ_(v2_0.696)", v2_et[0], v2_et[1]),
        ("v3_Core_(0.900/0.309)", v3_s2[0], v3_s2[1]),
        ("v4_Core_(0.913/0.491)", v4_core[0], v4_core[1]),
        ("v5_Stage1_4Model_660f", v5_s1_cons[0], v5_s1_cons[1]),
        ("v5_SameQ_4Graph_GNN", best_tup[0], best_tup[1]),
        ("v5_FINAL_Core_+Temporal", final_tup[0], final_tup[1]),
    ]:
        r5, r6 = pr_metrics(y5[c5_m], a5[c5_m], f5[c5_m]), pr_metrics(y6[c6_m], a6[c6_m], f6[c6_m])
        fp5, fp6 = float(average_precision_score(y5[a5_m], a5[a5_m])), float(average_precision_score(y6[a6_m], a6[a6_m]))
        row = {
            "stage": nm,
            "FullPop_Mean": round(0.5 * (fp5 + fp6), 5),
            "FullPop_Q5": round(fp5, 5), "FullPop_Q6": round(fp6, 5),
            "Clean_Mean": round(0.5 * (r5["AP"] + r6["AP"]), 5),
            "Clean_Q5": round(r5["AP"], 5), "Clean_Q6": round(r6["AP"], 5),
            "AUC_Mean": round(0.5 * (r5["AUC"] + r6["AUC"]), 5),
            "R@1%_Q5": round(r5["R@1%"], 4), "R@1%_Q6": round(r6["R@1%"], 4),
            "D5_Mean": round(0.5 * (average_precision_score(y5[d5_m5], a5[d5_m5]) + average_precision_score(y6[d5_m6], a6[d5_m6])), 5),
        }
        for bk in sorted(np.unique(m5["bank_id"].values)):
            b5m, b6m = c5_m & (m5["bank_id"].values == bk), c6_m & (m6["bank_id"].values == bk)
            row[bk[-4:]] = round(0.5 * (average_precision_score(y5[b5m], a5[b5m]) + average_precision_score(y6[b6m], a6[b6m])), 4)
        prog_rows.append(row)

    prog_df = pd.DataFrame(prog_rows)
    prog_df.to_csv(REP / "v5_bank_progression.csv", index=False)
    print("\n=== v5 SINGLE-QUARTER PROGRESSION (Sub#4 -> v3 -> v4 [0.913/0.491] -> v5) ===")
    print(prog_df.to_string(index=False))

    # 4. Per-Bank Fold-Isolated Calibration (iso_weight sweep) + PU-Decompressed Sharpening!
    best_iso, best_cal, best_cap = 0.15, None, -1.0
    for iw in (0.0, 0.10, 0.15, 0.20):
        cc5, cc6, cc7, cc8 = per_bank_fold_calibrate(final_tup[0], final_tup[1], final_tup[2], final_tup[3], m5, m6, m7, m8, iso_weight=iw)
        fp_i = 0.5 * (average_precision_score(y5[a5_m], cc5[a5_m]) + average_precision_score(y6[a6_m], cc6[a6_m]))
        cp_i = 0.5 * (average_precision_score(y5[c5_m], cc5[c5_m]) + average_precision_score(y6[c6_m], cc6[c6_m]))
        sc_i = 0.55 * fp_i + 0.45 * cp_i
        print(f"  [Per-Bank Calib iso={iw:.2f}] FULL_POP Mean={fp_i:.5f} | CLEAN Mean={cp_i:.5f}", flush=True)
        if sc_i > best_cap:
            best_cap, best_iso, best_cal = sc_i, iw, (cc5, cc6, cc7, cc8)
    cal5, cal6, cal7, cal8 = best_cal
    print(f"  [Per-Bank Calib Selected] iso_weight={best_iso:.2f}", flush=True)

    # Upgraded v5 pure behavioral anchor for prior-flagged accounts!
    bc5, bc6, bc7, bc8 = per_bank_fold_calibrate(behav_blend[0], behav_blend[1], behav_blend[2], behav_blend[3], m5, m6, m7, m8, iso_weight=0.15)
    mq5, mq6, mq7 = m5["mule_qtr_block"].values, m6["mule_qtr_block"].values, m7["mule_qtr_block"].values

    p5_c = np.where((mq5 > 0) & (mq5 <= 3), 0.35 * bc5, np.where(mq5 == 4, bc5, cal5))
    p6_c = np.where((mq6 > 0) & (mq6 <= 4), 0.35 * bc6, np.where(mq6 == 5, bc6, cal6))
    p7_c = np.where((mq7 > 0) & (mq7 <= 5), 0.35 * bc7, np.where(mq7 == 6, bc7, cal7))
    p8_c = np.where((mq7 > 0) & (mq7 <= 5), 0.35 * bc8, np.where(mq7 == 6, 0.50 * bc8, cal8))

    # Load LIVE v4 0.913/0.491 reference for EXACT apples-to-apples Pareto comparison!
    v4_c5, v4_c6, v4_c7, v4_c8 = per_bank_fold_calibrate(v4_core[0], v4_core[1], v4_core[2], v4_core[3], m5, m6, m7, m8, iso_weight=0.20)
    v3_bc5, v3_bc6, v3_bc7, v3_bc8 = per_bank_fold_calibrate(v3_bh[0], v3_bh[1], v3_bh[2], v3_bh[3], m5, m6, m7, m8, iso_weight=0.15)
    v4_p5_h3 = pd.Series(np.where((mq5 > 0) & (mq5 <= 3), 0.35 * v3_bc5, np.where(mq5 == 4, v3_bc5, v4_c5)), index=m5["account_id"].values).reindex(ids_h3).fillna(0.0).values
    v4_p6_h3 = np.where((mq6 > 0) & (mq6 <= 4), 0.35 * v3_bc6, np.where(mq6 == 5, v3_bc6, v4_c6))
    v4_live_ev = pd.read_csv("submissions/fih26/v4/1_mule_accounts_D1_v4_balanced_72_28.csv.gz", dtype={"account_id": str}).set_index("account_id")["score"].reindex(ids_h4).fillna(0.0).values
    v4_live_top = set(np.argsort(-v4_live_ev, kind="stable")[:3134])

    p5_h3 = pd.Series(p5_c, index=m5["account_id"].values).reindex(ids_h3).fillna(0.0).values
    p6_h3 = p6_c

    # PU-Decompressed Temperature-Sharpened Posteriors (T=0.50 matches true live 0.913/0.491 calibration!)
    t5_50 = pu_decompress_sharpen(p5_h3, 0.50, float(p5_h3.sum()))
    t6_50 = pu_decompress_sharpen(p6_h3, 0.50, float(p6_h3.sum()))
    t7_50 = pu_decompress_sharpen(p7_c, 0.50, 3135.0)
    t8_50 = pu_decompress_sharpen(p8_c, 0.50, 2815.0)

    t5_38 = pu_decompress_sharpen(p5_h3, 0.38, float(p5_h3.sum()))
    t6_38 = pu_decompress_sharpen(p6_h3, 0.38, float(p6_h3.sum()))
    t7_38 = pu_decompress_sharpen(p7_c, 0.38, 3135.0)
    t8_38 = pu_decompress_sharpen(p8_c, 0.38, 2815.0)

    # Exact Oracle Reference at T=0.50 (matched to LIVE v4 0.913 / 0.491!)
    print(f"  [H4 Calib Sums] sum(p7)={p7_c.sum():.1f} | sum(p8)={p8_c.sum():.1f} | BOTH(t50)>0.5={((t7_50>0.5)&(t8_50>0.5)).sum()}", flush=True)

    mq = m6["mule_qtr_block"].values
    y5_h3, y6_h3 = (mq == 5).astype(int), (mq == 6).astype(int)
    yh3 = ((mq == 5) | (mq == 6)).astype(int)
    cl_h3 = (yh3 == 1) | ((m6["is_pu_uncertain_neg"].values == 0) & (mq == 0))
    fl_h3 = (yh3 == 1) | (mq == 0)
    z7 = m7["q_active_txn_cnt"].values == 0
    b4 = m7["bank_id"].values

    def tier3_sharp(ta, tb, cut_a=0.30, cut_b=0.25):
        return np.where(
            (ta >= cut_a) & (tb >= cut_b), 3.0 + ta * tb + 0.25 * ta,
            np.where(ta >= cut_a, 1.5 + ta, np.where(tb >= cut_b, 0.40 + tb, 0.25 * ta + 0.12 * tb)),
        )

    fusions = [
        ("REF_LIVE_v4_72_28_(0.913/0.491)", 0.72 * v4_p5_h3 + 0.28 * v4_p6_h3 + 0.80 * v4_p5_h3 * v4_p6_h3, v4_live_ev),
        ("v5_Linear_72_28_g80",             0.72 * p5_h3 + 0.28 * p6_h3 + 0.80 * p5_h3 * p6_h3,             0.72 * p7_c + 0.28 * p8_c + 0.80 * p7_c * p8_c),
        ("v5_Linear_68_32_g100",            0.68 * p5_h3 + 0.32 * p6_h3 + 1.00 * p5_h3 * p6_h3,             0.68 * p7_c + 0.32 * p8_c + 1.00 * p7_c * p8_c),
        ("v5_Linear_65_35_g120",            0.65 * p5_h3 + 0.35 * p6_h3 + 1.20 * p5_h3 * p6_h3,             0.65 * p7_c + 0.35 * p8_c + 1.20 * p7_c * p8_c),
        ("v5_Sharp50_75_25_g120",           0.75 * t5_50 + 0.25 * t6_50 + 1.20 * t5_50 * t6_50,             0.75 * t7_50 + 0.25 * t8_50 + 1.20 * t7_50 * t8_50),
        ("v5_Sharp50_70_30_g120",           0.70 * t5_50 + 0.30 * t6_50 + 1.20 * t5_50 * t6_50,             0.70 * t7_50 + 0.30 * t8_50 + 1.20 * t7_50 * t8_50),
        ("v5_Sharp50_65_35_g130",           0.65 * t5_50 + 0.35 * t6_50 + 1.30 * t5_50 * t6_50,             0.65 * t7_50 + 0.35 * t8_50 + 1.30 * t7_50 * t8_50),
        ("v5_Sharp50_60_40_g140",           0.60 * t5_50 + 0.40 * t6_50 + 1.40 * t5_50 * t6_50,             0.60 * t7_50 + 0.40 * t8_50 + 1.40 * t7_50 * t8_50),
        ("v5_Sharp38_72_28_g120",           0.72 * t5_38 + 0.28 * t6_38 + 1.20 * t5_38 * t6_38,             0.72 * t7_38 + 0.28 * t8_38 + 1.20 * t7_38 * t8_38),
        ("v5_Sharp38_65_35_g130",           0.65 * t5_38 + 0.35 * t6_38 + 1.30 * t5_38 * t6_38,             0.65 * t7_38 + 0.35 * t8_38 + 1.30 * t7_38 * t8_38),
        ("v5_Sharp38_58_42_g150",           0.58 * t5_38 + 0.42 * t6_38 + 1.50 * t5_38 * t6_38,             0.58 * t7_38 + 0.42 * t8_38 + 1.50 * t7_38 * t8_38),
        ("v5_Tier3_T50_c25",                tier3_sharp(t5_50, t6_50, 0.25, 0.22),                          tier3_sharp(t7_50, t8_50, 0.25, 0.22)),
        ("v5_Tier3_T50_c35",                tier3_sharp(t5_50, t6_50, 0.35, 0.25),                          tier3_sharp(t7_50, t8_50, 0.35, 0.25)),
        ("v5_Tier3_T38_c40",                tier3_sharp(t5_38, t6_38, 0.40, 0.28),                          tier3_sharp(t7_38, t8_38, 0.40, 0.28)),
    ]

    p_rows = []
    ev_map = {}
    print("\n=== v5 PU-DEBIASED VARIATIONAL PARETO FRONTIER (vs LIVE v4 0.913 Pub / 0.491 Prv!) ===")
    print(f"{'Strategy':32s} | {'Cl_Q5':7s} {'Cl_Q6':7s} {'H3_Uni':7s} {'Fl_Q5':7s} {'Fl_Q6':7s} | {'E50_Pub':7s} {'E50_Prv':7s} | {'ovV4':4s} {'q7pt':5s} {'z7':3s} {'Dec':3s} {'Mer':4s}")
    for nm, s3, s4 in fusions:
        ev_map[nm] = s4
        r5, r6, rh = pr_metrics(y5_h3[cl_h3], s3[cl_h3]), pr_metrics(y6_h3[cl_h3], s3[cl_h3]), pr_metrics(yh3[cl_h3], s3[cl_h3])
        f5p, f6p = float(average_precision_score(y5_h3[fl_h3], s3[fl_h3])), float(average_precision_score(y6_h3[fl_h3], s3[fl_h3]))
        ep50, er50 = exact_eap(s4, t7_50), exact_eap(s4, t8_50)
        top3k = np.argsort(-s4, kind="stable")[:3134]
        rec = {
            "strategy": nm,
            "Cl_Q5": round(r5["AP"], 5), "Cl_Q6": round(r6["AP"], 5), "H3_Union": round(rh["AP"], 5),
            "Fl_Q5": round(f5p, 5), "Fl_Q6": round(f6p, 5),
            "E50_Pub": round(ep50, 4), "E50_Prv": round(er50, 4),
            "Q5_R1%": round(r5["R@1%"], 4), "Q6_R1%": round(r6["R@1%"], 4),
            "ovV4@3134": int(len(set(top3k) & v4_live_top)),
            "Top3k_q7pt": round(float(m7["q_pt_cr_ratio"].values[top3k].mean()), 3),
            "Top3k_Q7z0": int(z7[top3k].sum()),
            "Top3k_Deccan": int((b4[top3k] == "BNK_0D317PCJEW").sum()),
            "Top3k_Meridian": int((b4[top3k] == "BNK_39NSYXAQ6V").sum()),
        }
        p_rows.append(rec)
        print(
            f"{nm:32s} | {rec['Cl_Q5']:.5f} {rec['Cl_Q6']:.5f} {rec['H3_Union']:.5f} {rec['Fl_Q5']:.5f} {rec['Fl_Q6']:.5f} | "
            f"{rec['E50_Pub']:.4f}  {rec['E50_Prv']:.4f}  | {rec['ovV4@3134']:4d} {rec['Top3k_q7pt']:.3f} {rec['Top3k_Q7z0']:3d} {rec['Top3k_Deccan']:3d} {rec['Top3k_Meridian']:4d}"
        )

    pd.DataFrame(p_rows).to_csv(REP / "v5_pareto_report.csv", index=False)

    # 5. Write & Read-Back Validate v5 Pareto Champions + D5 Lite!
    smp_d1 = pd.read_csv(SMP_D1, usecols=["account_id"])["account_id"].values
    smp_d5 = pd.read_csv(SMP_D5, usecols=["account_id"])["account_id"].values
    sub_meta = [
        write_and_validate_sub(SUB / "1_mule_accounts_D1_v5_tier3_t50_c35.csv.gz", ids_h4, ev_map["v5_Tier3_T50_c35"], smp_d1, "v5_Tier3_T50_c35"),
        write_and_validate_sub(SUB / "1_mule_accounts_D1_v5_sharp50_75_25.csv.gz", ids_h4, ev_map["v5_Sharp50_75_25_g120"], smp_d1, "v5_Sharp50_75_25_g120"),
        write_and_validate_sub(SUB / "1_mule_accounts_D1_v5_tier3_t50_c25.csv.gz", ids_h4, ev_map["v5_Tier3_T50_c25"], smp_d1, "v5_Tier3_T50_c25"),
        write_and_validate_sub(SUB / "1_mule_accounts_D1_v5_sharp50_70_30.csv.gz", ids_h4, ev_map["v5_Sharp50_70_30_g120"], smp_d1, "v5_Sharp50_70_30_g120"),
        write_and_validate_sub(SUB / "1_mule_accounts_D1_v5_sharp50_65_35.csv.gz", ids_h4, ev_map["v5_Sharp50_65_35_g130"], smp_d1, "v5_Sharp50_65_35_g130"),
        write_and_validate_sub(SUB / "1_mule_accounts_D1_v5_linear_72_28.csv.gz", ids_h4, ev_map["v5_Linear_72_28_g80"], smp_d1, "v5_Linear_72_28_g80"),
        write_and_validate_sub(SUB / "D5_mule_accounts_v5_tier3_t50_c35.csv.gz", ids_h4, ev_map["v5_Tier3_T50_c35"], smp_d5, "D5_v5_Tier3_T50_c35"),
    ]

    prot = verify_protected_artifacts(save_report=False)
    assert prot["all_match"], f"Protected mismatch: {prot}"
    print(f"\nPROTECTED SHA-256 INTEGRITY: {prot['matched']}/{prot['total']} MATCH!", flush=True)

    (REP / "v5_sprint_summary.json").write_text(json.dumps({
        "selected_core": best_name,
        "temporal_w": best_tw,
        "iso_weight": best_iso,
        "protected_sha256": f"{prot['matched']}/{prot['total']} MATCH",
        "submissions": sub_meta,
        "bank_progression": prog_rows,
        "pareto_frontier": p_rows,
    }, indent=2))
    print(f"=== v5 PHASE 4 COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
