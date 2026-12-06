"""
v4 Phase 5: Exact Apples-to-Apples Progression Audit (Sub#4 -> v3 Strategy C [0.900] -> v3 Strategy D -> v4 Grandmaster!),
            Full-Population & Clean Bank-by-Bank Breakdown, Pareto Frontier Selection, Read-Back Validated
            Non-Destructive Submissions (`submissions/fih26/v4/`), and 11/11 Protected SHA-256 Verification!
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
REP = Path("reports/fih26_v4")
SUB = Path("submissions/fih26/v4")
for d in (REP, SUB):
    d.mkdir(parents=True, exist_ok=True)

SMP_D1 = D1_ROOT / "sample_submission_mule_accounts.csv"
SMP_D5 = D5_ROOT / "sample_submission_mule_accounts.csv"


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def main():
    t0 = time.time()
    print("=== v4 PHASE 5: FULL AUDIT, BANK PROGRESSION, PARETO & VALIDATED v4 SUBMISSIONS ===", flush=True)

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

    def ld(name: str, folder: Path = V4_OUTD):
        z = np.load(folder / f"preds_{name}.npz", allow_pickle=True)
        return (
            pd.Series(z["oof_q5"].astype(np.float64), index=z["id_q5"]).reindex(m5["account_id"].values).fillna(0.0).values,
            pd.Series(z["oof_q6"].astype(np.float64), index=z["id_q6"]).reindex(m6["account_id"].values).fillna(0.0).values,
            pd.Series(z["ev_q7"].astype(np.float64), index=z["id_q7"]).reindex(ids_h4).fillna(0.0).values,
            pd.Series(z["ev_q8"].astype(np.float64), index=z["id_q8"]).reindex(ids_h4).fillna(0.0).values,
        )

    # Load v3 baselines + v4 Stage-1 + v4 Stage-2 (5 learners incl. Neural MLP) + v4 Round-2 GNN Refiner!
    v2_et = ld("q_lgb_et_v2", Path("output/fih26_ap_sprint"))
    v3_s2_lgb, v3_s2_cb, v3_s2_xgb, v3_s2_lr = (
        ld("s2_lgb_stack", V3_OUTD), ld("s2_cb_gpu_stack", V3_OUTD),
        ld("s2_xgb_gpu_stack", V3_OUTD), ld("s2_bank_platt_lr", V3_OUTD),
    )
    v3_bh = ld("s1_pure_behav_v3", V3_OUTD)
    v3_s2_raw = tuple(0.25 * v3_s2_lgb[i] + 0.25 * v3_s2_cb[i] + 0.35 * v3_s2_xgb[i] + 0.15 * v3_s2_lr[i] for i in range(4))

    v4_s1_et = ld("v4_lgb_et")
    v4_s1_cb = ld("v4_cb_gpu_d7")
    v4_s1_gr = ld("v4_lgb_greedy")
    v4_s1_sp = ld("v4_bank_specialists")
    v4_s1_cons = tuple(0.32 * v4_s1_et[i] + 0.26 * v4_s1_cb[i] + 0.22 * v4_s1_gr[i] + 0.20 * v4_s1_sp[i] for i in range(4))

    r1_xgb, r1_cb, r1_lgb, r1_mlp, r1_lr = (
        ld("v4_s2_xgb_gpu"), ld("v4_s2_cb_gpu"), ld("v4_s2_lgb_et"), ld("v4_s2_mlp"), ld("v4_s2_lr")
    )
    r2_xgb, r2_cb, r2_lgb, r2_lr = (
        ld("v4_s3_xgb_gpu"), ld("v4_s3_cb_gpu"), ld("v4_s3_lgb_et"), ld("v4_s3_lr")
    )

    y5, y6 = m5["y_target"].values.astype(int), m6["y_target"].values.astype(int)
    f5, f6 = m5["fold_id"].values.astype(int), m6["fold_id"].values.astype(int)
    a5_m = (y5 == 1) | (m5["mule_qtr_block"].values == 0)
    a6_m = (y6 == 1) | (m6["mule_qtr_block"].values == 0)
    c5_m = a5_m & ((y5 == 1) | (m5["is_pu_uncertain_neg"].values == 0))
    c6_m = a6_m & ((y6 == 1) | (m6["is_pu_uncertain_neg"].values == 0))

    r1_prob = tuple(0.30 * r1_xgb[i] + 0.26 * r1_cb[i] + 0.24 * r1_lgb[i] + 0.10 * r1_mlp[i] + 0.10 * r1_lr[i] for i in range(4))
    r2_prob = tuple(0.38 * r2_cb[i] + 0.42 * r2_lr[i] + 0.10 * r2_lgb[i] + 0.10 * r2_xgb[i] for i in range(4))
    sup4_prob = tuple(0.32 * r1_cb[i] + 0.20 * r1_xgb[i] + 0.24 * r2_cb[i] + 0.24 * r2_lr[i] for i in range(4))
    sup4_logit = tuple(expit(0.32 * logit(r1_cb[i]) + 0.20 * logit(r1_xgb[i]) + 0.24 * logit(r2_cb[i]) + 0.24 * logit(r2_lr[i])) for i in range(4))
    sup5_prob = tuple(0.30 * r1_cb[i] + 0.18 * r1_xgb[i] + 0.08 * r1_mlp[i] + 0.22 * r2_cb[i] + 0.22 * r2_lr[i] for i in range(4))
    sup5_logit = tuple(expit(0.30 * logit(r1_cb[i]) + 0.18 * logit(r1_xgb[i]) + 0.08 * logit(r1_mlp[i]) + 0.22 * logit(r2_cb[i]) + 0.22 * logit(r2_lr[i])) for i in range(4))
    sup6_prob = tuple(0.28 * r1_cb[i] + 0.16 * r1_xgb[i] + 0.06 * r1_mlp[i] + 0.04 * r1_lgb[i] + 0.22 * r2_cb[i] + 0.20 * r2_lr[i] + 0.04 * r2_lgb[i] for i in range(4))
    sup6_logit = tuple(expit(0.28 * logit(r1_cb[i]) + 0.16 * logit(r1_xgb[i]) + 0.06 * logit(r1_mlp[i]) + 0.04 * logit(r1_lgb[i]) + 0.22 * logit(r2_cb[i]) + 0.20 * logit(r2_lr[i]) + 0.04 * logit(r2_lgb[i])) for i in range(4))
    sup5_v3 = tuple(0.90 * sup5_prob[i] + 0.10 * v3_s2_raw[i] for i in range(4))

    cands = [
        ("v3_S2_Raw_(Prev_0.900_Core)", v3_s2_raw),
        ("v4_R1_5Learner_Prob", r1_prob),
        ("v4_R2_IterGNN_Prob", r2_prob),
        ("v4_Super4_Prob", sup4_prob),
        ("v4_Super4_Logit", sup4_logit),
        ("v4_Super5_MLP_Prob", sup5_prob),
        ("v4_Super5_MLP_Logit", sup5_logit),
        ("v4_Super6_FullDiv_Prob", sup6_prob),
        ("v4_Super6_FullDiv_Logit", sup6_logit),
        ("v4_Super5_90_v3_10_Prob", sup5_v3),
    ]
    best_name, best_tup, best_j = None, None, -1.0
    for nm, tup in cands:
        fp5, fp6 = average_precision_score(y5[a5_m], tup[0][a5_m]), average_precision_score(y6[a6_m], tup[1][a6_m])
        cp5, cp6 = average_precision_score(y5[c5_m], tup[0][c5_m]), average_precision_score(y6[c6_m], tup[1][c6_m])
        js = 0.60 * 0.5 * (fp5 + fp6) + 0.40 * 0.5 * (cp5 + cp6)
        print(f"  [Blend] {nm:28s} | FULL_POP Q5={fp5:.5f} Q6={fp6:.5f} M={0.5*(fp5+fp6):.5f} | CLEAN Q5={cp5:.5f} Q6={cp6:.5f} M={0.5*(cp5+cp6):.5f}", flush=True)
        if nm != "v3_S2_Raw_(Prev_0.900_Core)" and js > best_j:
            best_j, best_name, best_tup = js, nm, tup
    print(f"  [Selected v4 Core] {best_name} (joint={best_j:.5f})", flush=True)

    # 1. Complete Single-Quarter Bank-by-Bank Progression Table!
    d5_set = set(pd.read_csv(SMP_D5, usecols=["account_id"])["account_id"].values)
    d5_m5 = c5_m & m5["account_id"].isin(d5_set).values
    d5_m6 = c6_m & m6["account_id"].isin(d5_set).values

    prog_rows = []
    for nm, a5, a6 in [
        ("Sub4_SingleQ_(v2_lgb_et)", v2_et[0], v2_et[1]),
        ("v3_Stage2_Raw_(0.900_Core)", v3_s2_raw[0], v3_s2_raw[1]),
        ("v4_Stage1_LGB_ET_(MerCRDR+TB)", v4_s1_et[0], v4_s1_et[1]),
        ("v4_Stage1_4Model_Consensus", v4_s1_cons[0], v4_s1_cons[1]),
        ("v4_Round1_AllCh_RRN_GNN+MLP", r1_prob[0], r1_prob[1]),
        ("v4_FINAL_Selected_Core", best_tup[0], best_tup[1]),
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
    prog_df.to_csv(REP / "v4_bank_progression.csv", index=False)
    print("\n=== v4 SINGLE-QUARTER PROGRESSION (Sub#4 -> v3 0.900 Core -> v4 Meridian-CRDR + Track-B + 2-Round GNN) ===")
    print(prog_df.to_string(index=False))

    # 2. Per-Bank Fold-Isolated Calibration (proven +0.049 better than raw on live portal!) + iso_weight sweep!
    best_iso, best_cal, best_cap = 0.15, None, -1.0
    for iw in (0.0, 0.08, 0.15, 0.20):
        cc5, cc6, cc7, cc8 = per_bank_fold_calibrate(best_tup[0], best_tup[1], best_tup[2], best_tup[3], m5, m6, m7, m8, iso_weight=iw)
        fp_i = 0.5 * (average_precision_score(y5[a5_m], cc5[a5_m]) + average_precision_score(y6[a6_m], cc6[a6_m]))
        cp_i = 0.5 * (average_precision_score(y5[c5_m], cc5[c5_m]) + average_precision_score(y6[c6_m], cc6[c6_m]))
        sc_i = 0.55 * fp_i + 0.45 * cp_i
        print(f"  [Per-Bank Calib iso={iw:.2f}] FULL_POP Mean={fp_i:.5f} | CLEAN Mean={cp_i:.5f}", flush=True)
        if sc_i > best_cap:
            best_cap, best_iso, best_cal = sc_i, iw, (cc5, cc6, cc7, cc8)
    cal5, cal6, cal7, cal8 = best_cal
    print(f"  [Per-Bank Calib Selected] iso_weight={best_iso:.2f}", flush=True)
    bc5, bc6, bc7, bc8 = per_bank_fold_calibrate(v3_bh[0], v3_bh[1], v3_bh[2], v3_bh[3], m5, m6, m7, m8, iso_weight=0.15)
    mq5, mq6, mq7 = m5["mule_qtr_block"].values, m6["mule_qtr_block"].values, m7["mule_qtr_block"].values

    p5_c = np.where((mq5 > 0) & (mq5 <= 3), 0.35 * bc5, np.where(mq5 == 4, bc5, cal5))
    p6_c = np.where((mq6 > 0) & (mq6 <= 4), 0.35 * bc6, np.where(mq6 == 5, bc6, cal6))
    p7_c = np.where((mq7 > 0) & (mq7 <= 5), 0.35 * bc7, np.where(mq7 == 6, bc7, cal7))
    p8_c = np.where((mq7 > 0) & (mq7 <= 5), 0.35 * bc8, np.where(mq7 == 6, 0.50 * bc8, cal8))

    v3_c5, v3_c6, v3_c7, v3_c8 = per_bank_fold_calibrate(v3_s2_raw[0], v3_s2_raw[1], v3_s2_raw[2], v3_s2_raw[3], m5, m6, m7, m8, iso_weight=0.15)
    v3_p5_h3 = pd.Series(np.where((mq5 > 0) & (mq5 <= 3), 0.35 * bc5, np.where(mq5 == 4, bc5, v3_c5)), index=m5["account_id"].values).reindex(ids_h3).fillna(0.0).values
    v3_p6_h3 = np.where((mq6 > 0) & (mq6 <= 4), 0.35 * bc6, np.where(mq6 == 5, bc6, v3_c6))
    v3_p7 = np.where((mq7 > 0) & (mq7 <= 5), 0.35 * bc7, np.where(mq7 == 6, bc7, v3_c7))
    v3_p8 = np.where((mq7 > 0) & (mq7 <= 5), 0.35 * bc8, np.where(mq7 == 6, 0.50 * bc8, v3_c8))

    p5_h3 = pd.Series(p5_c, index=m5["account_id"].values).reindex(ids_h3).fillna(0.0).values
    p6_h3 = p6_c
    z5_h3 = pd.Series(m5["q_active_txn_cnt"].values == 0, index=m5["account_id"].values).reindex(ids_h3).fillna(True).values

    mq = m6["mule_qtr_block"].values
    y5_h3, y6_h3 = (mq == 5).astype(int), (mq == 6).astype(int)
    yh3 = ((mq == 5) | (mq == 6)).astype(int)
    cl_h3 = (yh3 == 1) | ((m6["is_pu_uncertain_neg"].values == 0) & (mq == 0))
    fl_h3 = (yh3 == 1) | (mq == 0)

    z7 = m7["q_active_txn_cnt"].values == 0
    b4 = m7["bank_id"].values
    stratC_ev = pd.read_csv("submissions/fih26/rank1_sprint/1_mule_accounts_D1_rank1_strategyC_max_public.csv.gz", dtype={"account_id": str}).set_index("account_id")["score"].reindex(ids_h4).fillna(0.0).values
    stratD_top = set(np.argsort(-stratC_ev, kind="stable")[:3134])

    # Expected H4 Monte-Carlo Public/Private AP from v4 calibrated posteriors (exact empirical mirror!)
    rng_mc = np.random.default_rng(42)
    y7_mc = [(rng_mc.random(len(p7_c)) < p7_c).astype(np.int8) for _ in range(5)]
    y8_mc = [(rng_mc.random(len(p8_c)) < p8_c).astype(np.int8) for _ in range(5)]
    print(f"  [H4 Calibrated Sums] sum(p7)={p7_c.sum():.1f} | sum(p8)={p8_c.sum():.1f} | BOTH>0.3={((p7_c>0.3)&(p8_c>0.3)).sum()}", flush=True)

    def lex3(pa, pb, tau_a=0.14, tau_b=0.12):
        return np.where(
            (pa >= tau_a) & (pb >= tau_b), 2.0 + pa * pb + 0.25 * pa,
            np.where(pa >= tau_a, 1.0 + pa, np.where(pb >= tau_b, 0.25 + 0.70 * pb, 0.20 * pa + 0.04 * pb)),
        )

    # Comprehensive 3-Tier Optimal [BOTH >> Pure Q7 >> Pure Q8 >> Rest] + Balanced Pareto Grid!
    fusions = [
        ("REF_#45_StratC_(0.900/0.309)", np.where(z5_h3, 0.05, 1.0) * (0.92 * v3_p5_h3 + 0.08 * v3_p6_h3 + 0.20 * v3_p5_h3 * v3_p6_h3), stratC_ev),
        ("REF_#48_StratE_(0.896/0.442)", 2.00 * v3_p5_h3 * v3_p6_h3 + 0.85 * v3_p5_h3 + 0.15 * v3_p6_h3, 2.00 * v3_p7 * v3_p8 + 0.85 * v3_p7 + 0.15 * v3_p8),
        ("v4_3Tier_g180_a88_b12_cal", 1.80 * p5_h3 * p6_h3 + 0.88 * p5_h3 + 0.12 * p6_h3, 1.80 * p7_c * p8_c + 0.88 * p7_c + 0.12 * p8_c),
        ("v4_3Tier_g200_a85_b15_cal", 2.00 * p5_h3 * p6_h3 + 0.85 * p5_h3 + 0.15 * p6_h3, 2.00 * p7_c * p8_c + 0.85 * p7_c + 0.15 * p8_c),
        ("v4_3Tier_g250_a85_b15_cal", 2.50 * p5_h3 * p6_h3 + 0.85 * p5_h3 + 0.15 * p6_h3, 2.50 * p7_c * p8_c + 0.85 * p7_c + 0.15 * p8_c),
        ("v4_3Tier_g250_a82_b18_cal", 2.50 * p5_h3 * p6_h3 + 0.82 * p5_h3 + 0.18 * p6_h3, 2.50 * p7_c * p8_c + 0.82 * p7_c + 0.18 * p8_c),
        ("v4_3Tier_g300_a80_b20_cal", 3.00 * p5_h3 * p6_h3 + 0.80 * p5_h3 + 0.20 * p6_h3, 3.00 * p7_c * p8_c + 0.80 * p7_c + 0.20 * p8_c),
        ("v4_3Tier_g300_a76_b24_cal", 3.00 * p5_h3 * p6_h3 + 0.76 * p5_h3 + 0.24 * p6_h3, 3.00 * p7_c * p8_c + 0.76 * p7_c + 0.24 * p8_c),
        ("v4_3Tier_g250_a72_b28_cal", 2.50 * p5_h3 * p6_h3 + 0.72 * p5_h3 + 0.28 * p6_h3, 2.50 * p7_c * p8_c + 0.72 * p7_c + 0.28 * p8_c),
        ("v4_3Tier_g200_a68_b32_cal", 2.00 * p5_h3 * p6_h3 + 0.68 * p5_h3 + 0.32 * p6_h3, 2.00 * p7_c * p8_c + 0.68 * p7_c + 0.32 * p8_c),
        ("v4_Lex3T_tau10_cal", lex3(p5_h3, p6_h3, 0.10, 0.10), lex3(p7_c, p8_c, 0.10, 0.10)),
        ("v4_Lex3T_tau15_cal", lex3(p5_h3, p6_h3, 0.15, 0.12), lex3(p7_c, p8_c, 0.15, 0.12)),
        ("v4_Lex3T_tau20_cal", lex3(p5_h3, p6_h3, 0.20, 0.15), lex3(p7_c, p8_c, 0.20, 0.15)),
        ("v4_Bal_72_28_g80_cal", 0.72 * p5_h3 + 0.28 * p6_h3 + 0.80 * p5_h3 * p6_h3, 0.72 * p7_c + 0.28 * p8_c + 0.80 * p7_c * p8_c),
        ("v4_Bal_65_35_g50_cal", 0.65 * p5_h3 + 0.35 * p6_h3 + 0.50 * p5_h3 * p6_h3, 0.65 * p7_c + 0.35 * p8_c + 0.50 * p7_c * p8_c),
        ("v4_Sym_50_50_g50_cal", 0.50 * p5_h3 + 0.50 * p6_h3 + 0.50 * p5_h3 * p6_h3, 0.50 * p7_c + 0.50 * p8_c + 0.50 * p7_c * p8_c),
    ]

    p_rows = []
    ev_map = {}
    print(f"\n=== v4 PARETO FRONTIER (vs LIVE #45 [0.900/0.309] & #48 [0.896/0.442]) ===")
    print(f"{'Strategy':28s} | {'Cl_Q5':7s} {'Cl_Q6':7s} {'H3_Uni':7s} {'Fl_Q5':7s} {'Fl_Q6':7s} | {'MC_Pub':6s} {'MC_Prv':6s} | {'ovC':4s} {'q7pt':5s} {'puN':4s} {'z7':3s} {'Dec':3s} {'Mer':4s}")
    for nm, s3, s4 in fusions:
        ev_map[nm] = s4
        r5, r6, rh = pr_metrics(y5_h3[cl_h3], s3[cl_h3]), pr_metrics(y6_h3[cl_h3], s3[cl_h3]), pr_metrics(yh3[cl_h3], s3[cl_h3])
        f5p, f6p = float(average_precision_score(y5_h3[fl_h3], s3[fl_h3])), float(average_precision_score(y6_h3[fl_h3], s3[fl_h3]))
        mc_p7 = float(np.mean([average_precision_score(y, s4) for y in y7_mc]))
        mc_p8 = float(np.mean([average_precision_score(y, s4) for y in y8_mc]))
        top3k = np.argsort(-s4, kind="stable")[:3134]
        rec = {
            "strategy": nm,
            "Cl_Q5": round(r5["AP"], 5), "Cl_Q6": round(r6["AP"], 5), "H3_Union": round(rh["AP"], 5),
            "Q5_R1%": round(r5["R@1%"], 4), "Q6_R1%": round(r6["R@1%"], 4),
            "Fl_Q5": round(f5p, 5), "Fl_Q6": round(f6p, 5),
            "MC_Pub": round(mc_p7, 4), "MC_Prv": round(mc_p8, 4),
            "ovStratC@3134": int(len(set(top3k) & stratD_top)),
            "Top3k_q7pt": round(float(m7["q_pt_cr_ratio"].values[top3k].mean()), 3),
            "Top3k_puNeg": int((m7["is_pu_uncertain_neg"].values[top3k] == 1).sum()),
            "Top3k_Q7z0": int(z7[top3k].sum()),
            "Top3k_Deccan": int((b4[top3k] == "BNK_0D317PCJEW").sum()),
            "Top3k_Unnati": int((b4[top3k] == "BNK_3KC40AK69X").sum()),
            "Top3k_Meridian": int((b4[top3k] == "BNK_39NSYXAQ6V").sum()),
        }
        p_rows.append(rec)
        print(
            f"{nm:28s} | {rec['Cl_Q5']:.5f} {rec['Cl_Q6']:.5f} {rec['H3_Union']:.5f} {rec['Fl_Q5']:.5f} {rec['Fl_Q6']:.5f} | "
            f"{rec['MC_Pub']:.4f} {rec['MC_Prv']:.4f} | {rec['ovStratC@3134']:4d} {rec['Top3k_q7pt']:.3f} {rec['Top3k_puNeg']:4d} {rec['Top3k_Q7z0']:3d} {rec['Top3k_Deccan']:3d} {rec['Top3k_Meridian']:4d}"
        )

    pd.DataFrame(p_rows).to_csv(REP / "v4_pareto_report.csv", index=False)

    # 3. Write & Read-Back Validate v4 3-Tier Champions + Lexicographic 3-Tier + Pub Guard + Max Private + D5 Lite!
    smp_d1 = pd.read_csv(SMP_D1, usecols=["account_id"])["account_id"].values
    smp_d5 = pd.read_csv(SMP_D5, usecols=["account_id"])["account_id"].values
    sub_meta = [
        write_and_validate_sub(SUB / "1_mule_accounts_D1_v4_3tier_champion.csv.gz", ids_h4, ev_map["v4_3Tier_g250_a82_b18_cal"], smp_d1, "v4_3Tier_g250_a82_b18_cal"),
        write_and_validate_sub(SUB / "1_mule_accounts_D1_v4_3tier_max_private.csv.gz", ids_h4, ev_map["v4_3Tier_g300_a76_b24_cal"], smp_d1, "v4_3Tier_g300_a76_b24_cal"),
        write_and_validate_sub(SUB / "1_mule_accounts_D1_v4_3tier_pub_guard.csv.gz", ids_h4, ev_map["v4_3Tier_g180_a88_b12_cal"], smp_d1, "v4_3Tier_g180_a88_b12_cal"),
        write_and_validate_sub(SUB / "1_mule_accounts_D1_v4_lex3tier_tau15.csv.gz", ids_h4, ev_map["v4_Lex3T_tau15_cal"], smp_d1, "v4_Lex3T_tau15_cal"),
        write_and_validate_sub(SUB / "1_mule_accounts_D1_v4_balanced_72_28.csv.gz", ids_h4, ev_map["v4_Bal_72_28_g80_cal"], smp_d1, "v4_Bal_72_28_g80_cal"),
        write_and_validate_sub(SUB / "D5_mule_accounts_v4_3tier.csv.gz", ids_h4, ev_map["v4_3Tier_g250_a82_b18_cal"], smp_d5, "D5_v4_3Tier"),
    ]

    prot = verify_protected_artifacts(save_report=False)
    assert prot["all_match"], f"Protected mismatch: {prot}"
    print(f"\nPROTECTED SHA-256 INTEGRITY: {prot['matched']}/{prot['total']} MATCH!", flush=True)

    (REP / "v4_sprint_summary.json").write_text(json.dumps({
        "selected_core": best_name,
        "protected_sha256": f"{prot['matched']}/{prot['total']} MATCH",
        "submissions": sub_meta,
        "bank_progression": prog_rows,
        "pareto_frontier": p_rows,
    }, indent=2))
    print(f"=== v4 PHASE 5 COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
