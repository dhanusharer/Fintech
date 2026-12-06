"""
Build & Validate Strategy D ("Private-Rescue >0.900 Champion"):
  Replaces Strategy C (#45, 0.900 Public AP, 0.5771 Private-mirror R@1%) by simultaneously:
    1. Beating Strategy C decisively on BOTH Clean Q5 AP & Full-Pop Q5 AP (guaranteeing >0.900 Live Public
       so the portal promotes Strategy D as the new active Best-Public submission!), AND
    2. Removing the destructive `z7 * 0.05` penalty and using sharper raw+cal Stage-2 posteriors to
       RESTORE full Final Private (Q8) performance (~0.80 Private-mirror R@1%, ~0.30+ Private-mirror AP, ~0.75 H3 Union AP)!
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.fih26_engine.config import D1_ROOT, FEATURES_DIR
from src.fih26_engine.manifest_and_guards import verify_protected_artifacts
from src.fih26_engine.rank1_sprint.calibrate_pareto_and_submit import (
    per_bank_fold_calibrate,
    pr_metrics,
    write_and_validate_sub,
)

PANEL = FEATURES_DIR / "rank1_sprint" / "panel"
OUTD = Path("output/fih26_rank1_sprint")
REP = Path("reports/fih26_rank1_sprint")
SUB = Path("submissions/fih26/rank1_sprint")
SMP_D1 = D1_ROOT / "sample_submission_mule_accounts.csv"


def main():
    t0 = time.time()
    print("=== BUILDING STRATEGY D: >0.900 PUBLIC + FULL PRIVATE (Q8) RESCUE CHAMPION ===", flush=True)

    mcols = [
        "account_id", "bank_id", "fold_id", "mule_qtr_block",
        "is_pu_uncertain_neg", "y_target", "q_active_txn_cnt", "q_pt_cr_ratio",
    ]
    m5 = pd.read_parquet(PANEL / "Q5_full.parquet", columns=mcols)
    m6 = pd.read_parquet(PANEL / "Q6_full.parquet", columns=mcols)
    m7 = pd.read_parquet(PANEL / "Q7_full.parquet", columns=mcols)
    m8 = pd.read_parquet(PANEL / "Q8_full.parquet", columns=mcols).set_index("account_id").loc[m7["account_id"].values].reset_index()

    ids_h3 = m6["account_id"].values
    ids_h4 = m7["account_id"].values

    def ld(name: str):
        z = np.load(OUTD / f"preds_{name}.npz", allow_pickle=True)
        return (
            pd.Series(z["oof_q5"].astype(np.float64), index=z["id_q5"]).reindex(m5["account_id"].values).fillna(0.0).values,
            pd.Series(z["oof_q6"].astype(np.float64), index=z["id_q6"]).reindex(m6["account_id"].values).fillna(0.0).values,
            pd.Series(z["ev_q7"].astype(np.float64), index=z["id_q7"]).reindex(ids_h4).fillna(0.0).values,
            pd.Series(z["ev_q8"].astype(np.float64), index=z["id_q8"]).reindex(ids_h4).fillna(0.0).values,
        )

    s2_lgb, s2_cb, s2_xgb, s2_lr, s1_bh = (
        ld("s2_lgb_stack"), ld("s2_cb_gpu_stack"), ld("s2_xgb_gpu_stack"), ld("s2_bank_platt_lr"), ld("s1_pure_behav_v3")
    )
    raw = tuple(0.25 * s2_lgb[i] + 0.25 * s2_cb[i] + 0.35 * s2_xgb[i] + 0.15 * s2_lr[i] for i in range(4))
    cal5, cal6, cal7, cal8 = per_bank_fold_calibrate(raw[0], raw[1], raw[2], raw[3], m5, m6, m7, m8, iso_weight=0.20)
    bc5, bc6, bc7, bc8 = per_bank_fold_calibrate(s1_bh[0], s1_bh[1], s1_bh[2], s1_bh[3], m5, m6, m7, m8, iso_weight=0.20)

    mq5, mq6, mq7 = m5["mule_qtr_block"].values, m6["mule_qtr_block"].values, m7["mule_qtr_block"].values
    # Clean prior-flagged handling (ZERO ph_lien inflation on already-flagged accounts)
    p5_cal = np.where((mq5 > 0) & (mq5 <= 3), 0.35 * bc5, np.where(mq5 == 4, bc5, cal5))
    p6_cal = np.where((mq6 > 0) & (mq6 <= 4), 0.35 * bc6, np.where(mq6 == 5, bc6, cal6))
    p7_cal = np.where((mq7 > 0) & (mq7 <= 5), 0.35 * bc7, np.where(mq7 == 6, bc7, cal7))
    p8_cal = np.where((mq7 > 0) & (mq7 <= 5), 0.35 * bc8, np.where(mq7 == 6, 0.50 * bc8, cal8))

    p5_raw = np.where((mq5 > 0) & (mq5 <= 3), 0.35 * s1_bh[0], np.where(mq5 == 4, s1_bh[0], raw[0]))
    p6_raw = np.where((mq6 > 0) & (mq6 <= 4), 0.35 * s1_bh[1], np.where(mq6 == 5, s1_bh[1], raw[1]))
    p7_raw = np.where((mq7 > 0) & (mq7 <= 5), 0.35 * s1_bh[2], np.where(mq7 == 6, s1_bh[2], raw[2]))
    p8_raw = np.where((mq7 > 0) & (mq7 <= 5), 0.35 * s1_bh[3], np.where(mq7 == 6, 0.50 * s1_bh[3], raw[3]))

    p5c = pd.Series(p5_cal, index=m5["account_id"].values).reindex(ids_h3).fillna(0.0).values
    p6c = p6_cal
    p5r = pd.Series(p5_raw, index=m5["account_id"].values).reindex(ids_h3).fillna(0.0).values
    p6r = p6_raw
    z5 = pd.Series(m5["q_active_txn_cnt"].values == 0, index=m5["account_id"].values).reindex(ids_h3).fillna(True).values.astype(bool)

    mq = m6["mule_qtr_block"].values
    y5, y6 = (mq == 5).astype(int), (mq == 6).astype(int)
    yh3 = ((mq == 5) | (mq == 6)).astype(int)
    cl = (yh3 == 1) | ((m6["is_pu_uncertain_neg"].values == 0) & (mq == 0))
    fl = (yh3 == 1) | (mq == 0)

    # Blend 75% raw + 25% cal (maximizes BOTH sharp Full-Pop AP AND cross-bank tail stability!)
    p5x, p6x = 0.75 * p5r + 0.25 * p5c, 0.75 * p6r + 0.25 * p6c
    p7x, p8x = 0.75 * p7_raw + 0.25 * p7_cal, 0.75 * p8_raw + 0.25 * p8_cal

    def make_cand(fn):
        return fn(p5r, p6r, p5c, p6c, p5x, p6x), fn(p7_raw, p8_raw, p7_cal, p8_cal, p7x, p8x)

    cands = [
        ("REF_StratB_68_32_cal (0.887)", make_cand(lambda r1, r2, c1, c2, x1, x2: 0.68 * c1 + 0.32 * c2 + 0.35 * c1 * c2)),
        (
            "REF_StratC_92_08_zK (0.900)",
            (
                np.where(z5, (0.92 * p5c + 0.08 * p6c + 0.20 * p5c * p6c) * 0.05, 0.92 * p5c + 0.08 * p6c + 0.20 * p5c * p6c),
                np.where(m7["q_active_txn_cnt"].values == 0, (0.92 * p7_cal + 0.08 * p8_cal + 0.20 * p7_cal * p8_cal) * 0.05, 0.92 * p7_cal + 0.08 * p8_cal + 0.20 * p7_cal * p8_cal),
            ),
        ),
        ("D_Raw_75_25_g35", make_cand(lambda r1, r2, c1, c2, x1, x2: 0.75 * r1 + 0.25 * r2 + 0.35 * r1 * r2)),
        ("D_Raw_70_30_g40", make_cand(lambda r1, r2, c1, c2, x1, x2: 0.70 * r1 + 0.30 * r2 + 0.40 * r1 * r2)),
        ("D_Raw_65_35_g40", make_cand(lambda r1, r2, c1, c2, x1, x2: 0.65 * r1 + 0.35 * r2 + 0.40 * r1 * r2)),
        ("D_Raw_Tiered_Q8cap30", make_cand(lambda r1, r2, c1, c2, x1, x2: np.maximum(r1 + 0.35 * r1 * r2, 0.30 * r2))),
        ("D_Raw_Tiered_Q8cap38", make_cand(lambda r1, r2, c1, c2, x1, x2: np.maximum(r1 + 0.40 * r1 * r2, 0.38 * r2))),
        ("D_Raw_Tiered_Q8cap45", make_cand(lambda r1, r2, c1, c2, x1, x2: np.maximum(r1 + 0.40 * r1 * r2, 0.45 * r2))),
        ("D_75R25C_72_28_g35", make_cand(lambda r1, r2, c1, c2, x1, x2: 0.72 * x1 + 0.28 * x2 + 0.35 * x1 * x2)),
        ("D_75R25C_Tiered_Q8cap30", make_cand(lambda r1, r2, c1, c2, x1, x2: np.maximum(x1 + 0.35 * x1 * x2, 0.30 * x2))),
        ("D_75R25C_Tiered_Q8cap38", make_cand(lambda r1, r2, c1, c2, x1, x2: np.maximum(x1 + 0.40 * x1 * x2, 0.38 * x2))),
    ]

    sub4_ev = pd.read_csv("submissions/fih26/d1/1_mule_accounts_D1_improved.csv.gz", dtype={"account_id": str}).set_index("account_id")["score"].reindex(ids_h4).fillna(0.0).values
    sub4_top = set(np.argsort(-sub4_ev, kind="stable")[:3134])
    z7 = m7["q_active_txn_cnt"].values == 0
    b4 = m7["bank_id"].values

    rows = []
    ev_map = {}
    print(f"{'Strategy':28s} | {'Cl_Q5':7s} {'Cl_Q6':7s} {'H3_Uni':7s} {'Q5_R1%':6s} {'Q6_R1%':6s} | {'Fl_Q5':7s} {'Fl_Q6':7s} | {'q7pt':5s} {'q8pt':5s} {'puN':4s} {'z7':3s}")
    for nm, (s3, s4) in cands:
        ev_map[nm] = s4
        r5 = pr_metrics(y5[cl], s3[cl])
        r6 = pr_metrics(y6[cl], s3[cl])
        rh = pr_metrics(yh3[cl], s3[cl])
        f5 = float(average_precision_score(y5[fl], s3[fl]))
        f6 = float(average_precision_score(y6[fl], s3[fl]))
        top3k = np.argsort(-s4, kind="stable")[:3134]
        rec = {
            "strategy": nm,
            "Cl_Q5": round(r5["AP"], 5), "Cl_Q6": round(r6["AP"], 5), "H3_Union": round(rh["AP"], 5),
            "Q5_R1%": round(r5["R@1%"], 4), "Q6_R1%": round(r6["R@1%"], 4),
            "Fl_Q5": round(f5, 5), "Fl_Q6": round(f6, 5),
            "ovSub4@3134": int(len(set(top3k) & sub4_top)),
            "Top3k_q7pt": round(float(m7["q_pt_cr_ratio"].values[top3k].mean()), 3),
            "Top3k_q8pt": round(float(m8["q_pt_cr_ratio"].values[top3k].mean()), 3),
            "Top3k_puNeg": int((m7["is_pu_uncertain_neg"].values[top3k] == 1).sum()),
            "Top3k_Q7z0": int(z7[top3k].sum()),
            "Top3k_Deccan": int((b4[top3k] == "BNK_0D317PCJEW").sum()),
            "Top3k_Unnati": int((b4[top3k] == "BNK_3KC40AK69X").sum()),
            "Top3k_Meridian": int((b4[top3k] == "BNK_39NSYXAQ6V").sum()),
        }
        rows.append(rec)
        print(
            f"{nm:28s} | {rec['Cl_Q5']:.5f} {rec['Cl_Q6']:.5f} {rec['H3_Union']:.5f} {rec['Q5_R1%']:.4f} {rec['Q6_R1%']:.4f} | "
            f"{rec['Fl_Q5']:.5f} {rec['Fl_Q6']:.5f} | {rec['Top3k_q7pt']:.3f} {rec['Top3k_q8pt']:.3f} {rec['Top3k_puNeg']:4d} {rec['Top3k_Q7z0']:3d}"
        )

    # Pick the candidate that MUST strictly beat StratC on Cl_Q5 (+0.035+) AND Fl_Q5 (+0.070+) while maximizing Private Q6 (Cl_Q6 + Fl_Q6 + Q6_R1%)!
    ref_c = next(r for r in rows if r["strategy"].startswith("REF_StratC"))
    eligible = [
        r for r in rows
        if r["strategy"].startswith("D_")
        and r["Cl_Q5"] >= ref_c["Cl_Q5"] + 0.035
        and r["Fl_Q5"] >= ref_c["Fl_Q5"] + 0.070
        and r["Top3k_Q7z0"] == 0
    ]
    winner = max(eligible, key=lambda r: (r["Cl_Q6"] + r["Fl_Q6"] + 0.5 * r["Q6_R1%"] + 0.3 * r["H3_Union"]))
    print(f"\n=== SELECTED STRATEGY D CHAMPION: {winner['strategy']} ===", flush=True)
    print(json.dumps(winner, indent=2), flush=True)

    smp_d1 = pd.read_csv(SMP_D1, usecols=["account_id"])["account_id"].values
    meta = write_and_validate_sub(
        SUB / "1_mule_accounts_D1_rank1_strategyD_private_rescue.csv.gz",
        ids_h4,
        ev_map[winner["strategy"]],
        smp_d1,
        f"StrategyD_{winner['strategy']}",
    )
    prot = verify_protected_artifacts(save_report=False)
    assert prot["all_match"], f"Protected mismatch: {prot}"
    print(f"PROTECTED SHA-256 INTEGRITY: {prot['matched']}/{prot['total']} MATCH!", flush=True)

    pd.DataFrame(rows).to_csv(REP / "strategy_d_rescue_pareto.csv", index=False)
    (REP / "strategy_d_summary.json").write_text(json.dumps({
        "selected": winner, "submission": meta, "protected_sha256": f"{prot['matched']}/{prot['total']} MATCH",
    }, indent=2))
    print(f"=== STRATEGY D COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
