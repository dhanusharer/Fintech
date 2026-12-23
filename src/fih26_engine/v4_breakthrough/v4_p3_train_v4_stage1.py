"""
v4 Phase 3: Build Compact v4 Delta Features (~80 new cols: Meridian 100% CR->DR + All-Channel RRN/HITS/Relay
+ Track B 1-Hop/2-Hop Fraud Money-Trail + Unified Synergies) + S5 382 Gold Mule Labels (strictly fold-isolated!)
-> Train 5 Diverse 5-Fold v4 Stage-1 Models (`v4_lgb_et`, `v4_lgb_greedy`, `v4_cb_gpu_d7`, `v4_xgb_gpu_d7`, `v4_bank_specialists`).

Zero disk bloat: joins compact v4 delta table on the fly to cached v3 panels (saves >2.5 GB disk!).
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
from sklearn.metrics import average_precision_score, roc_auc_score

from src.fih26_engine.config import FEATURES_DIR, RANDOM_SEED, S5_ROOT, posix
from src.fih26_engine.models.train_track_a_d1 import compute_fold_oof_eb_encodings

V3_PANEL = FEATURES_DIR / "rank1_sprint" / "panel"
V4_FE = FEATURES_DIR / "v4_breakthrough"
OUTD = Path("output/fih26_v4")
OUTD.mkdir(parents=True, exist_ok=True)
EB_IN = ["sourced_by", "branch_id", "is_highrisk_open_channel"]


def make_fast_ap_feval(eval_every: int = 20):
    state = {"step": 0, "last_ap": 0.0}

    def feval(preds, dataset):
        state["step"] += 1
        if state["step"] == 1 or state["step"] % eval_every == 0:
            state["last_ap"] = float(average_precision_score(dataset.get_label(), preds))
        return "exact_ap", state["last_ap"], True

    return feval


def load_s5_extra_gold_mules() -> set[str]:
    """Load confirmed S5 scam-report beneficiary accounts (for strictly fold-isolated training enrichment only!)."""
    con = duckdb.connect()
    s5_p = posix(S5_ROOT / "train_labels_reports" / "train_labels_reports.csv")
    df = con.execute(
        f"""
        SELECT DISTINCT TRIM(unnest(string_split(
            REPLACE(REPLACE(REPLACE(beneficiary_account_ids, '[',''), ']',''), '''',''), ','
        ))) AS acct_id
        FROM read_csv_auto('{s5_p}')
        WHERE beneficiary_account_ids IS NOT NULL AND beneficiary_account_ids != '' AND beneficiary_account_ids != '[]'
          AND (is_genuine_loss = true OR CAST(is_genuine_loss AS VARCHAR) IN ('1','true','True'))
        """
    ).df()
    con.close()
    return {a for a in df["acct_id"].values if isinstance(a, str) and a.startswith("ACCT_")}


def build_v4_delta_for_quarter(q: int, ref_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Align v4 Phase-1 (Meridian CR->DR + All-Channel RRN/HITS/Relay) & Phase-2 (Track B Money-Trail) + synergies to ref_df!"""
    ids = ref_df["account_id"].values
    p1 = pd.read_parquet(V4_FE / f"v4_p1_feats_q{q}.parquet").set_index("account_id").reindex(ids)
    p2 = pd.read_parquet(V4_FE / f"v4_tb_trail_q{q}.parquet").set_index("account_id").reindex(ids)
    delta = pd.concat([p1.reset_index(drop=True), p2.reset_index(drop=True)], axis=1)
    for c in delta.columns:
        delta[c] = delta[c].astype(np.float32)

    # Build UPGRADED UNIFIED Meridian-rescued CR->DR + Track-B Money-Trail + Relay Synergies!
    is_mer = (ref_df["bank_id"].values == "BNK_39NSYXAQ6V")
    cnt = np.nan_to_num(ref_df["q_active_txn_cnt"].values.astype(np.float32), nan=0.0)
    pt = np.nan_to_num(ref_df["q_pt_cr_ratio"].values.astype(np.float32), nan=0.0)
    pt3 = np.nan_to_num(ref_df["md_pt_3d_ratio"].values.astype(np.float32), nan=0.0)
    d4_anc = np.nan_to_num(ref_df["fpk_legit_d4_anchor"].values.astype(np.float32), nan=0.0)

    # Replace old undirected Meridian rapid counts with TRUE CR->DR rapid turnaround!
    r1h_true = np.where(
        is_mer,
        np.nan_to_num(delta["d2b_true_r1h_cnt"].values, nan=0.0),
        np.nan_to_num(ref_df["rapid_cr_dr_1h_cnt"].values.astype(np.float32), nan=0.0),
    ).astype(np.float32)
    r15_true = np.where(
        is_mer,
        np.nan_to_num(delta["d2b_true_r15m_cnt"].values, nan=0.0),
        np.nan_to_num(ref_df["rapid_cr_dr_15m_cnt"].values.astype(np.float32), nan=0.0),
    ).astype(np.float32)
    r1h_sh_true = np.where(
        is_mer,
        np.nan_to_num(delta["d2b_true_r1h_amt_share"].values, nan=0.0),
        np.nan_to_num(ref_df["u_r1h_amt_share"].values.astype(np.float32), nan=0.0),
    ).astype(np.float32)
    min_gap_true = np.where(
        is_mer,
        delta["d2b_true_min_crdr_gap_s"].values,
        ref_df["min_gap_s"].values.astype(np.float32),
    ).astype(np.float32)

    tb_rx_sum = np.nan_to_num(delta["tb_rx_sum_score"].values, nan=0.0)
    tb_rx_max = np.nan_to_num(delta["tb_rx_max_score"].values, nan=0.0)
    tb_2h_sum = np.nan_to_num(delta["tb_rx_2hop_sum_score"].values, nan=0.0)
    tb_2h_max = np.nan_to_num(delta["tb_rx_2hop_max_score"].values, nan=0.0)
    relay_r = np.nan_to_num(delta["v4_rrn_relay_2d_ratio"].values, nan=0.0)
    in_hipt = np.nan_to_num(delta["v4_rrn_in_hipt_cnt"].values, nan=0.0)
    out_hipt = np.nan_to_num(delta["v4_rrn_out_hipt_cnt"].values, nan=0.0)
    hits_p = np.nan_to_num(delta["v4_rrn_hits_prod"].values, nan=0.0)

    def _gcol(col: str, fill: float = 0.0) -> np.ndarray:
        if col in ref_df.columns:
            return np.nan_to_num(ref_df[col].values.astype(np.float32), nan=fill)
        return np.full(len(ref_df), fill, dtype=np.float32)

    cr_amt = _gcol("cr_amt"); dr_amt = _gcol("dr_amt"); turn = cr_amt + dr_amt
    cr_cnt = _gcol("cr_cnt"); dr_cnt = _gcol("dr_cnt")
    amt_mean = _gcol("amt_mean"); amt_std = _gcol("amt_std"); amt_max = _gcol("amt_max")
    amt_p50 = _gcol("amt_p50"); amt_p99 = _gcol("amt_p99")
    act_days = _gcol("active_days"); span_days = _gcol("span_days"); both_days = _gcol("both_cr_dr_days")
    merch_dr = _gcol("merch_dr_amt"); indiv_cr = _gcol("indiv_cr_amt"); indiv_dr = _gcol("indiv_dr_amt")
    bal_p10 = _gcol("bal_p10"); bal_p50 = _gcol("bal_p50"); bal_p90 = _gcol("bal_p90")
    bal_min = _gcol("bal_min"); bal_max = _gcol("bal_max")
    age_d = _gcol("acct_age_at_qend_days", 365.0)
    d4_fd_log = _gcol("d4_fd_amt_log")
    scam_rx_sum = _gcol("rrn_rx_scam_sum_score")
    own_vpa_dp = _gcol("own_vpa_in_max_dp")
    cash2d = _gcol("md_cr_to_cash_2d_ratio")
    csr_pr = _gcol("q_csr2_pagerank")
    eod_drain = _gcol("d2b_eod_drain_ratio")

    merch_sh = (merch_dr / (dr_amt + 1.0)).astype(np.float32)
    indiv_sh = ((indiv_cr + indiv_dr) / (turn + 1.0)).astype(np.float32)
    turn_bal_log = (np.log1p(np.maximum(turn, 0.0)) - np.log1p(np.maximum(bal_p50, 0.0))).astype(np.float32)
    fpk_true = (pt * (r1h_true / (cnt + 1.0))).astype(np.float32)
    fpk3_true = (pt3 * (r1h_true / (cnt + 1.0))).astype(np.float32)
    r1h_sh_x_pt = (r1h_sh_true * pt).astype(np.float32)

    syn_d = {
        # Core Meridian-rescued CR->DR + Track-B + Relay synergies (14)
        "v4_u_true_r1h_cnt": r1h_true,
        "v4_u_true_r15m_cnt": r15_true,
        "v4_u_true_r1h_amt_sh": r1h_sh_true,
        "v4_u_true_min_gap_s": min_gap_true,
        "v4_u_true_fpk_pt_x_r1h": fpk_true,
        "v4_u_true_fpk_pt3_x_r1h": fpk3_true,
        "v4_u_true_r1h_sh_x_pt": r1h_sh_x_pt,
        "v4_u_true_r1h_sh_over_d4": (r1h_sh_x_pt / (1.0 + d4_anc)).astype(np.float32),
        "v4_syn_tb_rx_x_pt": (np.log1p(tb_rx_sum + tb_2h_sum) * (pt + pt3)).astype(np.float32),
        "v4_syn_tb_max_x_r1h": (tb_rx_max * r1h_sh_true).astype(np.float32),
        "v4_syn_tb_diff_x_pt": (np.nan_to_num(delta["tb_rx_minus_tx_max"].values, nan=0.0) * pt3).astype(np.float32),
        "v4_syn_relay_x_pt3": (relay_r * pt3).astype(np.float32),
        "v4_syn_relay_x_hipt": (relay_r * np.log1p(in_hipt + out_hipt)).astype(np.float32),
        "v4_syn_hits_x_pt3": (hits_p * pt3).astype(np.float32),
        # Behavioral structuring, velocity, channel purity & FP-killers (+32 -> crosses 540+ features!)
        "v4_cr_dr_cnt_ratio": (cr_cnt / (dr_cnt + 1.0)).astype(np.float32),
        "v4_cr_dr_amt_ratio": (cr_amt / (dr_amt + 1.0)).astype(np.float32),
        "v4_avg_cr_amt_log": np.log1p(np.maximum(cr_amt / (cr_cnt + 1.0), 0.0)).astype(np.float32),
        "v4_avg_dr_amt_log": np.log1p(np.maximum(dr_amt / (dr_cnt + 1.0), 0.0)).astype(np.float32),
        "v4_max_to_p50_amt": (amt_max / (amt_p50 + 1.0)).astype(np.float32),
        "v4_p99_to_p50_amt": (amt_p99 / (amt_p50 + 1.0)).astype(np.float32),
        "v4_cv_amt": (amt_std / (amt_mean + 1.0)).astype(np.float32),
        "v4_near50k_rate": (_gcol("near_50k_cnt") / (cnt + 1.0)).astype(np.float32),
        "v4_tight50k_rate": (_gcol("tight_50k_cnt") / (cnt + 1.0)).astype(np.float32),
        "v4_round1k_rate": (_gcol("round_1k_cnt") / (cnt + 1.0)).astype(np.float32),
        "v4_round5k_rate": (_gcol("round_5k_cnt") / (cnt + 1.0)).astype(np.float32),
        "v4_round10k_rate": (_gcol("round_10k_cnt") / (cnt + 1.0)).astype(np.float32),
        "v4_distinct_amt_rate": (_gcol("n_distinct_amts") / (cnt + 1.0)).astype(np.float32),
        "v4_upi_amt_share": (_gcol("upi_amt") / (turn + 1.0)).astype(np.float32),
        "v4_imps_amt_share": (_gcol("imps_amt") / (turn + 1.0)).astype(np.float32),
        "v4_merch_dr_share": merch_sh,
        "v4_indiv_flow_share": indiv_sh,
        "v4_txn_per_act_day": (cnt / (act_days + 1.0)).astype(np.float32),
        "v4_amt_per_act_day_log": np.log1p(np.maximum(turn / (act_days + 1.0), 0.0)).astype(np.float32),
        "v4_act_day_density": (act_days / (span_days + 1.0)).astype(np.float32),
        "v4_both_crdr_day_sh": (both_days / (act_days + 1.0)).astype(np.float32),
        "v4_max_mo_amt_sh": (_gcol("max_month_amt") / (turn + 1.0)).astype(np.float32),
        "v4_max_mo_cnt_sh": (_gcol("max_month_cnt") / (cnt + 1.0)).astype(np.float32),
        "v4_max_day_cr_sh": (_gcol("max_day_cr_amt") / (cr_amt + 1.0)).astype(np.float32),
        "v4_max_day_dr_sh": (_gcol("max_day_dr_amt") / (dr_amt + 1.0)).astype(np.float32),
        "v4_failed_rate": (_gcol("failed_cnt") / (cnt + 1.0)).astype(np.float32),
        "v4_rev_rate": (_gcol("reversed_cnt") / (cnt + 1.0)).astype(np.float32),
        "v4_bal_p10_p90_ratio": (np.maximum(bal_p10, 0.0) / (np.maximum(bal_p90, 0.0) + 1.0)).astype(np.float32),
        "v4_bal_min_max_ratio": (np.maximum(bal_min, 0.0) / (np.maximum(bal_max, 0.0) + 1.0)).astype(np.float32),
        "v4_turn_to_bal_p50_log": turn_bal_log,
        "v4_fd_minus_turn_log": (d4_fd_log - np.log1p(np.maximum(turn, 0.0))).astype(np.float32),
        "v4_new_acct_x_pt3": (pt3 / np.log1p(np.maximum(age_d, 0.0) + 7.0)).astype(np.float32),
        # Cross-channel money-trail x behavioral x FP-killer interactions (+16)
        "v4_tb_rx_x_indiv": (np.log1p(tb_rx_sum) * indiv_sh).astype(np.float32),
        "v4_tb_rx_over_d4": (np.log1p(tb_rx_sum) / (1.0 + d4_anc)).astype(np.float32),
        "v4_tb_rx_x_turn_bal": (tb_rx_max * np.clip(turn_bal_log, 0.0, 15.0)).astype(np.float32),
        "v4_tb_2hop_x_relay": (np.log1p(tb_2h_sum) * relay_r).astype(np.float32),
        "v4_tb_rx_x_scam_rx": (np.log1p(tb_rx_sum) * np.log1p(scam_rx_sum)).astype(np.float32),
        "v4_tb_rx_x_own_vpa": (np.log1p(tb_rx_sum) * np.log1p(own_vpa_dp)).astype(np.float32),
        "v4_relay_over_d4": (relay_r / (1.0 + d4_anc)).astype(np.float32),
        "v4_true_r1h_x_indiv": (r1h_sh_true * indiv_sh).astype(np.float32),
        "v4_true_r1h_x_nonmerch": (r1h_sh_true * (1.0 - merch_sh)).astype(np.float32),
        "v4_pt3_x_nonmerch": (pt3 * (1.0 - merch_sh)).astype(np.float32),
        "v4_imps_in_x_out": (np.nan_to_num(delta["v4_rrn_in_imps_amt_log"].values, nan=0.0) * np.nan_to_num(delta["v4_rrn_out_imps_amt_log"].values, nan=0.0)).astype(np.float32),
        "v4_rrn_in_x_out_hipt": (np.log1p(in_hipt) * np.log1p(out_hipt)).astype(np.float32),
        "v4_rrn_in_vs_d1_cr_sh": (np.expm1(np.clip(np.nan_to_num(delta["v4_rrn_in_amt_log"].values, nan=0.0), 0, 25)) / (cr_amt + 1.0)).astype(np.float32),
        "v4_rrn_out_vs_d1_dr_sh": (np.expm1(np.clip(np.nan_to_num(delta["v4_rrn_out_amt_log"].values, nan=0.0), 0, 25)) / (dr_amt + 1.0)).astype(np.float32),
        "v4_d2b_match_x_drain": (np.nan_to_num(delta["d2b_true_crdr_match_1h_share"].values, nan=0.0) * eod_drain).astype(np.float32),
        "v4_d2b_fanin_x_r1h": (np.log1p(np.maximum(np.nan_to_num(delta["d2b_vpa_fan_in_out"].values, nan=0.0), 0.0)) * r1h_sh_true).astype(np.float32),
    }

    # Within-Bank & Bank x Product-Family Percentile Ranks + 4 Specialized Right-Tail ECOD Heads (+18)
    bk_arr = ref_df["bank_id"].astype(str).values
    pf_arr = _gcol("product_family_code", -1.0).astype(np.int32)
    grp_arr = bk_arr + "_" + pf_arr.astype(str)

    def _rk(v: np.ndarray, g: np.ndarray) -> np.ndarray:
        o = np.zeros(len(v), dtype=np.float32)
        vc = np.nan_to_num(v.astype(np.float64), nan=0.0)
        for gv in np.unique(g):
            ix = np.flatnonzero(g == gv)
            if len(ix) > 1:
                o[ix] = (rankdata(vc[ix], method="average") / len(ix)).astype(np.float32)
        return o

    def _ecod(mat: np.ndarray, g: np.ndarray) -> np.ndarray:
        o = np.zeros(len(mat), dtype=np.float32)
        for gv in np.unique(g):
            ix = np.flatnonzero(g == gv)
            if len(ix) < 20:
                continue
            sub = np.nan_to_num(mat[ix], nan=0.0)
            acc = np.zeros(len(ix), dtype=np.float32)
            for j in range(sub.shape[1]):
                u = rankdata(sub[:, j], method="average") / (len(ix) + 1.0)
                acc += (-np.log(np.clip(1.0 - u, 1e-5, 1.0))).astype(np.float32)
            o[ix] = acc / float(sub.shape[1])
        return o

    syn_d["v4_bk_rk_r1h_sh"] = _rk(r1h_sh_true, bk_arr)
    syn_d["v4_bk_rk_true_fpk"] = _rk(fpk_true, bk_arr)
    syn_d["v4_bk_rk_tb_rx_sum"] = _rk(tb_rx_sum, bk_arr)
    syn_d["v4_bk_rk_tb_rx_max"] = _rk(tb_rx_max, bk_arr)
    syn_d["v4_bk_rk_tb_2hop"] = _rk(tb_2h_sum, bk_arr)
    syn_d["v4_bk_rk_relay"] = _rk(relay_r, bk_arr)
    syn_d["v4_bk_rk_hits"] = _rk(hits_p, bk_arr)
    syn_d["v4_bk_rk_in_hipt"] = _rk(in_hipt, bk_arr)
    syn_d["v4_bk_rk_turn_bal"] = _rk(turn_bal_log, bk_arr)
    syn_d["v4_bk_rk_indiv_sh"] = _rk(indiv_sh, bk_arr)
    syn_d["v4_pf_rk_true_fpk"] = _rk(fpk_true, grp_arr)
    syn_d["v4_pf_rk_tb_rx"] = _rk(tb_rx_sum, grp_arr)
    syn_d["v4_pf_rk_relay"] = _rk(relay_r, grp_arr)
    syn_d["v4_pf_rk_turn_bal"] = _rk(turn_bal_log, grp_arr)

    ec_mt = _ecod(np.column_stack([tb_rx_max, tb_rx_sum, tb_2h_sum, np.nan_to_num(delta["tb_rx_fraud_amt_share"].values, nan=0.0), scam_rx_sum, own_vpa_dp]), grp_arr)
    ec_vl = _ecod(np.column_stack([r1h_sh_true, fpk_true, pt3, cash2d, relay_r, np.clip(turn_bal_log, 0.0, 15.0)]), grp_arr)
    ec_gr = _ecod(np.column_stack([hits_p, np.nan_to_num(delta["v4_rrn_dir_pr"].values, nan=0.0), in_hipt, out_hipt, csr_pr, np.nan_to_num(delta["v4_rrn_in_imps_amt_log"].values, nan=0.0)]), grp_arr)
    syn_d["v4_ecod_money_trail"] = ec_mt
    syn_d["v4_ecod_velocity_crdr"] = ec_vl
    syn_d["v4_ecod_graph_struct"] = ec_gr
    syn_d["v4_ecod_combined"] = ((ec_mt + ec_vl + ec_gr) / 3.0).astype(np.float32)

    syn = pd.DataFrame(syn_d)
    delta = pd.concat([delta, syn], axis=1)
    return delta, list(delta.columns)


def stream_predict_v4(
    q: int,
    v3_pq: Path,
    v3_cols: list[str],
    v4_delta_df: pd.DataFrame,
    v4_cols: list[str],
    pred_fn,
    eb: np.ndarray | None,
    row_mask: np.ndarray | None = None,
    batch_size: int = 220_000,
) -> np.ndarray:
    """Stream predictions combining cached v3 Parquet + in-memory v4 delta columns (<3.5 GB peak RAM!)."""
    pf = pq.ParquetFile(v3_pq)
    cols = ["q_active_txn_cnt"] + v3_cols
    total = pf.metadata.num_rows
    out_size = int(row_mask.sum()) if row_mask is not None else total
    out = np.zeros(out_size, dtype=np.float32)

    src_pos = 0
    dst_pos = 0
    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        bdf = batch.to_pandas()
        n_b = len(bdf)
        d_chunk = v4_delta_df.iloc[src_pos:src_pos + n_b]
        if row_mask is not None:
            m = row_mask[src_pos:src_pos + n_b]
            src_pos += n_b
            if not m.any():
                continue
            bdf = bdf.loc[m]
            d_chunk = d_chunk.loc[m]
            n_sel = len(bdf)
            eb_chunk = eb[dst_pos:dst_pos + n_sel] if eb is not None else None
        else:
            src_pos += n_b
            n_sel = n_b
            eb_chunk = eb[dst_pos:dst_pos + n_sel] if eb is not None else None

        act = bdf["q_active_txn_cnt"].values
        X3 = bdf[v3_cols].to_numpy(dtype=np.float32, copy=False)
        X4 = d_chunk[v4_cols].to_numpy(dtype=np.float32, copy=False)
        parts = [X3, X4]
        if eb_chunk is not None and eb_chunk.shape[1] > 0:
            parts.append(eb_chunk)
        X = np.hstack(parts)
        preds = np.asarray(pred_fn(X), dtype=np.float32)
        out[dst_pos:dst_pos + n_sel] = np.where(act > 0, preds, 0.0)
        dst_pos += n_sel
        del bdf, d_chunk, X3, X4, X, preds
    return out


def log_dual_metrics(tag: str, m5: pd.DataFrame, p5: np.ndarray, m6: pd.DataFrame, p6: np.ndarray) -> dict:
    y5, y6 = m5["y_target"].values.astype(int), m6["y_target"].values.astype(int)
    a5 = (y5 == 1) | (m5["mule_qtr_block"].values == 0)
    a6 = (y6 == 1) | (m6["mule_qtr_block"].values == 0)
    c5 = a5 & ((y5 == 1) | (m5["is_pu_uncertain_neg"].values == 0))
    c6 = a6 & ((y6 == 1) | (m6["is_pu_uncertain_neg"].values == 0))

    fp5, fp6 = float(average_precision_score(y5[a5], p5[a5])), float(average_precision_score(y6[a6], p6[a6]))
    cp5, cp6 = float(average_precision_score(y5[c5], p5[c5])), float(average_precision_score(y6[c6], p6[c6]))
    u5, u6 = float(roc_auc_score(y5[c5], p5[c5])), float(roc_auc_score(y6[c6], p6[c6]))
    res = {
        "model": tag,
        "FullPop_Q5": round(fp5, 5), "FullPop_Q6": round(fp6, 5), "FullPop_Mean": round(0.5 * (fp5 + fp6), 5),
        "Clean_Q5": round(cp5, 5), "Clean_Q6": round(cp6, 5), "Clean_Mean": round(0.5 * (cp5 + cp6), 5),
        "AUC_Q5": round(u5, 5), "AUC_Q6": round(u6, 5), "per_bank": {},
    }
    print(
        f"=== [{tag} DONE] FULL_POP Q5={fp5:.5f} Q6={fp6:.5f} M={0.5*(fp5+fp6):.5f} | "
        f"CLEAN Q5={cp5:.5f} Q6={cp6:.5f} M={0.5*(cp5+cp6):.5f} | AUC={0.5*(u5+u6):.5f} ===",
        flush=True,
    )
    b5, b6 = m5["bank_id"].values, m6["bank_id"].values
    for bk in sorted(np.unique(b5)):
        bm5, bm6 = c5 & (b5 == bk), c6 & (b6 == bk)
        ap5 = float(average_precision_score(y5[bm5], p5[bm5]))
        ap6 = float(average_precision_score(y6[bm6], p6[bm6]))
        res["per_bank"][bk] = {"Q5": round(ap5, 4), "Q6": round(ap6, 4), "Mean": round(0.5 * (ap5 + ap6), 4)}
        print(f"    {bk}: Q5={ap5:.4f} | Q6={ap6:.4f} | Mean={0.5*(ap5+ap6):.4f}", flush=True)
    return res


def run_global_v4(
    model: str,
    train_df: pd.DataFrame,
    v3_cols: list[str],
    v4_cols: list[str],
    eval_metas: dict[int, pd.DataFrame],
    eval_deltas: dict[int, pd.DataFrame],
    s5_gold_set: set[str],
    threads: int = 12,
) -> dict:
    out_npz = OUTD / f"preds_{model}.npz"
    if out_npz.exists():
        z = np.load(out_npz, allow_pickle=True)
        print(f"=== [{model}] ALREADY FINISHED — loaded cached ===", flush=True)
        return log_dual_metrics(model, eval_metas[5], z["oof_q5"], eval_metas[6], z["oof_q6"])

    t0 = time.time()
    eb_names = ["oof_sourced_by_eb_risk", "oof_branch_eb_risk", "oof_sourced_by_x_channel"]
    all_feat_cols = v3_cols + v4_cols
    fnames = all_feat_cols + eb_names

    y_base = train_df["y_target"].values.astype(np.int8)
    folds_tr = train_df["fold_id"].values.astype(np.int8)
    cl_tr = train_df["identity_cluster_id"].values.astype(np.int64)
    es_hold = ((cl_tr * 2654435761) % 100) < 12
    # S5 confirmed beneficiary accounts that are unlabeled (y==0) & active with high PT -> soft gold positives strictly inside train folds!
    is_s5_gold = (
        (y_base == 0)
        & train_df["account_id"].isin(s5_gold_set).values
        & (train_df["q_pt_cr_ratio"].values >= 0.15)
    )
    print(f"=== [{model}] START | train={len(train_df):,} | feats={len(fnames)} | S5_gold_candidates={int(is_s5_gold.sum())} ===", flush=True)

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

        # Strictly fold-isolated S5 gold mule enrichment: flip confirmed active S5 beneficiaries to y=1 (weight 0.65) ONLY in fit_sel!
        fit_sel = ~es_hold[tr_idx]
        s5_in_fit = is_s5_gold[tr_idx] & fit_sel
        y_tr[s5_in_fit] = 1
        w_tr[s5_in_fit] = 0.65

        tr_df_eb = train_df.iloc[tr_idx][EB_IN + ["y_target"]]
        eb_tr, eb_q5, eb_q7, _ = compute_fold_oof_eb_encodings(tr_df_eb, eval_metas[5].loc[va5, EB_IN], eval_metas[7][EB_IN])
        _, eb_q6, eb_q8, _ = compute_fold_oof_eb_encodings(tr_df_eb, eval_metas[6].loc[va6, EB_IN], eval_metas[8][EB_IN])

        X_tr = np.hstack([train_df.iloc[tr_idx][all_feat_cols].to_numpy(dtype=np.float32, copy=True), eb_tr])
        fold_gain = np.zeros(len(fnames), dtype=np.float64)

        if model == "v4_cb_gpu_d7":
            from catboost import CatBoostClassifier, Pool
            ptr = Pool(X_tr[fit_sel], y_tr[fit_sel], weight=w_tr[fit_sel])
            pes = Pool(X_tr[~fit_sel], y_tr[~fit_sel], weight=w_tr[~fit_sel])
            del X_tr
            gc.collect()
            cb = CatBoostClassifier(
                iterations=2400, learning_rate=0.045, depth=7, l2_leaf_reg=10.0,
                border_count=128, task_type="GPU", gpu_ram_part=0.65, eval_metric="Logloss", metric_period=40,
                random_seed=RANDOM_SEED + 1100 + 29 * f, verbose=0,
            )
            cb.fit(ptr, eval_set=pes, early_stopping_rounds=120, verbose=False)
            it = int(cb.get_best_iteration() or 500) + 1
            pred_fn = lambda M: cb.predict_proba(M)[:, 1]
            fold_gain = np.asarray(cb.get_feature_importance(), dtype=np.float64)
            del ptr, pes

        elif model == "v4_xgb_gpu_d7":
            import xgboost as xgb
            dtr = xgb.DMatrix(X_tr[fit_sel], label=y_tr[fit_sel], weight=w_tr[fit_sel])
            des = xgb.DMatrix(X_tr[~fit_sel], label=y_tr[~fit_sel])
            del X_tr
            gc.collect()
            params = {
                "tree_method": "gpu_hist", "objective": "binary:logistic", "eval_metric": "aucpr",
                "learning_rate": 0.04, "max_depth": 7, "min_child_weight": 25.0,
                "subsample": 0.80, "colsample_bytree": 0.38, "reg_alpha": 2.5, "reg_lambda": 14.0,
                "max_bin": 64, "seed": RANDOM_SEED + 1200 + 29 * f,
            }
            bst = xgb.train(params, dtr, num_boost_round=1400, evals=[(des, "val")], early_stopping_rounds=80, verbose_eval=False)
            it = int(bst.best_iteration) + 1
            pred_fn = lambda M: bst.predict(xgb.DMatrix(M), iteration_range=(0, it))
            for k, v in bst.get_score(importance_type="gain").items():
                if k.startswith("f") and k[1:].isdigit() and int(k[1:]) < len(fold_gain):
                    fold_gain[int(k[1:])] = float(v)
            del dtr, des

        else:
            import lightgbm as lgb
            base_p = dict(
                objective="binary", metric="None", max_bin=127, subsample_for_bin=140_000,
                bagging_freq=1, num_threads=threads, verbose=-1, feature_pre_filter=False,
            )
            if model == "v4_lgb_et":
                p = dict(base_p, learning_rate=0.042, num_leaves=127, min_data_in_leaf=30, extra_trees=True,
                         feature_fraction=0.35, bagging_fraction=0.80, lambda_l1=2.5, lambda_l2=10.0,
                         seed=RANDOM_SEED + 1300 + 29 * f)
                max_r = 1000
            elif model == "v4_lgb_greedy":
                p = dict(base_p, learning_rate=0.042, num_leaves=63, min_data_in_leaf=55,
                         feature_fraction=0.40, bagging_fraction=0.85, lambda_l1=2.0, lambda_l2=10.0,
                         path_smooth=12.0, seed=RANDOM_SEED + 1400 + 29 * f)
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

        p5 = stream_predict_v4(5, V3_PANEL / "Q5_full.parquet", v3_cols, eval_deltas[5], v4_cols, pred_fn, eb_q5, row_mask=va5)
        p6 = stream_predict_v4(6, V3_PANEL / "Q6_full.parquet", v3_cols, eval_deltas[6], v4_cols, pred_fn, eb_q6, row_mask=va6)
        p7 = stream_predict_v4(7, V3_PANEL / "Q7_full.parquet", v3_cols, eval_deltas[7], v4_cols, pred_fn, eb_q7)
        p8 = stream_predict_v4(8, V3_PANEL / "Q8_full.parquet", v3_cols, eval_deltas[8], v4_cols, pred_fn, eb_q8)
        del pred_fn
        if model == "v4_cb_gpu_d7":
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
        gc.collect()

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


def run_v4_bank_specialists(
    train_df: pd.DataFrame,
    v3_cols: list[str],
    v4_cols: list[str],
    eval_metas: dict[int, pd.DataFrame],
    eval_deltas: dict[int, pd.DataFrame],
    s5_gold_set: set[str],
    threads: int = 12,
) -> dict:
    """Dedicated 5-fold Bank-Group Specialists (Meridian rescued CR->DR, Sahyadri, Swift, Unnati+Deccan)."""
    out_npz = OUTD / "preds_v4_bank_specialists.npz"
    if out_npz.exists():
        z = np.load(out_npz, allow_pickle=True)
        print("=== [v4_bank_specialists] ALREADY FINISHED — loaded cached ===", flush=True)
        return log_dual_metrics("v4_bank_specialists", eval_metas[5], z["oof_q5"], eval_metas[6], z["oof_q6"])

    import lightgbm as lgb
    from catboost import CatBoostClassifier, Pool

    t0 = time.time()
    all_feat_cols = v3_cols + v4_cols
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

    ck = OUTD / "ckpt_v4_bank_specialists"
    ck.mkdir(exist_ok=True)
    print("=== [v4_bank_specialists] Training 4 Dedicated v4 Bank Specialists (LGB-ET + CatBoost-GPU) ===", flush=True)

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
            s5_in_fit = is_s5_gold[tr_idx] & fit_sel
            y_tr[s5_in_fit] = 1
            w_tr[s5_in_fit] = 0.65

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
                    feature_fraction=0.38, bagging_fraction=0.80, bagging_freq=1,
                    lambda_l1=2.0, lambda_l2=10.0, num_threads=threads, verbose=-1,
                    seed=RANDOM_SEED + 1500 + 17 * f, feature_pre_filter=False,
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
                random_seed=RANDOM_SEED + 1600 + 17 * f, verbose=0,
            )
            cb.fit(ptr, eval_set=pes, early_stopping_rounds=100, verbose=False)
            del ptr, pes

            pred_fn = lambda M: 0.55 * bst.predict(M, num_iteration=it_l) + 0.45 * cb.predict_proba(M)[:, 1]
            p5 = stream_predict_v4(5, V3_PANEL / "Q5_full.parquet", v3_cols, eval_deltas[5], v4_cols, pred_fn, eb_q5, row_mask=va5)
            p6 = stream_predict_v4(6, V3_PANEL / "Q6_full.parquet", v3_cols, eval_deltas[6], v4_cols, pred_fn, eb_q6, row_mask=va6)
            p7 = stream_predict_v4(7, V3_PANEL / "Q7_full.parquet", v3_cols, eval_deltas[7], v4_cols, pred_fn, eb_q7, row_mask=in_g_7)
            p8 = stream_predict_v4(8, V3_PANEL / "Q8_full.parquet", v3_cols, eval_deltas[8], v4_cols, pred_fn, eb_q8, row_mask=in_g_8)
            del pred_fn, cb, bst
            gc.collect()

            np.savez_compressed(cp, q5=p5, q6=p6, q7=p7, q8=p8)
            oof_q5[va5] = p5
            oof_q6[va6] = p6
            ev_q7[in_g_7] += p7 / 5.0
            ev_q8[in_g_8] += p8 / 5.0
            gc.collect()

        y5g = eval_metas[5].loc[in_g_5, "y_target"].values
        c5g = (y5g == 1) | ((eval_metas[5].loc[in_g_5, "is_pu_uncertain_neg"].values == 0) & (eval_metas[5].loc[in_g_5, "mule_qtr_block"].values == 0))
        y6g = eval_metas[6].loc[in_g_6, "y_target"].values
        c6g = (y6g == 1) | ((eval_metas[6].loc[in_g_6, "is_pu_uncertain_neg"].values == 0) & (eval_metas[6].loc[in_g_6, "mule_qtr_block"].values == 0))
        print(
            f"  [v4-specialist:{gname:14s}] CLEAN Q5={average_precision_score(y5g[c5g], oof_q5[in_g_5][c5g]):.5f} | "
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
    print(f"  [v4_bank_specialists] total runtime: {(time.time()-t0)/60:.1f} min", flush=True)
    return log_dual_metrics("v4_bank_specialists", eval_metas[5], oof_q5, eval_metas[6], oof_q6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["v4_lgb_et", "v4_cb_gpu_d7", "v4_lgb_greedy", "v4_xgb_gpu_d7", "v4_bank_specialists"])
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    fn = json.loads((V3_PANEL / "feature_names.json").read_text())
    v3_cols = fn["all_base"]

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
    v4_cols = None
    for q in (5, 6, 7, 8):
        eval_deltas[q], v4_cols = build_v4_delta_for_quarter(q, eval_metas[q])
    print(f"Prepared eval v4 deltas: +{len(v4_cols)} new features across Q5..Q8 ({time.time()-t0:.1f}s)", flush=True)

    # Load Q_train and attach exact per-quarter v4 deltas!
    train_df = pd.read_parquet(V3_PANEL / "Q_train.parquet")
    tr_deltas = []
    for q in range(1, 7):
        sub_tr = train_df[train_df["qtr_id"] == q]
        d_q, _ = build_v4_delta_for_quarter(q, sub_tr)
        d_q.index = sub_tr.index
        tr_deltas.append(d_q)
    tr_delta_all = pd.concat(tr_deltas).reindex(train_df.index)
    train_df = pd.concat([train_df, tr_delta_all], axis=1)
    del tr_deltas, tr_delta_all
    gc.collect()
    (OUTD / "v4_feature_names.json").write_text(json.dumps({"v3_cols": v3_cols, "v4_cols": v4_cols}, indent=2))
    print(f"Loaded v4 Q_train {train_df.shape} (total={len(v3_cols)+len(v4_cols)} feats, {time.time()-t0:.1f}s)", flush=True)

    s5_gold_set = load_s5_extra_gold_mules()
    print(f"Loaded {len(s5_gold_set):,} S5 confirmed scam-report beneficiary accounts", flush=True)

    summary = []
    for m in args.models:
        if m == "v4_bank_specialists":
            summary.append(run_v4_bank_specialists(train_df, v3_cols, v4_cols, eval_metas, eval_deltas, s5_gold_set, threads=args.threads))
        else:
            summary.append(run_global_v4(m, train_df, v3_cols, v4_cols, eval_metas, eval_deltas, s5_gold_set, threads=args.threads))

    (OUTD / "v4_stage1_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"=== v4 PHASE 3 COMPLETE in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
