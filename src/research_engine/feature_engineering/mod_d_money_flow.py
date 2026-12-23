"""
src/research_engine/feature_engineering/mod_d_money_flow.py
Module D (~60 features): Money-Flow Physics.
Strictly distinguishes:
  1. Aggregate window credit-vs-debit velocity/volume matching (5m, 15m, 30m, 60m, 6h, 24h, 48h, 7d)
  2. Chronological amount-conserving FIFO & LIFO fund-matching physics (matched fraction,
     unmatched residual volume, holding-time percentiles, post-credit sweep & zero-balance transitions)
Compiled via Numba @njit over DuckDB pre-sorted account arrays.
"""
from __future__ import annotations

from typing import List, Tuple
import duckdb
from numba import njit
import numpy as np
import pandas as pd

from src.research_engine.feature_engineering.manifest import FeatureSpec

_MD_COLS = [
    # 1. Aggregate window pass-through (credit->debit volume ratio within W, debit/credit within W) [8*3 = 24]
    "md_agg_pt_5m", "md_agg_pt_15m", "md_agg_pt_30m", "md_agg_pt_60m",
    "md_agg_pt_6h", "md_agg_pt_24h", "md_agg_pt_48h", "md_agg_pt_7d",
    "md_cred_drained_5m_pct", "md_cred_drained_15m_pct", "md_cred_drained_30m_pct", "md_cred_drained_60m_pct",
    "md_cred_drained_6h_pct", "md_cred_drained_24h_pct", "md_cred_drained_48h_pct", "md_cred_drained_7d_pct",
    "md_same_hour_turnover_ratio", "md_same_day_turnover_ratio", "md_rapid_drain_events_24h", "md_rapid_drain_events_1h",
    "md_retention_ratio_net_div_cred", "md_avg_deb_to_cred_ratio_24h", "md_consolidation_in_deg_ratio", "md_dispersion_out_deg_ratio",
    # 2. Credit-to-first-debit lag distribution [6]
    "md_c2d_lag_min_sec", "md_c2d_lag_p10_sec", "md_c2d_lag_p50_sec", "md_c2d_lag_p90_sec", "md_c2d_lag_mean_sec", "md_c2d_lag_iqr_sec",
    # 3. Strict FIFO amount-conserving matching [14]
    "md_fifo_matched_vol", "md_fifo_matched_pct_of_cred", "md_fifo_unmatched_cred_vol", "md_fifo_unmatched_cred_pct",
    "md_fifo_hold_p10_sec", "md_fifo_hold_p50_sec", "md_fifo_hold_p90_sec", "md_fifo_hold_mean_sec", "md_fifo_hold_iqr_sec",
    "md_fifo_lt15m_vol_pct", "md_fifo_lt1h_vol_pct", "md_fifo_lt6h_vol_pct", "md_fifo_lt24h_vol_pct", "md_fifo_lt7d_vol_pct",
    # 4. Strict LIFO amount-conserving matching [6]
    "md_lifo_hold_p50_sec", "md_lifo_hold_mean_sec", "md_lifo_lt15m_vol_pct", "md_lifo_lt1h_vol_pct", "md_lifo_lt24h_vol_pct", "md_lifo_matched_pct",
    # 5. Balance drawdown after credits, zero-balance sweeps & exact-match echoes [10]
    "md_post_cred_bal_sweep_80pct_rate", "md_post_cred_bal_sweep_95pct_rate", "md_zero_bal_after_deb_rate",
    "md_near_zero_sweep_cnt", "md_exact_amt_c2d_match_cnt", "md_exact_amt_c2d_match_pct",
    "md_near_amt_c2d_5pct_cnt", "md_near_amt_c2d_5pct_ratio", "md_round_trip_echo_score", "md_max_24h_passthrough_amt",
]


@njit
def _compute_account_physics(ts: np.ndarray, amt: np.ndarray, is_cred: np.ndarray, bal: np.ndarray) -> np.ndarray:
    out = np.zeros(60, dtype=np.float64)
    n = len(ts)
    if n == 0:
        return out

    # Track total credits & debits (positive amounts only; reversals filtered upstream)
    tot_cred = 0.0
    tot_deb = 0.0
    n_cred = 0
    n_deb = 0
    for i in range(n):
        if is_cred[i] == 1:
            tot_cred += amt[i]
            n_cred += 1
        else:
            tot_deb += amt[i]
            n_deb += 1

    if tot_cred <= 0.0 or tot_deb <= 0.0:
        out[20] = 1.0 if tot_cred > 0 else 0.0
        out[32] = tot_cred
        out[33] = 1.0 if tot_cred > 0 else 0.0
        return out

    windows = np.array([300.0, 900.0, 1800.0, 3600.0, 21600.0, 86400.0, 172800.0, 604800.0])

    # 1. Credit-to-next-debit lag & credit drained within window W
    lags = np.empty(n_cred, dtype=np.float64)
    lag_cnt = 0
    drained_w = np.zeros(8, dtype=np.float64)
    c2d_exact_cnt = 0
    c2d_near5_cnt = 0
    sweep_80 = 0
    sweep_95 = 0
    rapid_24h = 0
    rapid_1h = 0
    max_24h_pt = 0.0

    # Rolling pointer to first debit after current credit
    deb_ptr = 0
    for i in range(n):
        if is_cred[i] == 1:
            t_c = ts[i]
            a_c = amt[i]
            b_c = bal[i]
            while deb_ptr < n and (deb_ptr <= i or is_cred[deb_ptr] == 1):
                deb_ptr += 1
            if deb_ptr < n:
                dt_first = ts[deb_ptr] - t_c
                if dt_first >= 0.0:
                    lags[lag_cnt] = dt_first
                    lag_cnt += 1
                    if dt_first <= 3600.0:
                        rapid_1h += 1
                    if dt_first <= 86400.0:
                        rapid_24h += 1
            # Scan forward debits within 7 days
            deb_sums = np.zeros(8, dtype=np.float64)
            min_bal_24h = b_c
            matched_ex = False
            matched_n5 = False
            j = i + 1
            while j < n and (ts[j] - t_c) <= 604800.0:
                if is_cred[j] == 0:
                    dt = ts[j] - t_c
                    a_d = amt[j]
                    for w in range(8):
                        if dt <= windows[w]:
                            deb_sums[w] += a_d
                    if dt <= 86400.0:
                        if bal[j] < min_bal_24h:
                            min_bal_24h = bal[j]
                        if abs(a_d - a_c) <= 1.0:
                            matched_ex = True
                        if a_c > 0 and abs(a_d - a_c) / a_c <= 0.05:
                            matched_n5 = True
                j += 1
            for w in range(8):
                drained_w[w] += min(a_c, deb_sums[w])
            if deb_sums[5] > max_24h_pt:
                max_24h_pt = min(a_c, deb_sums[5])
            if matched_ex:
                c2d_exact_cnt += 1
            if matched_n5:
                c2d_near5_cnt += 1
            if b_c > 0.0:
                drop_ratio = (b_c - min_bal_24h) / b_c
                if drop_ratio >= 0.80:
                    sweep_80 += 1
                if drop_ratio >= 0.95:
                    sweep_95 += 1

    for w in range(8):
        out[w] = drained_w[w] / max(tot_deb, 1e-9)
        out[8 + w] = drained_w[w] / max(tot_cred, 1e-9)

    out[16] = drained_w[3] / max(tot_cred + tot_deb, 1e-9) * 2.0
    out[17] = drained_w[5] / max(tot_cred + tot_deb, 1e-9) * 2.0
    out[18] = float(rapid_24h)
    out[19] = float(rapid_1h)
    out[20] = max(0.0, (tot_cred - tot_deb) / max(tot_cred, 1e-9))
    out[21] = tot_deb / max(tot_cred, 1e-9)
    out[22] = n_cred / max(float(n), 1.0)
    out[23] = n_deb / max(float(n), 1.0)

    if lag_cnt > 0:
        valid_lags = np.sort(lags[:lag_cnt])
        out[24] = valid_lags[0]
        out[25] = np.percentile(valid_lags, 10.0)
        out[26] = np.percentile(valid_lags, 50.0)
        out[27] = np.percentile(valid_lags, 90.0)
        out[28] = float(np.mean(valid_lags))
        out[29] = np.percentile(valid_lags, 75.0) - np.percentile(valid_lags, 25.0)

    # 3. Chronological FIFO amount-conserving matching
    fifo_ts = np.empty(n_cred, dtype=np.float64)
    fifo_rem = np.empty(n_cred, dtype=np.float64)
    q_head = 0
    q_tail = 0

    hold_times = np.empty(n_cred + n_deb, dtype=np.float64)
    hold_vols = np.empty(n_cred + n_deb, dtype=np.float64)
    h_idx = 0
    fifo_matched = 0.0

    for i in range(n):
        if is_cred[i] == 1:
            fifo_ts[q_tail] = ts[i]
            fifo_rem[q_tail] = amt[i]
            q_tail += 1
        else:
            rem_d = amt[i]
            t_d = ts[i]
            while rem_d > 1e-9 and q_head < q_tail:
                take = min(rem_d, fifo_rem[q_head])
                hold_times[h_idx] = max(0.0, t_d - fifo_ts[q_head])
                hold_vols[h_idx] = take
                h_idx += 1
                fifo_matched += take
                fifo_rem[q_head] -= take
                rem_d -= take
                if fifo_rem[q_head] <= 1e-9:
                    q_head += 1

    out[30] = fifo_matched
    out[31] = fifo_matched / max(tot_cred, 1e-9)
    out[32] = max(0.0, tot_cred - fifo_matched)
    out[33] = max(0.0, tot_cred - fifo_matched) / max(tot_cred, 1e-9)

    if h_idx > 0:
        ht = hold_times[:h_idx]
        hv = hold_vols[:h_idx]
        ht_sorted = np.sort(ht)
        out[34] = np.percentile(ht_sorted, 10.0)
        out[35] = np.percentile(ht_sorted, 50.0)
        out[36] = np.percentile(ht_sorted, 90.0)
        out[37] = float(np.sum(ht * hv) / max(fifo_matched, 1e-9))
        out[38] = np.percentile(ht_sorted, 75.0) - np.percentile(ht_sorted, 25.0)
        v15m = v1h = v6h = v24h = v7d = 0.0
        for k in range(h_idx):
            t_k = ht[k]
            w_k = hv[k]
            if t_k <= 900.0:
                v15m += w_k
            if t_k <= 3600.0:
                v1h += w_k
            if t_k <= 21600.0:
                v6h += w_k
            if t_k <= 86400.0:
                v24h += w_k
            if t_k <= 604800.0:
                v7d += w_k
        out[39] = v15m / max(fifo_matched, 1e-9)
        out[40] = v1h / max(fifo_matched, 1e-9)
        out[41] = v6h / max(fifo_matched, 1e-9)
        out[42] = v24h / max(fifo_matched, 1e-9)
        out[43] = v7d / max(fifo_matched, 1e-9)

    # 4. Chronological LIFO amount-conserving matching
    lifo_ts = np.empty(n_cred, dtype=np.float64)
    lifo_rem = np.empty(n_cred, dtype=np.float64)
    sp = 0
    l_ht = np.empty(n_cred + n_deb, dtype=np.float64)
    l_hv = np.empty(n_cred + n_deb, dtype=np.float64)
    lh_idx = 0
    lifo_matched = 0.0

    for i in range(n):
        if is_cred[i] == 1:
            lifo_ts[sp] = ts[i]
            lifo_rem[sp] = amt[i]
            sp += 1
        else:
            rem_d = amt[i]
            t_d = ts[i]
            while rem_d > 1e-9 and sp > 0:
                top = sp - 1
                take = min(rem_d, lifo_rem[top])
                l_ht[lh_idx] = max(0.0, t_d - lifo_ts[top])
                l_hv[lh_idx] = take
                lh_idx += 1
                lifo_matched += take
                lifo_rem[top] -= take
                rem_d -= take
                if lifo_rem[top] <= 1e-9:
                    sp -= 1

    if lh_idx > 0:
        lht = l_ht[:lh_idx]
        lhv = l_hv[:lh_idx]
        out[44] = float(np.median(lht))
        out[45] = float(np.sum(lht * lhv) / max(lifo_matched, 1e-9))
        lv15m = lv1h = lv24h = 0.0
        for k in range(lh_idx):
            if lht[k] <= 900.0:
                lv15m += lhv[k]
            if lht[k] <= 3600.0:
                lv1h += lhv[k]
            if lht[k] <= 86400.0:
                lv24h += lhv[k]
        out[46] = lv15m / max(lifo_matched, 1e-9)
        out[47] = lv1h / max(lifo_matched, 1e-9)
        out[48] = lv24h / max(lifo_matched, 1e-9)
        out[49] = lifo_matched / max(tot_cred, 1e-9)

    # 5. Sweeps & exact matches
    zero_deb = 0
    for i in range(n):
        if is_cred[i] == 0 and bal[i] >= 0.0 and bal[i] <= 100.0:
            zero_deb += 1

    out[50] = sweep_80 / max(float(n_cred), 1.0)
    out[51] = sweep_95 / max(float(n_cred), 1.0)
    out[52] = zero_deb / max(float(n_deb), 1.0)
    out[53] = float(zero_deb)
    out[54] = float(c2d_exact_cnt)
    out[55] = c2d_exact_cnt / max(float(n_cred), 1.0)
    out[56] = float(c2d_near5_cnt)
    out[57] = c2d_near5_cnt / max(float(n_cred), 1.0)
    out[58] = (c2d_near5_cnt / max(float(n_cred), 1.0)) * out[42]
    out[59] = max_24h_pt
    return out


def compute_module_d_cohort(con: duckdb.DuckDBPyConnection) -> Tuple[pd.DataFrame, List[FeatureSpec]]:
    accts_all = con.execute("SELECT account_id FROM target_accts ORDER BY account_id").df()["account_id"].tolist()

    df_sorted = con.execute(
        """
        SELECT
            account_id,
            ts_epoch,
            amount,
            CASE WHEN txn_type = 'C' THEN 1 ELSE 0 END AS is_cred,
            COALESCE(balance_after_transaction, 0.0) AS bal
        FROM cohort_txns
        WHERE amount > 0 AND counterparty_id <> 'BANK_INTEREST'
        ORDER BY account_id, ts_epoch, transaction_id
        """
    ).df()

    res_map = {}
    if not df_sorted.empty:
        aids = df_sorted["account_id"].to_numpy()
        ts_arr = df_sorted["ts_epoch"].to_numpy(dtype=np.float64)
        amt_arr = df_sorted["amount"].to_numpy(dtype=np.float64)
        cred_arr = df_sorted["is_cred"].to_numpy(dtype=np.int8)
        bal_arr = df_sorted["bal"].to_numpy(dtype=np.float64)

        # Locate contiguous boundaries per account_id
        change_idx = np.flatnonzero(aids[1:] != aids[:-1]) + 1
        starts = np.concatenate(([0], change_idx))
        ends = np.concatenate((change_idx, [len(aids)]))
        for s, e in zip(starts, ends):
            res_map[str(aids[s])] = _compute_account_physics(ts_arr[s:e], amt_arr[s:e], cred_arr[s:e], bal_arr[s:e])

    zero_vec = np.zeros(60, dtype=np.float32)
    mat = np.vstack([res_map.get(a, zero_vec) for a in accts_all]).astype(np.float32) if accts_all else np.empty((0, 60), dtype=np.float32)
    out_df = pd.DataFrame(mat, columns=_MD_COLS)
    out_df.insert(0, "account_id", accts_all)

    specs = [
        FeatureSpec(
            feature_name=c,
            module="D_Money_Flow_Physics",
            formula=f"Chronological Numba FIFO/LIFO or window pass-through ({c})",
            description=f"Amount-conserving pass-through / balance-sweep signal: {c}",
            input_columns="transaction_timestamp,amount,txn_type,balance_after_transaction",
            source_table="data/transactions+transactions_additional",
            behavioural_pattern="pass_through_holding_time_fund_sweeps",
        )
        for c in _MD_COLS
    ]
    return out_df, specs
