"""
src/research_engine/feature_engineering/mod_p_interactions.py
Module P (~10+ features): Domain Cross-Module Interactions & CBA-Inspired
Experimental Candidate Rule Indicators (strictly advisory features, zero auto-relabeling).
"""
from __future__ import annotations

from typing import List, Tuple
import numpy as np
import pandas as pd

from src.research_engine.feature_engineering.manifest import FeatureSpec


def compute_module_p(df_merged: pd.DataFrame) -> Tuple[pd.DataFrame, List[FeatureSpec]]:
    out = pd.DataFrame({"account_id": df_merged["account_id"]})

    def col(name: str, default: float = 0.0) -> np.ndarray:
        if name in df_merged.columns:
            return pd.to_numeric(df_merged[name], errors="coerce").fillna(default).to_numpy(dtype=np.float32)
        return np.full(len(df_merged), default, dtype=np.float32)

    fifo_pt = col("md_fifo_lt24h_vol_pct")
    cp_ent = col("mf_cp_vol_entropy")
    cp_hhi = col("mf_cp_vol_hhi")
    burst_1h = col("mc_burst_1h_max")
    reawaken = col("mc_reawaken_24h_burst_max")
    gs_vol = col("mb_gs_vol_growth_vs_baseline")
    band_48 = col("me_band_48k_50k_ratio")
    geo_spd = col("mj_geo_max_speed_kmh")
    ip_shared = col("mj_ip_max_shared_accts")
    bp_deg = col("mg_bp_deg")
    bal_sweep = col("mk_post_cred_drop_80pct_rate")
    bal_turn = col("mk_turnover_to_bal_mean_ratio")
    ch_sw = col("mi_ch_switch_rate")
    age_days = col("ml_account_age_days")

    out["mp_passthrough_x_cp_entropy"] = fifo_pt * cp_ent
    out["mp_burst1h_x_passthrough"] = np.log1p(burst_1h) * fifo_pt
    out["mp_dormancy_reawaken_x_gs_growth"] = np.log1p(reawaken) * np.log1p(np.maximum(gs_vol, 0.0))
    out["mp_structuring_x_cp_hhi"] = band_48 * (1.0 - cp_hhi)
    out["mp_geo_speed_x_burst"] = np.log1p(np.maximum(geo_spd, 0.0)) * np.log1p(burst_1h)
    out["mp_shared_ip_x_bp_degree"] = np.log1p(ip_shared) * np.log1p(bp_deg)
    out["mp_bal_sweep_x_turnover"] = bal_sweep * np.log1p(np.maximum(bal_turn, 0.0))
    out["mp_ch_switch_x_pt24h"] = ch_sw * fifo_pt
    out["mp_new_acct_high_turnover"] = (age_days <= 180.0).astype(np.float32) * np.log1p(np.maximum(bal_turn, 0.0))

    # CBA-inspired experimental interpretable rule matches (count 0..4)
    r1 = (fifo_pt >= 0.70) & (col("md_fifo_hold_p50_sec") > 0) & (col("md_fifo_hold_p50_sec") <= 3600.0)
    r2 = (reawaken >= 5.0) & (bal_sweep >= 0.50)
    r3 = (ip_shared >= 3.0) & (col("mf_cp_total_nuniq") >= 5.0)
    r4 = (col("me_band_45k_50k_cnt") >= 3.0) & (col("mh_gather_scatter_degree_product") >= 10.0)
    out["mp_cba_rule_candidate_hits"] = (r1.astype(np.float32) + r2.astype(np.float32) + r3.astype(np.float32) + r4.astype(np.float32))

    specs = [
        FeatureSpec(
            feature_name=c,
            module="P_Interactions_Rules",
            formula=f"Cross-module domain interaction or CBA rule ({c})",
            description=f"Composite behavioural interaction / experimental rule: {c}",
            input_columns="modules_b,c,d,e,f,g,h,i,j,k,l",
            source_table="features/v5_research/modules",
            behavioural_pattern="composite_pass_through_burst_network_interaction",
        )
        for c in out.columns
        if c != "account_id"
    ]
    return out, specs
