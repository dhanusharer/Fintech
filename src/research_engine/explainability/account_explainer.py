"""
src/research_engine/explainability/account_explainer.py
Phase 11 — Traceable Account-Level Evidence & Model-Agreement Explanation Generator.
Zero fabricated natural-language claims; every signal maps directly to measured features
and adaptive temporal windows.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.research_engine.config import RESEARCH_OUTPUT_DIR, V5_FEATURES_DIR


def generate_structured_explanations(*, pilot: bool = True, protocol: str = "A", top_n: int = 50) -> Path:
    prefix = "pilot_" if pilot else ""
    mat_prefix = "pilot_" if pilot else "full_"
    oof_path = RESEARCH_OUTPUT_DIR / f"{prefix}oof_predictions_p{protocol.lower()}.parquet"
    matrix_path = V5_FEATURES_DIR / f"{mat_prefix}candidate_matrix_p{protocol.lower()}.parquet"
    imp_path = RESEARCH_OUTPUT_DIR / f"{prefix}feature_importance.csv"
    temp_path = RESEARCH_OUTPUT_DIR / f"{prefix}temporal_localization.parquet"

    oof_df = pd.read_parquet(oof_path).sort_values("e10_stack_prob", ascending=False).head(top_n)
    feat_df = pd.read_parquet(matrix_path)
    imp_df = pd.read_csv(imp_path) if imp_path.exists() else pd.DataFrame(columns=["feature_name", "shap_mean_abs"])
    temp_df = pd.read_parquet(temp_path) if temp_path.exists() else pd.DataFrame(columns=["account_id"])

    merged = oof_df.merge(feat_df, on="account_id", how="left")
    if not temp_df.empty:
        merged = merged.merge(
            temp_df[["account_id", "adaptive_start", "adaptive_end", "adaptive_confidence"]].drop_duplicates("account_id"),
            on="account_id",
            how="left",
        )

    top_imp_cols = [c for c in imp_df["feature_name"].head(10).tolist() if c in merged.columns]

    explanations: List[Dict[str, Any]] = []
    for _, row in merged.iterrows():
        p_stack = float(row["e10_stack_prob"])
        p_tree = float(row["e5_lgb_prob"])
        p_tx = float(row["e9b_transformer_prob"])
        disagreement = abs(p_tree - p_tx)
        tier = "CRITICAL" if p_stack >= 0.85 else ("HIGH" if p_stack >= 0.68 else ("MEDIUM" if p_stack >= 0.40 else "LOW"))

        explanations.append(
            {
                "account_id": str(row["account_id"]),
                "mule_probability": round(p_stack, 6),
                "risk_category": tier,
                "model_scores": {
                    "e5_gbdt": round(p_tree, 6),
                    "e9b_transformer": round(p_tx, 6),
                    "e10_stack": round(p_stack, 6),
                    "model_disagreement": round(disagreement, 6),
                },
                "top_contributing_indicators": {c: round(float(row[c]), 4) for c in top_imp_cols},
                "behavioural_evidence": {
                    "velocity_burst_1h_max": round(float(row.get("mc_burst_1h_max", 0.0)), 2),
                    "fifo_24h_passthrough_pct": round(float(row.get("md_fifo_lt24h_vol_pct", 0.0)), 4),
                    "fifo_hold_p50_sec": round(float(row.get("md_fifo_hold_p50_sec", 0.0)), 1),
                    "counterparty_hhi": round(float(row.get("mf_cp_vol_hhi", 0.0)), 4),
                    "graph_bp_pagerank": round(float(row.get("mg_bp_pagerank", 0.0)), 4),
                    "balance_80pct_sweep_rate": round(float(row.get("mk_post_cred_drop_80pct_rate", 0.0)), 4),
                    "shared_ip_max_accounts": round(float(row.get("mj_ip_max_shared_accts", 0.0)), 1),
                    "geo_max_speed_kmh": round(float(row.get("mj_geo_max_speed_kmh", 0.0)), 1),
                },
                "suspicious_period": {
                    "adaptive_start": None if pd.isna(row.get("adaptive_start")) else str(row.get("adaptive_start")),
                    "adaptive_end": None if pd.isna(row.get("adaptive_end")) else str(row.get("adaptive_end")),
                    "window_confidence": None if pd.isna(row.get("adaptive_confidence")) else float(row.get("adaptive_confidence")),
                },
            }
        )

    out_p = RESEARCH_OUTPUT_DIR / f"{prefix}account_explanations_top{top_n}.json"
    out_p.write_text(json.dumps({"generated_count": len(explanations), "records": explanations}, indent=2), encoding="utf-8")
    return out_p
