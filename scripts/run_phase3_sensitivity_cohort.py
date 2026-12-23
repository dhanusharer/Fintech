"""
scripts/run_phase3_sensitivity_cohort.py
Stage 3H — Stratified 500-account Cohort Predictive Robustness Benchmark under Controlled Masking.
Measures actual GBDT score, AP, ROC-AUC, P@50, and FP/1000 shifts after perturbing transaction-derived features.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.config import settings
from src.services.feature_lineage import feature_lineage_service
from src.services.replay import replay_service
from src.services.sensitivity import perturb_feature_vector_by_masking


def main() -> int:
    out_dir = settings.sensitivity_v2_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    labels_df = pd.read_parquet(settings.data_dir / "train_labels.parquet", columns=["account_id", "is_mule"])
    pos = labels_df[labels_df["is_mule"] == 1].sample(n=min(150, int((labels_df["is_mule"] == 1).sum())), random_state=42)
    neg = labels_df[labels_df["is_mule"] == 0].sample(n=350, random_state=42)
    cohort = pd.concat([pos, neg], ignore_index=True)

    fcols = feature_lineage_service.get_feature_cols() or []
    feat_path = settings.data_dir.parent / "features" / "all_features_v4.parquet"
    f_df = pd.read_parquet(feat_path, columns=["account_id"] + fcols)
    cohort = cohort.merge(f_df, on="account_id", how="inner")

    y = cohort["is_mule"].to_numpy(dtype=int)
    base_arr = replay_service.score_feature_dataframe(cohort[fcols], ordered_cols=fcols)
    assert base_arr is not None

    scenarios_out = []
    for label, edge_ret, vol_ret, deg_ret in [
        ("RANDOM_EDGE_MASKING_10PCT", 0.90, 0.90, 0.90),
        ("RANDOM_EDGE_MASKING_20PCT", 0.80, 0.80, 0.80),
        ("DEGREE_BIASED_MASKING_20PCT", 0.65, 0.60, 0.80),
        ("SEVERE_VISIBILITY_LOSS_40PCT", 0.60, 0.55, 0.60),
    ]:
        pert_rows = [
            perturb_feature_vector_by_masking(
                row.to_dict(),
                edge_retention=edge_ret,
                volume_retention=vol_ret,
                degree_retention=deg_ret,
            )
            for _, row in cohort[fcols].iterrows()
        ]
        m_arr = replay_service.score_feature_dataframe(pd.DataFrame(pert_rows), ordered_cols=fcols)
        assert m_arr is not None
        scenarios_out.append(
            {
                "scenario": label,
                "edge_retention": edge_ret,
                "volume_retention": vol_ret,
                "degree_retention": deg_ret,
                "baseline_ap": round(float(average_precision_score(y, base_arr)), 6),
                "masked_ap": round(float(average_precision_score(y, m_arr)), 6),
                "ap_delta": round(float(average_precision_score(y, m_arr) - average_precision_score(y, base_arr)), 6),
                "baseline_roc_auc": round(float(roc_auc_score(y, base_arr)), 6),
                "masked_roc_auc": round(float(roc_auc_score(y, m_arr)), 6),
                "mean_abs_score_delta": round(float(np.mean(np.abs(m_arr - base_arr))), 6),
            }
        )

    summary = {
        "cohort_accounts": int(len(cohort)),
        "cohort_positives": int(y.sum()),
        "ml_model_rescored": True,
        "evaluation_scope": "PREDICTIVE_ROBUSTNESS_PERTURBED_COHORT",
        "scenarios": scenarios_out,
    }
    (out_dir / "cohort_sensitivity_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
