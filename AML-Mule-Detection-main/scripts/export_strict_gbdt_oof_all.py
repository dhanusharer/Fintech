"""
scripts/export_strict_gbdt_oof_all.py
Export exact strict 5-fold Out-of-Fold predictions across all 96,091 labelled accounts
using the frozen `v7_GBDT_Ensemble` fold models (`models[fold_id - 1]`) for exact
account-aligned comparison in Phase 2D2 (runs in base Python, read-only on `models/`).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.temporal.fold_manifest import build_canonical_fold_manifest


def export_strict_gbdt_oof(output_path: Path) -> Path:
    manifest = build_canonical_fold_manifest(ROOT_DIR)
    feat = pd.read_parquet(ROOT_DIR / "features" / "all_features_v4.parquet")
    cols = joblib.load(ROOT_DIR / "models" / "feature_cols.pkl")
    lgb = joblib.load(ROOT_DIR / "models" / "lgb_models.pkl")
    xgb = joblib.load(ROOT_DIR / "models" / "xgb_models.pkl")
    cb = joblib.load(ROOT_DIR / "models" / "cb_models.pkl")
    wa, wb, wc = joblib.load(ROOT_DIR / "models" / "ensemble_weights.pkl")

    train_ids = set(manifest.train_accounts_for_eval_fold(0))
    sub = feat[feat["account_id"].isin(train_ids)].copy()
    sub["fold_id"] = [int(manifest.get_account(str(a)).fold_id) for a in sub["account_id"]]
    sub["label"] = [int(manifest.label_for(str(a))) for a in sub["account_id"]]

    oof = np.zeros(len(sub), dtype=np.float64)
    for f in range(1, 6):
        mask = (sub["fold_id"] == f).to_numpy()
        X_f = sub.loc[mask, cols].fillna(0).to_numpy(dtype=np.float32)
        raw = lgb[f - 1].predict_proba(X_f)[:, 1] * wa + xgb[f - 1].predict_proba(X_f)[:, 1] * wb + cb[f - 1].predict_proba(X_f)[:, 1] * wc
        oof[mask] = np.clip(np.power(raw, 0.85), 0.001, 0.999)

    out_df = pd.DataFrame(
        {
            "account_id": sub["account_id"].astype(str).tolist(),
            "fold_id": sub["fold_id"].astype(int).tolist(),
            "label": sub["label"].astype(int).tolist(),
            "strict_gbdt_oof_score": oof,
        }
    ).sort_values("account_id").reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(output_path, index=False)
    return output_path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT_DIR / "output" / "temporal_transformer_oof_v1" / "strict_gbdt_oof_96091.parquet")
    args = p.parse_args()
    out = export_strict_gbdt_oof(args.out)
    print("Wrote strict GBDT OOF table:", out)
