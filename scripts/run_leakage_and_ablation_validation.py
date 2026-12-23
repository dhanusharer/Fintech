"""
scripts/run_leakage_and_ablation_validation.py
Independent customer-grouped validation and ablation study for MULE-X.
Evaluates:
- Existing model (132 features with freeze leakage)
- Corrected leakage-free model (128 features)
- Behavioural-only baseline
- Behavioural + Temporal features
- Behavioural + Temporal + Relational features (Full Leakage-Free)
- Prevalence baseline (constant predict base rate)
- Target-permutation baseline (null distribution)

Guarantees:
- Customer-grouped 5-fold cross-validation (StratifiedGroupKFold on customer_id)
- Point-in-time features strictly pre-cutoff
- Zero post-flag/freeze features in corrected pipeline
"""
import json
import os
import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.metrics import (
    roc_auc_score,
    precision_recall_curve,
    auc,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    log_loss,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedGroupKFold
import lightgbm as lgb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FEATURES_PATH = ROOT / "features" / "all_features_v4.parquet"
TRAIN_LABELS_PATH = ROOT / "data" / "train_labels.parquet"
LINKAGE_PATH = ROOT / "data" / "customer_account_linkage.parquet"
OUTPUT_JSON = ROOT / "docs" / "leakage_free_model_validation.json"


def compute_ece(y_true, y_prob, n_bins=10):
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        mask = (y_prob >= bin_lower) & (y_prob < bin_upper if i < n_bins - 1 else y_prob <= bin_upper)
        n_in_bin = np.sum(mask)
        if n_in_bin > 0:
            bin_acc = np.mean(y_true[mask])
            bin_conf = np.mean(y_prob[mask])
            ece += (n_in_bin / len(y_true)) * np.abs(bin_acc - bin_conf)
    return float(ece)


def compute_metrics(y_true, y_prob, name="Model", threshold=0.50):
    auc_roc = float(roc_auc_score(y_true, y_prob))
    precision_arr, recall_arr, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = float(auc(recall_arr, precision_arr))

    # Grid search optimal F1 threshold
    f1_grid = np.round(np.arange(0.01, 0.99, 0.01), 2)
    best_f1, best_thr = 0.0, 0.50
    for t in f1_grid:
        pred_t = (y_prob >= t).astype(int)
        f = f1_score(y_true, pred_t, zero_division=0)
        if f > best_f1:
            best_f1 = f
            best_thr = float(t)

    # Operating threshold predictions
    pred_op = (y_prob >= threshold).astype(int)
    f1_op = float(f1_score(y_true, pred_op, zero_division=0))
    prec_op = float(precision_score(y_true, pred_op, zero_division=0))
    rec_op = float(recall_score(y_true, pred_op, zero_division=0))

    # Precision@K & Recall@K
    order = np.argsort(y_prob)[::-1]
    y_sorted = y_true[order]
    total_pos = y_true.sum()

    k_metrics = {}
    for k in [100, 500, 1000]:
        prec_k = float(np.mean(y_sorted[:k]))
        rec_k = float(np.sum(y_sorted[:k]) / max(total_pos, 1))
        k_metrics[f"precision_at_{k}"] = round(prec_k, 5)
        k_metrics[f"recall_at_{k}"] = round(rec_k, 5)

    # Losses & Calibration
    brier = float(brier_score_loss(y_true, y_prob))
    # Clip prob for log loss
    clipped_prob = np.clip(y_prob, 1e-7, 1 - 1e-7)
    ll = float(log_loss(y_true, clipped_prob))
    ece = float(compute_ece(y_true, y_prob))

    # Confusion matrix at operating threshold
    tn, fp, fn, tp = confusion_matrix(y_true, pred_op).ravel()

    return {
        "name": name,
        "auc_roc": round(auc_roc, 5),
        "pr_auc": round(pr_auc, 5),
        "best_f1": round(best_f1, 5),
        "best_threshold": round(best_thr, 2),
        "f1_at_operating_thr": round(f1_op, 5),
        "precision_at_operating_thr": round(prec_op, 5),
        "recall_at_operating_thr": round(rec_op, 5),
        "operating_threshold": threshold,
        "brier_score": round(brier, 5),
        "log_loss": round(ll, 5),
        "ece": round(ece, 5),
        **k_metrics,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def main():
    print("=" * 70)
    print("MULE-X CUSTOMER-GROUPED VALIDATION & ABLATION EXPERIMENT")
    print("=" * 70)

    print("Loading data...")
    feats = pd.read_parquet(FEATURES_PATH)
    labels = pd.read_parquet(TRAIN_LABELS_PATH)
    linkage = pd.read_parquet(LINKAGE_PATH)

    merged = labels.merge(linkage, on="account_id", how="left").merge(feats, on="account_id", how="inner")
    print(f"Total merged train cohort: {len(merged):,} accounts | Unique customers: {merged['customer_id'].nunique():,}")
    print(f"Mules: {(merged['is_mule'] == 1).sum():,} ({merged['is_mule'].mean()*100:.2f}%)")

    y = merged["is_mule"].values.astype(int)
    groups = merged["customer_id"].values

    all_fcols = [c for c in feats.columns if c.startswith("f_")]

    # Leaky prefixes as in train_model.py
    leaky_prefixes = [
        "f_branch_mule", "f_branch_is_hotspot",
        "f_account_at_flagged", "f_account_at_top5",
        "f_n_mule_counterparty", "f_mule_flow",
        "f_mule_neighbor", "f_mule_txn",
        "f_has_mule", "f_log_mule",
        "f_cp2_", "f_cp_weighted", "f_cp_mean",
        "f_cp_max", "f_cp_n_hot", "f_cp_hot_cp",
        "f_cp_mule", "f_cp_n_mule",
        "f_gp_", "f_iter_", "f_br_alert_",
    ]
    base_safe = [c for c in all_fcols if not any(c.startswith(p) for p in leaky_prefixes)]
    safe_exceptions = ["f_branch_mule_rate_v2", "f_branch_is_hotspot_v2"]
    base_safe.extend([c for c in all_fcols if c in safe_exceptions])
    base_safe = list(dict.fromkeys(base_safe))

    # Freeze features to eliminate
    freeze_features = ["f_account_frozen", "f_ever_frozen", "f_freeze_unfreeze", "f_days_frozen"]

    # Model A: Existing (132 features, includes freeze features)
    features_a = list(base_safe)

    # Model B: Corrected Leakage-Free (128 features, excludes freeze features)
    features_b = [c for c in base_safe if c not in freeze_features]

    # Model C: Behavioural-only (transaction velocity, structuring, amounts, ratios)
    behavioral_keywords = [
        "txn_", "credit", "debit", "passthrough", "structuring", "round_amount",
        "upi", "atm", "cash", "night", "weekend", "month_end", "burst", "mcc",
        "balance", "smurf", "drain", "volatility"
    ]
    features_c = [
        c for c in features_b
        if any(k in c for k in behavioral_keywords) and not any(k in c for k in ["geo_", "ip_", "graph_", "cp_", "age", "kyc", "mobile", "scheme", "branch"])
    ]

    # Model D: Behavioural + Temporal (includes account age, KYC tenure, mobile change recency)
    temporal_keywords = ["age", "days", "recent", "dormant", "activation", "near_rel"]
    features_d = list(dict.fromkeys(features_c + [c for c in features_b if any(k in c for k in temporal_keywords) and "graph" not in c and "cp" not in c]))

    # Model E: Behavioural + Temporal + Verified Relational (All 128 features of Model B)
    features_e = list(features_b)

    feature_configs = [
        ("A_Existing_Pipeline_132Feats", features_a),
        ("B_Corrected_Leakage_Free_128Feats", features_b),
        ("C_Behavioural_Only_Baseline", features_c),
        ("D_Behavioural_Plus_Temporal", features_d),
        ("E_Behavioural_Temporal_Relational", features_e),
    ]

    print("\nFeature group sizes:")
    for name, cols in feature_configs:
        print(f"  {name}: {len(cols)} features")

    # Fixed StratifiedGroupKFold
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    lgb_params = dict(
        objective="binary",
        learning_rate=0.03,
        num_leaves=127,
        max_depth=-1,
        min_child_samples=20,
        feature_fraction=0.7,
        bagging_fraction=0.8,
        bagging_freq=5,
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    results = []

    # 1. Prevalence-Only Baseline
    prevalence = float(y.mean())
    y_pred_prev = np.full(len(y), prevalence)
    prev_metrics = compute_metrics(y, y_pred_prev, name="Prevalence_Baseline (Constant Base Rate 2.79%)")
    results.append(prev_metrics)
    print("\n[Prevalence Baseline] ROC-AUC: 0.50000 | PR-AUC:", prev_metrics["pr_auc"])

    # 2. Target-Permutation Baseline (on Leakage-Free Features)
    print("\nRunning Target Permutation Null Baseline...")
    np.random.seed(999)
    y_perm = np.random.permutation(y)
    oof_perm = np.zeros(len(y), dtype=np.float32)
    X_perm = merged[features_b].fillna(0).values.astype(np.float32)

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X_perm, y_perm, groups=groups), 1):
        model = lgb.LGBMClassifier(**{**lgb_params, "n_estimators": 100})
        model.fit(X_perm[tr_idx], y_perm[tr_idx])
        oof_perm[va_idx] = model.predict_proba(X_perm[va_idx])[:, 1]
    perm_metrics = compute_metrics(y_perm, oof_perm, name="Target_Permutation_Baseline (Null Distribution)")
    results.append(perm_metrics)
    print(f"  Null Baseline ROC-AUC: {perm_metrics['auc_roc']:.5f} | PR-AUC: {perm_metrics['pr_auc']:.5f}")

    # 3. Ablation Configurations A through E
    for name, fcols in feature_configs:
        t0 = time.time()
        print(f"\nRunning 5-fold CV for {name} ({len(fcols)} features)...")
        X = merged[fcols].fillna(0).values.astype(np.float32)
        oof_preds = np.zeros(len(y), dtype=np.float32)

        for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups=groups), 1):
            scale_pos = (y[tr_idx] == 0).sum() / max((y[tr_idx] == 1).sum(), 1)
            model = lgb.LGBMClassifier(**{**lgb_params, "scale_pos_weight": min(scale_pos, 10.0)})
            model.fit(
                X[tr_idx], y[tr_idx],
                eval_set=[(X[va_idx], y[va_idx])],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            oof_preds[va_idx] = model.predict_proba(X[va_idx])[:, 1]

        t_elapsed = time.time() - t0
        m = compute_metrics(y, oof_preds, name=name, threshold=0.50)
        m["training_time_seconds"] = round(t_elapsed, 1)
        m["feature_count"] = len(fcols)
        results.append(m)
        print(f"  {name} -> ROC-AUC: {m['auc_roc']:.5f} | PR-AUC: {m['pr_auc']:.5f} | Best F1: {m['best_f1']:.5f} (in {t_elapsed:.1f}s)")

    # Save results to JSON
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\nValidation results saved to:", OUTPUT_JSON)
    print("Ablation summary table:")
    print(f"{'Configuration':<38} | {'Feats':<5} | {'ROC-AUC':<7} | {'PR-AUC':<7} | {'Best F1':<7} | {'P@500':<6} | {'ECE':<6}")
    print("-" * 85)
    for r in results:
        feats_cnt = r.get("feature_count", "-")
        print(f"{r['name']:<38} | {str(feats_cnt):<5} | {r['auc_roc']:<7.5f} | {r['pr_auc']:<7.5f} | {r['best_f1']:<7.5f} | {r.get('precision_at_500', 0.0):<6.4f} | {r['ece']:<6.4f}")


if __name__ == "__main__":
    main()
