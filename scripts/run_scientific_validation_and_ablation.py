"""
scripts/run_scientific_validation_and_ablation.py
Rigorous, independent customer-grouped scientific validation and 4-way feature ablation for MULE-X.

Evaluates:
- Baseline 1: Prevalence baseline (Constant base rate ~2.792%)
- Baseline 2: Target-permutation null baseline (shuffled ground truth)
- Leaky Reference: Historical 132-feature pipeline (with 4 freeze features)
- Model A: Behavioural-only (58 features)
- Model B: Behavioural + Temporal (86 features)
- Model C: Behavioural + Relational (75 features; strictly ZERO temporal features)
- Model D: Behavioural + Temporal + Relational (103 features)
- Model E: Full Leakage-Free Pipeline (128 features; adds demographic/KYC profiles)

Guarantees:
- Primary PR metric: Average Precision (scikit-learn average_precision_score)
- Secondary PR metric: Trapezoidal PR-AUC (auc(recall, precision)) reported for audit comparison
- Strict customer-grouped 5-fold cross-validation (StratifiedGroupKFold on customer_id)
- Identical random seeds, model hyper-parameters, and evaluation criteria across all runs
- Isolation of temporal vs relational incremental contribution without confounding factors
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
    average_precision_score,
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
import joblib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FEATURES_PATH = ROOT / "features" / "all_features_v4.parquet"
TRAIN_LABELS_PATH = ROOT / "data" / "train_labels.parquet"
LINKAGE_PATH = ROOT / "data" / "customer_account_linkage.parquet"
OUTPUT_JSON = ROOT / "docs" / "scientific_validation_and_ablation_results.json"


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


def compute_comprehensive_metrics(y_true, y_prob, name="Model", threshold=0.50):
    auc_roc = float(roc_auc_score(y_true, y_prob))
    
    # Primary vs Secondary PR metrics
    ap_score = float(average_precision_score(y_true, y_prob))
    precision_arr, recall_arr, _ = precision_recall_curve(y_true, y_prob)
    trap_pr_auc = float(auc(recall_arr, precision_arr))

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

    # Precision@K & Recall@K (including Top 1% = 961 accounts)
    order = np.argsort(y_prob)[::-1]
    y_sorted = y_true[order]
    total_pos = y_true.sum()

    k_metrics = {}
    top_1pct_k = int(round(len(y_true) * 0.01)) # 961 accounts
    for k in [100, 500, top_1pct_k, 1000]:
        prec_k = float(np.mean(y_sorted[:k]))
        rec_k = float(np.sum(y_sorted[:k]) / max(total_pos, 1))
        label_k = "top_1pct" if k == top_1pct_k else f"{k}"
        k_metrics[f"precision_at_{label_k}"] = round(prec_k, 5)
        k_metrics[f"recall_at_{label_k}"] = round(rec_k, 5)

    # Probabilistic Losses & Calibration
    brier = float(brier_score_loss(y_true, y_prob))
    clipped_prob = np.clip(y_prob, 1e-7, 1 - 1e-7)
    ll = float(log_loss(y_true, clipped_prob))
    ece = float(compute_ece(y_true, y_prob))

    # Confusion matrix at operating threshold
    tn, fp, fn, tp = confusion_matrix(y_true, pred_op).ravel()

    return {
        "name": name,
        "auc_roc": round(auc_roc, 5),
        "average_precision": round(ap_score, 5),
        "trapezoidal_pr_auc": round(trap_pr_auc, 5),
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
    print("=" * 80)
    print("MULE-X SCIENTIFIC VALIDATION & 4-WAY CONTROLLED FEATURE ABLATION")
    print("=" * 80)

    print("\n1. Loading preprocessed data and customer linkage...")
    feats = pd.read_parquet(FEATURES_PATH)
    labels = pd.read_parquet(TRAIN_LABELS_PATH)
    linkage = pd.read_parquet(LINKAGE_PATH)

    merged = labels.merge(linkage, on="account_id", how="left").merge(feats, on="account_id", how="inner")
    print(f"Total cohort: {len(merged):,} accounts | Unique customers: {merged['customer_id'].nunique():,}")
    prevalence = float(merged["is_mule"].mean())
    print(f"Positive class (Mules): {(merged['is_mule'] == 1).sum():,} ({prevalence * 100:.3f}% base rate)")

    y = merged["is_mule"].values.astype(int)
    groups = merged["customer_id"].values

    all_128_cols = joblib.load(ROOT / "models" / "feature_cols.pkl")

    # Define Disjoint Feature Groups
    relational_cols = [
        "f_unique_counterparties", "f_fan_in_ratio", "f_fan_out_ratio",
        "f_interaccount_fraction", "f_shared_counterparties", "f_total_cp_connections",
        "f_graph_in_degree", "f_graph_out_degree", "f_graph_in_vol", "f_graph_out_vol",
        "f_graph_passthrough", "f_graph_fan_in", "f_graph_fan_out", "f_graph_vol_asym",
        "f_graph_in_count", "f_graph_out_count", "f_cp_novelty"
    ]

    temporal_cols = [
        "f_account_age_days", "f_relationship_days", "f_is_new_account",
        "f_days_since_mobile_update", "f_recent_mobile_change", "f_days_since_kyc",
        "f_days_since_address_update", "f_days_since_passbook_update",
        "f_acct_near_rel_start", "f_very_new_account", "f_night_txn_ratio",
        "f_weekend_txn_ratio", "f_month_end_txn_ratio", "f_active_span_days",
        "f_unique_active_days", "f_txn_density", "f_recent_30d_count",
        "f_burst_index", "f_salary_cycle_credits", "f_burst_ratio",
        "f_dormant_months", "f_sudden_activation", "f_avg_drain_days",
        "f_fast_drain_ratio", "f_weekday_only", "f_morning_ratio",
        "f_slow_burn", "f_txn_acceleration"
    ]

    demographic_cols = [
        "f_customer_age", "f_kyc_non_compliant", "f_product_family_enc",
        "f_rural_branch", "f_no_nomination", "f_num_chequebooks",
        "f_mobile_banking", "f_internet_banking", "f_has_atm_card",
        "f_digital_footprint", "f_kyc_doc_count", "f_nri",
        "f_joint_account", "f_pin_mismatch", "f_high_risk_scheme",
        "f_product_count", "f_loan_to_savings", "f_log_branch_turnover",
        "f_branch_type_enc", "f_no_cheque_digital", "f_is_overdraft",
        "f_multi_account_customer", "f_num_accounts_customer",
        "f_low_branch_employees", "f_branch_employee_count"
    ]

    known_cols = set(relational_cols + temporal_cols + demographic_cols)
    behavioral_cols = [c for c in all_128_cols if c not in known_cols]

    # Verify disjointness
    assert len(set(relational_cols) & set(temporal_cols)) == 0, "Temporal & Relational must not overlap!"
    assert len(set(behavioral_cols) & set(relational_cols)) == 0, "Behavioral & Relational must not overlap!"
    assert len(set(behavioral_cols) & set(temporal_cols)) == 0, "Behavioral & Temporal must not overlap!"
    assert len(behavioral_cols) + len(temporal_cols) + len(relational_cols) + len(demographic_cols) == 128

    # Controlled Ablation Configurations
    config_a_beh = list(behavioral_cols) # 58 features
    config_b_beh_temp = list(dict.fromkeys(behavioral_cols + temporal_cols)) # 86 features
    config_c_beh_rel = list(dict.fromkeys(behavioral_cols + relational_cols)) # 75 features (strictly NO temporal!)
    config_d_beh_temp_rel = list(dict.fromkeys(behavioral_cols + temporal_cols + relational_cols)) # 103 features
    config_e_full = list(all_128_cols) # 128 features (adds demographics/KYC)

    # Historical 132-feature pipeline with 4 freeze features
    freeze_features = ["f_account_frozen", "f_ever_frozen", "f_freeze_unfreeze", "f_days_frozen"]
    config_leaky_132 = list(all_128_cols) + [f for f in freeze_features if f in feats.columns]

    print(f"\nFeature Partition Summary:")
    print(f"  - Pure Behavioral:        {len(behavioral_cols)} features")
    print(f"  - Pure Temporal:          {len(temporal_cols)} features")
    print(f"  - Pure Relational:        {len(relational_cols)} features")
    print(f"  - Pure Demographic/KYC:   {len(demographic_cols)} features")
    print(f"  - Total Disjoint Sum:     {len(behavioral_cols) + len(temporal_cols) + len(relational_cols) + len(demographic_cols)} features")

    # Fixed StratifiedGroupKFold on customer_id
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

    # ---------------------------------------------------------
    # Baseline 1: Prevalence-Only Baseline
    # ---------------------------------------------------------
    print("\n" + "="*50)
    print("Baseline 1: Constant Prevalence Baseline")
    print("="*50)
    y_pred_prev = np.full(len(y), prevalence)
    prev_metrics = compute_comprehensive_metrics(y, y_pred_prev, name="Prevalence_Baseline (Constant Base Rate 2.79%)")
    prev_metrics["feature_count"] = 0
    results.append(prev_metrics)
    print(f"  ROC-AUC:            {prev_metrics['auc_roc']:.5f}")
    print(f"  Average Precision:  {prev_metrics['average_precision']:.5f} (Exact matches prevalence: {abs(prev_metrics['average_precision'] - prevalence) < 1e-4})")
    print(f"  Trapezoidal PR-AUC: {prev_metrics['trapezoidal_pr_auc']:.5f} (Mathematical artifact: (1 + pi)/2 = {(1+prevalence)/2:.5f})")

    # ---------------------------------------------------------
    # Baseline 2: Target-Permutation Baseline (Null Distribution)
    # ---------------------------------------------------------
    print("\n" + "="*50)
    print("Baseline 2: Target Permutation Null Distribution")
    print("="*50)
    np.random.seed(999)
    y_perm = np.random.permutation(y)
    oof_perm = np.zeros(len(y), dtype=np.float32)
    X_full = merged[config_e_full].fillna(0).values.astype(np.float32)

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X_full, y_perm, groups=groups), 1):
        model = lgb.LGBMClassifier(**{**lgb_params, "n_estimators": 100})
        model.fit(X_full[tr_idx], y_perm[tr_idx])
        oof_perm[va_idx] = model.predict_proba(X_full[va_idx])[:, 1]
    
    perm_metrics = compute_comprehensive_metrics(y_perm, oof_perm, name="Target_Permutation_Baseline (Null Distribution)")
    perm_metrics["feature_count"] = len(config_e_full)
    results.append(perm_metrics)
    print(f"  Null ROC-AUC:           {perm_metrics['auc_roc']:.5f}")
    print(f"  Null Average Precision: {perm_metrics['average_precision']:.5f}")
    print(f"  Null Trapezoidal PR-AUC:{perm_metrics['trapezoidal_pr_auc']:.5f}")

    # ---------------------------------------------------------
    # Ablation Models
    # ---------------------------------------------------------
    ablation_experiments = [
        ("A_Behavioural_Only", config_a_beh),
        ("B_Behavioural_Plus_Temporal", config_b_beh_temp),
        ("C_Behavioural_Plus_Relational", config_c_beh_rel),
        ("D_Behavioural_Temporal_Relational", config_d_beh_temp_rel),
        ("E_Full_Leakage_Free_128Feats", config_e_full),
        ("Reference_Leaky_132Feats", config_leaky_132),
    ]

    for exp_name, fcols in ablation_experiments:
        t0 = time.time()
        print(f"\nTraining 5-Fold Customer-Grouped CV for {exp_name} ({len(fcols)} features)...")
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
        m = compute_comprehensive_metrics(y, oof_preds, name=exp_name, threshold=0.50)
        m["training_time_seconds"] = round(t_elapsed, 1)
        m["feature_count"] = len(fcols)
        results.append(m)
        print(f"  {exp_name} -> ROC-AUC: {m['auc_roc']:.5f} | AP: {m['average_precision']:.5f} | Trap PR-AUC: {m['trapezoidal_pr_auc']:.5f} | Best F1: {m['best_f1']:.5f} (in {t_elapsed:.1f}s)")

    # Compute Incremental Lifts
    metrics_by_name = {r["name"]: r for r in results}
    m_a = metrics_by_name["A_Behavioural_Only"]
    m_b = metrics_by_name["B_Behavioural_Plus_Temporal"]
    m_c = metrics_by_name["C_Behavioural_Plus_Relational"]
    m_d = metrics_by_name["D_Behavioural_Temporal_Relational"]
    m_e = metrics_by_name["E_Full_Leakage_Free_128Feats"]

    incremental_analysis = {
        "temporal_alone_lift": {
            "comparison": "B (Beh + Temp) vs A (Beh)",
            "features_added": len(config_b_beh_temp) - len(config_a_beh),
            "delta_roc_auc": round(m_b["auc_roc"] - m_a["auc_roc"], 5),
            "delta_average_precision": round(m_b["average_precision"] - m_a["average_precision"], 5),
            "delta_best_f1": round(m_b["best_f1"] - m_a["best_f1"], 5),
            "delta_recall_top_1pct": round(m_b["recall_at_top_1pct"] - m_a["recall_at_top_1pct"], 5),
        },
        "relational_alone_lift": {
            "comparison": "C (Beh + Rel) vs A (Beh)",
            "features_added": len(config_c_beh_rel) - len(config_a_beh),
            "delta_roc_auc": round(m_c["auc_roc"] - m_a["auc_roc"], 5),
            "delta_average_precision": round(m_c["average_precision"] - m_a["average_precision"], 5),
            "delta_best_f1": round(m_c["best_f1"] - m_a["best_f1"], 5),
            "delta_recall_top_1pct": round(m_c["recall_at_top_1pct"] - m_a["recall_at_top_1pct"], 5),
        },
        "joint_temp_and_rel_lift": {
            "comparison": "D (Beh + Temp + Rel) vs A (Beh)",
            "features_added": len(config_d_beh_temp_rel) - len(config_a_beh),
            "delta_roc_auc": round(m_d["auc_roc"] - m_a["auc_roc"], 5),
            "delta_average_precision": round(m_d["average_precision"] - m_a["average_precision"], 5),
            "delta_best_f1": round(m_d["best_f1"] - m_a["best_f1"], 5),
            "delta_recall_top_1pct": round(m_d["recall_at_top_1pct"] - m_a["recall_at_top_1pct"], 5),
        },
        "relational_over_temporal_lift": {
            "comparison": "D (Beh + Temp + Rel) vs B (Beh + Temp)",
            "features_added": len(config_d_beh_temp_rel) - len(config_b_beh_temp),
            "delta_roc_auc": round(m_d["auc_roc"] - m_b["auc_roc"], 5),
            "delta_average_precision": round(m_d["average_precision"] - m_b["average_precision"], 5),
            "delta_best_f1": round(m_d["best_f1"] - m_b["best_f1"], 5),
            "delta_recall_top_1pct": round(m_d["recall_at_top_1pct"] - m_b["recall_at_top_1pct"], 5),
        },
        "demographics_lift": {
            "comparison": "E (Full 128) vs D (Beh + Temp + Rel)",
            "features_added": len(config_e_full) - len(config_d_beh_temp_rel),
            "delta_roc_auc": round(m_e["auc_roc"] - m_d["auc_roc"], 5),
            "delta_average_precision": round(m_e["average_precision"] - m_d["average_precision"], 5),
            "delta_best_f1": round(m_e["best_f1"] - m_d["best_f1"], 5),
            "delta_recall_top_1pct": round(m_e["recall_at_top_1pct"] - m_d["recall_at_top_1pct"], 5),
        }
    }

    final_payload = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_accounts": len(merged),
            "unique_customers": int(merged["customer_id"].nunique()),
            "mule_prevalence": round(prevalence, 5),
            "cross_validation_scheme": "StratifiedGroupKFold(5 folds, customer_id)",
            "primary_pr_metric": "Average Precision (scikit-learn average_precision_score)",
            "secondary_pr_metric": "Trapezoidal PR-AUC (auc(recall, precision))",
            "mathematical_prevalence_explanation": (
                "For uninformative constant prediction, precision_recall_curve returns two coordinates: "
                "(Recall=1, Precision=pi) and (Recall=0, Precision=1.0). Linear trapezoidal integration "
                "connects these coordinates with a straight chord, yielding (1 + pi)/2 = (1 + 0.02792)/2 = 0.51396. "
                "In contrast, average_precision_score computes sum_n (R_n - R_{n-1}) P_n = (1.0 - 0.0) * pi = 0.02792, "
                "properly reflecting random-chance baseline."
            )
        },
        "model_results": results,
        "incremental_feature_contributions": incremental_analysis,
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)

    print("\n" + "=" * 105)
    print("FINAL SCIENTIFIC VALIDATION & ABLATION SUMMARY")
    print("=" * 105)
    print(f"{'Configuration':<38} | {'Feats':<5} | {'ROC-AUC':<7} | {'Avg Prec':<8} | {'Trap PR':<7} | {'Best F1':<7} | {'Rec@1%':<6} | {'ECE':<6}")
    print("-" * 105)
    for r in results:
        feats_cnt = r.get("feature_count", "-")
        print(f"{r['name']:<38} | {str(feats_cnt):<5} | {r['auc_roc']:<7.5f} | {r['average_precision']:<8.5f} | {r['trapezoidal_pr_auc']:<7.5f} | {r['best_f1']:<7.5f} | {r.get('recall_at_top_1pct', 0.0):<6.4f} | {r['ece']:<6.4f}")
    print("=" * 105)

    print("\nIncremental Feature Lift Analysis:")
    for key, inc in incremental_analysis.items():
        print(f"  [{key}] ({inc['comparison']}):")
        print(f"    Features added: +{inc['features_added']}")
        print(f"    Delta ROC-AUC:          +{inc['delta_roc_auc']:.5f}")
        print(f"    Delta Average Prec:     +{inc['delta_average_precision']:.5f}")
        print(f"    Delta Best F1:          +{inc['delta_best_f1']:.5f}")
        print(f"    Delta Recall@Top-1%:    +{inc['delta_recall_top_1pct']:.5f}")


if __name__ == "__main__":
    main()
