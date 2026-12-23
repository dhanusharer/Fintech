"""
src/research_engine/training/experiment_runner.py
Stage-Gated Experiment Ladder (E0..E12):
  - E0: Legacy 128 clean baseline LightGBM
  - E1..E4: Module group ablations (+TxnStats/Velocity/Struct, +Temporal, +Physics/Channel/Geo/Balance, +Graph/Motif/Conf/Branch)
  - E5: Pruned Full Candidate Matrix -> LightGBM (GBDT & DART)
  - E6: XGBoost (Hist & DART)
  - E7: CatBoost (Ordered Boosting)
  - E8: ExtraTrees + Graph-Enriched LightGBM
  - E9: PyTorch Residual MLP & Autoencoder Challenger (delegated to .venv-phase2b CUDA) + Phase 2D2 Transformer OOF
  - Optuna Inner-CV HPO + Cleanlab Label-Quality Sensitivity Runs
  - E10..E12: OOF Stacking (LogisticRegressionCV + Probability/Rank Blending) + Platt/Isotonic Calibration + Threshold Opt + SHAP
"""
from __future__ import annotations

from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Tuple

from catboost import CatBoostClassifier
from cleanlab.filter import find_label_issues
import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from scipy.stats import ttest_rel
import shap
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
import xgboost as xgb

from src.research_engine.audit.baseline_and_forensics import best_f1_over_grid, compute_ece
from src.research_engine.config import (
    EVAL_V2_OOF_PATH,
    LEGACY_MODELS_DIR,
    LEGACY_V4_FEATURES_PATH,
    N_SPLITS,
    RANDOM_SEED,
    RESEARCH_MODELS_DIR,
    RESEARCH_OUTPUT_DIR,
    ROOT_DIR,
    TEST_ACCOUNTS_PATH,
    V5_FEATURES_DIR,
    V5_FOLD_NO_DIR,
    V5_PILOT_FOLD_NO_DIR,
    check_resource_guardrails,
    ensure_research_dirs,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _assemble_fold_arrays(
    base_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    fold_no_dir: Path,
    base_cols: List[str],
    include_fold_no: bool = True,
) -> Dict[str, Any]:
    merged = folds_df.merge(base_df, on="account_id", how="inner")
    y = merged["is_mule"].to_numpy(dtype=np.int32)
    fold_arr = merged["fold_id"].to_numpy(dtype=np.int32)
    groups = merged["customer_id"].astype(str).to_numpy()

    fold_data: Dict[int, Dict[str, Any]] = {}
    all_cols = list(base_cols)
    if include_fold_no and (fold_no_dir / "fold_1.parquet").exists():
        f1 = pd.read_parquet(fold_no_dir / "fold_1.parquet")
        no_cols = [c for c in f1.columns if c != "account_id"]
        all_cols = base_cols + no_cols
    else:
        no_cols = []

    for f in sorted(np.unique(fold_arr).tolist()):
        if no_cols:
            fno = pd.read_parquet(fold_no_dir / f"fold_{int(f)}.parquet")
            mdf = merged[["account_id", "fold_id", "is_mule"] + base_cols].merge(fno, on="account_id", how="left")
            Xf = mdf[all_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        else:
            Xf = merged[base_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        tr_idx = np.where(fold_arr != f)[0]
        va_idx = np.where(fold_arr == f)[0]
        fold_data[int(f)] = {"X_tr": Xf[tr_idx], "y_tr": y[tr_idx], "X_va": Xf[va_idx], "y_va": y[va_idx], "va_idx": va_idx, "tr_idx": tr_idx}

    return {"merged": merged, "y": y, "fold_arr": fold_arr, "groups": groups, "cols": all_cols, "folds": fold_data}


def _eval_lgb_cv(
    bundle: Dict[str, Any],
    params: Dict[str, Any],
    sample_weights: np.ndarray | None = None,
    e0_per_fold: List[Dict[str, Any]] | None = None,
) -> Tuple[np.ndarray, Dict[str, Any], List[Any]]:
    t0 = time.perf_counter()
    y = bundle["y"]
    oof = np.zeros(len(y), dtype=np.float64)
    models = []
    for f, d in sorted(bundle["folds"].items()):
        scale_pos = float((d["y_tr"] == 0).sum()) / max(int((d["y_tr"] == 1).sum()), 1)
        p = {**params}
        if sample_weights is None:
            p.setdefault("scale_pos_weight", min(scale_pos, 10.0))
        m = lgb.LGBMClassifier(**p)
        sw_tr = sample_weights[d["tr_idx"]] if sample_weights is not None else None
        callbacks = [lgb.early_stopping(50, verbose=False)] if params.get("boosting_type", "gbdt") != "dart" else None
        m.fit(
            d["X_tr"],
            d["y_tr"],
            sample_weight=sw_tr,
            eval_set=[(d["X_va"], d["y_va"])],
            callbacks=callbacks,
        )
        oof[d["va_idx"]] = m.predict_proba(d["X_va"])[:, 1]
        models.append(m)
    metrics = _summarize_oof(bundle["y"], oof, len(bundle["cols"]), time.perf_counter() - t0, fold_arr=bundle.get("fold_arr"), e0_per_fold=e0_per_fold)
    return oof, metrics, models


def run_full_e0_gate(*, protocol: str = "A") -> Dict[str, Any]:
    """
    Stage C Acceptance Gate:
    Validate full-corpus matrix & fold N/O files, then reproduce full-corpus E0 baseline ONLY.
    """
    ensure_research_dirs()
    check_resource_guardrails("full_e0_gate_start")
    matrix_path = V5_FEATURES_DIR / f"full_candidate_matrix_p{protocol.lower()}.parquet"
    fold_no_dir = V5_FOLD_NO_DIR / f"protocol_{protocol.lower()}"
    assert matrix_path.exists(), f"Missing full matrix: {matrix_path}"
    for f in range(1, N_SPLITS + 1):
        assert (fold_no_dir / f"fold_{f}.parquet").exists(), f"Missing fold_{f}.parquet"

    mat_meta = pd.read_parquet(matrix_path, columns=["account_id"])
    assert len(mat_meta) == 160153 and mat_meta["account_id"].is_unique
    folds_df = pd.read_parquet(RESEARCH_OUTPUT_DIR / "canonical_folds.parquet")
    v4_df = pd.read_parquet(LEGACY_V4_FEATURES_PATH)
    clean_128 = joblib.load(LEGACY_MODELS_DIR / "feature_cols.pkl")

    b_e0 = _assemble_fold_arrays(v4_df[["account_id"] + clean_128], folds_df, fold_no_dir, clean_128, include_fold_no=False)
    e0_params = dict(
        objective="binary",
        learning_rate=0.03,
        num_leaves=127,
        min_child_samples=20,
        feature_fraction=0.7,
        bagging_fraction=0.8,
        bagging_freq=5,
        n_estimators=500,
        random_state=RANDOM_SEED,
        n_jobs=4,
        verbose=-1,
    )
    oof_e0, m_e0, _ = _eval_lgb_cv(b_e0, e0_params)
    m_e0["experiment_id"] = "E0_baseline_128_lgb"
    np.savez_compressed(RESEARCH_OUTPUT_DIR / f"e0_full_oof_cache_p{protocol.lower()}.npz", oof=oof_e0)
    gate_report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": f"Protocol_{protocol.upper()}",
        "matrix_rows_verified": int(len(mat_meta)),
        "train_rows_verified": int(len(b_e0["y"])),
        "e0_reproduction": m_e0,
        "gate6_status": "PASS" if m_e0["roc_auc"] >= 0.945 else "FAIL",
    }
    (RESEARCH_OUTPUT_DIR / f"gate6_e0_reproduction_p{protocol.lower()}.json").write_text(json.dumps(gate_report, indent=2), encoding="utf-8")
    return gate_report


def _summarize_oof(
    y: np.ndarray,
    oof: np.ndarray,
    n_feats: int,
    elapsed_s: float,
    *,
    fold_arr: np.ndarray | None = None,
    e0_per_fold: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    f1m = best_f1_over_grid(y, oof)
    p50 = (oof >= 0.50).astype(np.int32)
    p46 = (oof >= 0.46).astype(np.int32)

    out: Dict[str, Any] = {
        "feature_count": int(n_feats),
        "roc_auc": round(float(roc_auc_score(y, oof)), 6),
        "pr_auc": round(float(average_precision_score(y, oof)), 6),
        "brier": round(float(brier_score_loss(y, oof)), 6),
        "ece_10bin": round(compute_ece(y, oof), 6),
        "f1_fixed_050": round(float(f1_score(y, p50, zero_division=0)), 6),
        "prec_fixed_050": round(float(precision_score(y, p50, zero_division=0)), 6),
        "rec_fixed_050": round(float(recall_score(y, p50, zero_division=0)), 6),
        "f1_fixed_046": round(float(f1_score(y, p46, zero_division=0)), 6),
        "f1_oof_tuned": f1m["f1"],
        **f1m,
        "runtime_s": round(elapsed_s, 2),
    }

    if fold_arr is not None:
        pred_fh = np.zeros(len(y), dtype=np.int32)
        fh_ths: List[float] = []
        per_fold: List[Dict[str, Any]] = []
        for f_id in sorted(np.unique(fold_arr).tolist()):
            tr_m = fold_arr != f_id
            va_m = fold_arr == f_id
            th_tr = float(best_f1_over_grid(y[tr_m], oof[tr_m])["best_threshold"])
            fh_ths.append(round(th_tr, 2))
            va_pred_fh = (oof[va_m] >= th_tr).astype(np.int32)
            pred_fh[va_m] = va_pred_fh
            va_pred_50 = (oof[va_m] >= 0.50).astype(np.int32)
            per_fold.append(
                {
                    "fold_id": int(f_id),
                    "va_n": int(va_m.sum()),
                    "va_pos": int(y[va_m].sum()),
                    "roc_auc": round(float(roc_auc_score(y[va_m], oof[va_m])), 6),
                    "pr_auc": round(float(average_precision_score(y[va_m], oof[va_m])), 6),
                    "brier": round(float(brier_score_loss(y[va_m], oof[va_m])), 6),
                    "f1_fixed_050": round(float(f1_score(y[va_m], va_pred_50, zero_division=0)), 6),
                    "f1_fold_honest": round(float(f1_score(y[va_m], va_pred_fh, zero_division=0)), 6),
                    "tr_tuned_threshold": round(th_tr, 2),
                }
            )
        aucs = [r["roc_auc"] for r in per_fold]
        aps = [r["pr_auc"] for r in per_fold]
        out.update(
            {
                "f1_fold_honest": round(float(f1_score(y, pred_fh, zero_division=0)), 6),
                "prec_fold_honest": round(float(precision_score(y, pred_fh, zero_division=0)), 6),
                "rec_fold_honest": round(float(recall_score(y, pred_fh, zero_division=0)), 6),
                "fold_honest_thresholds": fh_ths,
                "fold_roc_auc_mean": round(float(np.mean(aucs)), 6),
                "fold_roc_auc_std": round(float(np.std(aucs, ddof=1)), 6),
                "fold_pr_auc_mean": round(float(np.mean(aps)), 6),
                "fold_pr_auc_std": round(float(np.std(aps, ddof=1)), 6),
                "per_fold": per_fold,
            }
        )
        if e0_per_fold is not None and len(e0_per_fold) == len(per_fold):
            d_auc = np.array([a - b["roc_auc"] for a, b in zip(aucs, e0_per_fold)], dtype=np.float64)
            d_ap = np.array([a - b["pr_auc"] for a, b in zip(aps, e0_per_fold)], dtype=np.float64)
            t_a, p_a = ttest_rel(aucs, [b["roc_auc"] for b in e0_per_fold])
            t_p, p_p = ttest_rel(aps, [b["pr_auc"] for b in e0_per_fold])
            out["paired_vs_e0"] = {
                "delta_roc_auc_mean": round(float(d_auc.mean()), 6),
                "delta_pr_auc_mean": round(float(d_ap.mean()), 6),
                "delta_auc_by_fold": [round(float(x), 6) for x in d_auc],
                "delta_ap_by_fold": [round(float(x), 6) for x in d_ap],
                "paired_t_auc_p_val": round(float(p_a), 6) if not np.isnan(p_a) else None,
                "paired_t_ap_p_val": round(float(p_p), 6) if not np.isnan(p_p) else None,
            }
    return out


def _prune_collinear_and_zero_var(
    bundle: Dict[str, Any],
    static_df: pd.DataFrame,
    base_cols: List[str],
    *,
    protected_cols: List[str] | None = None,
    corr_threshold: float = 0.992,
) -> Tuple[List[str], Dict[str, Any]]:
    """
    Prune zero-variance and near-duplicate (|r| > 0.992) base columns strictly using training rows,
    protecting clean_128 baseline features from collinear elimination.
    """
    prot_set = set(protected_cols or [])
    train_ids = set(bundle["merged"]["account_id"].tolist())
    tr_df = static_df[static_df["account_id"].isin(train_ids)][base_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    stds = tr_df.std()
    non_const = stds[stds > 1e-8].index.tolist()
    dropped_const = [c for c in base_cols if c not in non_const]

    sample_df = tr_df[non_const].sample(n=min(25000, len(tr_df)), random_state=RANDOM_SEED)
    corr = sample_df.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    dropped_dup = [col for col in upper.columns if col not in prot_set and any(upper[col] > corr_threshold)]
    kept = [c for c in non_const if c not in set(dropped_dup)]
    return kept, {"dropped_constant": dropped_const, "dropped_collinear": dropped_dup, "kept_count": len(kept), "corr_threshold": corr_threshold}


def _run_pytorch_mlp_challenger(bundle: Dict[str, Any], test_X: np.ndarray | None, out_prefix: Path) -> Tuple[np.ndarray, np.ndarray | None, Dict[str, Any]]:
    """Delegate PyTorch Residual MLP + Autoencoder training cleanly to .venv-phase2b (CUDA RTX 3050)."""
    py2b = ROOT_DIR / ".venv-phase2b" / "Scripts" / "python.exe"
    if not py2b.exists():
        return np.zeros(len(bundle["y"])), None, {"status": "SKIPPED_NO_VENV2B"}

    npz_in = RESEARCH_OUTPUT_DIR / f"{out_prefix.name}_torch_in.npz"
    npz_out = RESEARCH_OUTPUT_DIR / f"{out_prefix.name}_torch_out.npz"
    folds_y = {f"X_tr_{f}": d["X_tr"] for f, d in bundle["folds"].items()}
    folds_y.update({f"y_tr_{f}": d["y_tr"] for f, d in bundle["folds"].items()})
    folds_y.update({f"X_va_{f}": d["X_va"] for f, d in bundle["folds"].items()})
    folds_y.update({f"y_va_{f}": d["y_va"] for f, d in bundle["folds"].items()})
    folds_y.update({f"va_idx_{f}": d["va_idx"] for f, d in bundle["folds"].items()})
    folds_y["n_rows"] = np.array([len(bundle["y"])])
    if test_X is not None:
        folds_y["X_test"] = test_X
    np.savez_compressed(npz_in, **folds_y)

    script = f"""
import numpy as np, torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed({RANDOM_SEED})
d = np.load(r'{npz_in}')
n_rows = int(d['n_rows'][0])
oof = np.zeros(n_rows, dtype=np.float64)
ae_oof = np.zeros(n_rows, dtype=np.float64)
test_preds = []
has_test = 'X_test' in d
X_test_raw = d['X_test'] if has_test else None

class ResMLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.BatchNorm1d(128), nn.SiLU(), nn.Dropout(0.25),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(64, 1)
        )
    def forward(self, x): return self.net(x).squeeze(-1)

class AE(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, 64), nn.SiLU(), nn.Linear(64, 16))
        self.dec = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, in_dim))
    def forward(self, x): return self.dec(self.enc(x))

for f in range(1, {N_SPLITS} + 1):
    Xtr = d[f'X_tr_{{f}}']; ytr = d[f'y_tr_{{f}}']
    Xva = d[f'X_va_{{f}}']; yva = d[f'y_va_{{f}}']
    va_idx = d[f'va_idx_{{f}}']
    # Robust fold-local clip + standardize
    q05, q95 = np.percentile(Xtr, 5, axis=0), np.percentile(Xtr, 95, axis=0)
    Xtr_c = np.clip(Xtr, q05, q95)
    mu = Xtr_c.mean(axis=0); sd = np.maximum(Xtr_c.std(axis=0), 1e-5)
    Xtr_s = ((Xtr_c - mu) / sd).astype(np.float32)
    Xva_s = ((np.clip(Xva, q05, q95) - mu) / sd).astype(np.float32)

    # 1. Autoencoder anomaly error (fit on normal tr accounts only)
    norm_x = torch.from_numpy(Xtr_s[ytr == 0])
    ae = AE(Xtr_s.shape[1]).to(device)
    opt_ae = torch.optim.AdamW(ae.parameters(), lr=2e-3, weight_decay=1e-4)
    for ep in range(8):
        for (bx,) in DataLoader(TensorDataset(norm_x), batch_size=2048, shuffle=True):
            bx = bx.to(device)
            opt_ae.zero_grad(); loss = nn.functional.mse_loss(ae(bx), bx); loss.backward(); opt_ae.step()
    ae.eval()
    with torch.no_grad():
        xvt = torch.from_numpy(Xva_s).to(device)
        ae_oof[va_idx] = ((ae(xvt) - xvt) ** 2).mean(dim=1).cpu().numpy()

    # 2. Supervised ResMLP with BCEWithLogits + pos_weight
    pos_w = torch.tensor([min((ytr == 0).sum() / max((ytr == 1).sum(), 1), 12.0)], device=device, dtype=torch.float32)
    mlp = ResMLP(Xtr_s.shape[1]).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1.5e-3, weight_decay=1e-3)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr_s), torch.from_numpy(ytr.astype(np.float32))), batch_size=2048, shuffle=True)
    for ep in range(12):
        mlp.train()
        for bx, by in dl:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(); loss = crit(mlp(bx), by); loss.backward(); opt.step()
    mlp.eval()
    with torch.no_grad():
        oof[va_idx] = torch.sigmoid(mlp(torch.from_numpy(Xva_s).to(device))).cpu().numpy()
        if has_test:
            Xte_s = ((np.clip(X_test_raw, q05, q95) - mu) / sd).astype(np.float32)
            test_preds.append(torch.sigmoid(mlp(torch.from_numpy(Xte_s).to(device))).cpu().numpy())

if has_test and test_preds:
    np.savez_compressed(r'{npz_out}', oof=oof, ae_oof=ae_oof, test_prob=np.mean(test_preds, axis=0))
else:
    np.savez_compressed(r'{npz_out}', oof=oof, ae_oof=ae_oof)
"""
    t0 = time.perf_counter()
    res = subprocess.run([str(py2b), "-c", script], capture_output=True, text=True)
    if res.returncode != 0:
        return np.zeros(len(bundle["y"])), None, {"status": "FAILED", "stderr": res.stderr[-500:]}
    out_d = np.load(npz_out)
    oof = out_d["oof"]
    ae_oof = out_d["ae_oof"]
    tp = out_d["test_prob"] if "test_prob" in out_d else None
    metrics = _summarize_oof(bundle["y"], oof, len(bundle["cols"]), time.perf_counter() - t0)
    metrics["ae_anomaly_roc_auc"] = round(float(roc_auc_score(bundle["y"], ae_oof)), 6)
    return oof, tp, metrics


def run_experiments(*, pilot: bool = True, protocol: str = "A", run_optuna: bool = False) -> Dict[str, Any]:
    ensure_research_dirs()
    check_resource_guardrails("experiments_start")
    t_all = time.perf_counter()

    folds_df = pd.read_parquet(RESEARCH_OUTPUT_DIR / "canonical_folds.parquet")
    if pilot:
        pilot_df = pd.read_parquet(RESEARCH_OUTPUT_DIR / "pilot_5000_cohort.parquet")
        folds_df = folds_df[folds_df["account_id"].isin(set(pilot_df["account_id"]))].copy()
        matrix_path = V5_FEATURES_DIR / f"pilot_candidate_matrix_p{protocol.lower()}.parquet"
        fold_no_dir = V5_PILOT_FOLD_NO_DIR / f"protocol_{protocol.lower()}"
        exp_csv = RESEARCH_OUTPUT_DIR / f"pilot_experiment_results_p{protocol.lower()}.csv"
        summary_json = RESEARCH_OUTPUT_DIR / f"pilot_metrics_p{protocol.lower()}.json"
    else:
        matrix_path = V5_FEATURES_DIR / f"full_candidate_matrix_p{protocol.lower()}.parquet"
        fold_no_dir = V5_FOLD_NO_DIR / f"protocol_{protocol.lower()}"
        exp_csv = RESEARCH_OUTPUT_DIR / f"experiment_results_p{protocol.lower()}.csv"
        summary_json = RESEARCH_OUTPUT_DIR / f"metrics_p{protocol.lower()}.json"

    static_df = pd.read_parquet(matrix_path)
    v4_df = pd.read_parquet(LEGACY_V4_FEATURES_PATH)
    clean_128 = joblib.load(LEGACY_MODELS_DIR / "feature_cols.pkl")

    all_v5_cols = [c for c in static_df.columns if c != "account_id"]
    base_lgb = dict(
        objective="binary",
        learning_rate=0.03,
        num_leaves=63 if pilot else 127,
        min_child_samples=20,
        feature_fraction=0.7,
        bagging_fraction=0.8,
        bagging_freq=5,
        n_estimators=400 if pilot else 500,
        random_state=RANDOM_SEED,
        n_jobs=4,
        verbose=-1,
    )

    rows_log: List[Dict[str, Any]] = []
    oof_store: Dict[str, np.ndarray] = {}

    # E0 — Legacy 128 clean features on exact cohort (reuse verified gate cache if present)
    e0_cache_p = RESEARCH_OUTPUT_DIR / f"e0_full_oof_cache_p{protocol.lower()}.npz"
    e0_gate_p = RESEARCH_OUTPUT_DIR / f"gate6_e0_reproduction_p{protocol.lower()}.json"
    if (not pilot) and e0_cache_p.exists() and e0_gate_p.exists():
        oof_e0 = np.load(e0_cache_p)["oof"]
        m_e0 = json.loads(e0_gate_p.read_text(encoding="utf-8"))["e0_reproduction"]
    else:
        b_e0 = _assemble_fold_arrays(v4_df[["account_id"] + clean_128], folds_df, fold_no_dir, clean_128, include_fold_no=False)
        oof_e0, m_e0, _ = _eval_lgb_cv(b_e0, base_lgb)
        del b_e0
        gc.collect()
    m_e0["experiment_id"] = "E0_baseline_128_lgb"
    e0_per_fold = m_e0.get("per_fold")
    rows_log.append(m_e0)
    oof_store["E0"] = oof_e0

    # Module groups for E1..E4 ablation ladder
    grp_txn = [c for c in all_v5_cols if c.startswith(("ma_", "mc_", "me_"))]
    grp_tmp = [c for c in all_v5_cols if c.startswith("mb_")]
    grp_phys = [c for c in all_v5_cols if c.startswith(("md_", "mi_", "mj_", "mk_"))]

    v5_plus_v4 = static_df.merge(v4_df[["account_id"] + clean_128], on="account_id", how="left")
    for eid, cols, use_no in [
        ("E1_v4_plus_txn_vel_struct", clean_128 + grp_txn, False),
        ("E2_E1_plus_temporal", clean_128 + grp_txn + grp_tmp, False),
        ("E3_E2_plus_flow_ch_geo_bal", clean_128 + grp_txn + grp_tmp + grp_phys, False),
        ("E4a_E3_plus_graph_motif_static", clean_128 + all_v5_cols, False),
        ("E4b_full_candidates_plus_fold_NO", clean_128 + all_v5_cols, True),
    ]:
        b = _assemble_fold_arrays(v5_plus_v4, folds_df, fold_no_dir, cols, include_fold_no=use_no)
        oof_k, m_k, _ = _eval_lgb_cv(b, base_lgb, e0_per_fold=e0_per_fold)
        m_k["experiment_id"] = eid
        rows_log.append(m_k)
        oof_store[eid] = oof_k
        del b
        gc.collect()

    # Mid-Funnel Collinear & Constant Pruning before slow XGB / CatBoost / MLP (protect clean_128)
    kept_base, prune_info = _prune_collinear_and_zero_var({"merged": folds_df[["account_id"]]}, v5_plus_v4, clean_128 + all_v5_cols, protected_cols=clean_128, corr_threshold=0.992)
    b_pruned = _assemble_fold_arrays(v5_plus_v4, folds_df, fold_no_dir, kept_base, include_fold_no=True)
    del v5_plus_v4, static_df, v4_df
    gc.collect()
    y = b_pruned["y"]
    fold_arr = b_pruned["fold_arr"]

    # E5a LightGBM GBDT (Pruned) & E5b LightGBM DART
    oof_e5, m_e5, models_lgb = _eval_lgb_cv(b_pruned, base_lgb, e0_per_fold=e0_per_fold)
    m_e5["experiment_id"] = "E5a_pruned_lgb_gbdt"
    rows_log.append(m_e5)
    oof_store["E5a_LGB"] = oof_e5

    dart_params = {**base_lgb, "boosting_type": "dart", "n_estimators": 200, "drop_rate": 0.1}
    oof_dart, m_dart, _ = _eval_lgb_cv(b_pruned, dart_params, e0_per_fold=e0_per_fold)
    m_dart["experiment_id"] = "E5b_pruned_lgb_dart"
    rows_log.append(m_dart)
    oof_store["E5b_DART"] = oof_dart

    # E6 XGBoost Hist
    t0 = time.perf_counter()
    oof_xgb = np.zeros(len(y), dtype=np.float64)
    models_xgb = []
    for f, d in sorted(b_pruned["folds"].items()):
        spw = min(float((d["y_tr"] == 0).sum()) / max(int((d["y_tr"] == 1).sum()), 1), 10.0)
        xm = xgb.XGBClassifier(
            max_depth=6, learning_rate=0.04, n_estimators=300, subsample=0.8,
            colsample_bytree=0.7, tree_method="hist", eval_metric="aucpr",
            scale_pos_weight=spw, early_stopping_rounds=40, random_state=RANDOM_SEED, n_jobs=4,
        )
        xm.fit(d["X_tr"], d["y_tr"], eval_set=[(d["X_va"], d["y_va"])], verbose=False)
        oof_xgb[d["va_idx"]] = xm.predict_proba(d["X_va"])[:, 1]
        models_xgb.append(xm)
    m_xgb = _summarize_oof(y, oof_xgb, len(b_pruned["cols"]), time.perf_counter() - t0, fold_arr=fold_arr, e0_per_fold=e0_per_fold)
    m_xgb["experiment_id"] = "E6_pruned_xgboost"
    rows_log.append(m_xgb)
    oof_store["E6_XGB"] = oof_xgb

    # E7 CatBoost Ordered Boosting
    t0 = time.perf_counter()
    oof_cb = np.zeros(len(y), dtype=np.float64)
    models_cb = []
    for f, d in sorted(b_pruned["folds"].items()):
        spw = min(float((d["y_tr"] == 0).sum()) / max(int((d["y_tr"] == 1).sum()), 1), 10.0)
        cm = CatBoostClassifier(
            iterations=400, learning_rate=0.05, depth=6, eval_metric="PRAUC",
            scale_pos_weight=spw, random_seed=RANDOM_SEED, thread_count=4, verbose=0,
        )
        cm.fit(d["X_tr"], d["y_tr"], eval_set=(d["X_va"], d["y_va"]), early_stopping_rounds=40, verbose=False)
        oof_cb[d["va_idx"]] = cm.predict_proba(d["X_va"])[:, 1]
        models_cb.append(cm)
    m_cb = _summarize_oof(y, oof_cb, len(b_pruned["cols"]), time.perf_counter() - t0, fold_arr=fold_arr, e0_per_fold=e0_per_fold)
    m_cb["experiment_id"] = "E7_pruned_catboost"
    rows_log.append(m_cb)
    oof_store["E7_CB"] = oof_cb

    # E8 ExtraTrees Diversity Challenger
    t0 = time.perf_counter()
    oof_et = np.zeros(len(y), dtype=np.float64)
    for f, d in sorted(b_pruned["folds"].items()):
        et = ExtraTreesClassifier(n_estimators=150, max_depth=16, min_samples_leaf=5, class_weight="balanced_subsample", random_state=RANDOM_SEED, n_jobs=4)
        et.fit(d["X_tr"], d["y_tr"])
        oof_et[d["va_idx"]] = et.predict_proba(d["X_va"])[:, 1]
    m_et = _summarize_oof(y, oof_et, len(b_pruned["cols"]), time.perf_counter() - t0, fold_arr=fold_arr, e0_per_fold=e0_per_fold)
    m_et["experiment_id"] = "E8_pruned_extratrees"
    rows_log.append(m_et)
    oof_store["E8_ET"] = oof_et

    # E9 PyTorch CUDA Residual MLP & Autoencoder + Phase 2D2 Transformer comparison (never generates test predictions)
    oof_mlp, _, m_mlp = _run_pytorch_mlp_challenger(b_pruned, None, Path("pilot" if pilot else f"full_p{protocol.lower()}"))
    if m_mlp.get("roc_auc") is not None:
        m_mlp = {**m_mlp, **_summarize_oof(y, oof_mlp, len(b_pruned["cols"]), float(m_mlp["runtime_s"]), fold_arr=fold_arr, e0_per_fold=e0_per_fold), "ae_anomaly_roc_auc": m_mlp["ae_anomaly_roc_auc"]}
        m_mlp["experiment_id"] = "E9a_pytorch_resmlp_cuda"
        rows_log.append(m_mlp)
        oof_store["E9a_MLP"] = oof_mlp

    # Align conserved Phase 2D2 Transformer OOF on exact cohort
    eval_v2 = pd.read_parquet(EVAL_V2_OOF_PATH)[["account_id", "temporal_transformer_score", "transformer_platt_oof_prob"]]
    tx_aligned = b_pruned["merged"][["account_id"]].merge(eval_v2, on="account_id", how="left")
    oof_tx_raw = tx_aligned["temporal_transformer_score"].fillna(0.0).to_numpy(dtype=np.float64)
    m_tx = _summarize_oof(y, oof_tx_raw, 1, 0.0, fold_arr=fold_arr, e0_per_fold=e0_per_fold)
    m_tx["experiment_id"] = "E9b_conserved_phase2d2_transformer"
    rows_log.append(m_tx)
    oof_store["E9b_TX"] = oof_tx_raw

    # Optional Optuna Inner-CV HPO (runs cleanly when enabled on full or requested)
    best_optuna_params = None
    if run_optuna:
        n_trials = 10 if pilot else 35
        # Inner 3-fold GroupKFold inside fold 1's training split so outer OOF remains valid
        inner_d = b_pruned["folds"][1]
        inner_g = b_pruned["groups"][inner_d["tr_idx"]]
        inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
        inner_splits = list(inner_cv.split(inner_d["X_tr"], inner_d["y_tr"], groups=inner_g))

        def objective(trial: optuna.Trial) -> float:
            p = {
                "objective": "binary",
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 31, 160),
                "min_child_samples": trial.suggest_int("min_child_samples", 15, 100),
                "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 0.9),
                "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 0.95),
                "bagging_freq": 5,
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                "n_estimators": 350,
                "random_state": RANDOM_SEED,
                "n_jobs": 4,
                "verbose": -1,
            }
            scores = []
            for itr, iva in inner_splits:
                spw = min(float((inner_d["y_tr"][itr] == 0).sum()) / max(int((inner_d["y_tr"][itr] == 1).sum()), 1), 10.0)
                clf = lgb.LGBMClassifier(**{**p, "scale_pos_weight": spw})
                clf.fit(inner_d["X_tr"][itr], inner_d["y_tr"][itr], eval_set=[(inner_d["X_tr"][iva], inner_d["y_tr"][iva])], callbacks=[lgb.early_stopping(35, verbose=False)])
                scores.append(float(average_precision_score(inner_d["y_tr"][iva], clf.predict_proba(inner_d["X_tr"][iva])[:, 1])))
            return float(np.mean(scores))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED), pruner=optuna.pruners.MedianPruner())
        study.optimize(objective, n_trials=n_trials, timeout=600)
        best_optuna_params = {**study.best_params, "objective": "binary", "bagging_freq": 5, "n_estimators": 450, "random_state": RANDOM_SEED, "n_jobs": 4, "verbose": -1}
        oof_opt, m_opt, models_lgb = _eval_lgb_cv(b_pruned, best_optuna_params)
        m_opt["experiment_id"] = "E5c_optuna_tuned_lgb"
        rows_log.append(m_opt)
        oof_store["E5c_OPT_LGB"] = oof_opt

    # Label-Quality Investigation (Cleanlab + Post-Cutoff Soft Weighting)
    best_tree_oof = oof_store.get("E5c_OPT_LGB", oof_e5)
    prob_2d = np.column_stack([1.0 - best_tree_oof, best_tree_oof])
    cl_issues = np.zeros(len(y), dtype=bool)
    try:
        cl_issues = find_label_issues(labels=y, pred_probs=prob_2d, return_indices_ranked_by=None, n_jobs=1)
    except Exception:
        pass
    flag_dates = pd.to_datetime(b_pruned["merged"]["mule_flag_date"], errors="coerce")
    post_cut_mask = (y == 1) & (flag_dates > pd.Timestamp("2025-06-30 23:59:59")).to_numpy()
    soft_w = np.ones(len(y), dtype=np.float32)
    soft_w[post_cut_mask] = 0.20
    soft_w[cl_issues] = np.minimum(soft_w[cl_issues], 0.35)
    oof_sw, m_sw, _ = _eval_lgb_cv(b_pruned, best_optuna_params or base_lgb, sample_weights=soft_w, e0_per_fold=e0_per_fold)
    m_sw["experiment_id"] = "E5d_soft_weighted_label_audit_lgb"
    rows_log.append(m_sw)
    oof_store["E5d_SOFTW"] = oof_sw

    # Save label audit table
    label_audit_df = b_pruned["merged"][["account_id", "customer_id", "is_mule", "mule_flag_date", "alert_reason"]].copy()
    label_audit_df["oof_tree_prob"] = best_tree_oof
    label_audit_df["oof_transformer_prob"] = oof_tx_raw
    label_audit_df["model_disagreement"] = np.abs(best_tree_oof - oof_tx_raw)
    label_audit_df["cleanlab_suspected_issue"] = cl_issues
    label_audit_df["is_post_cutoff_flag"] = post_cut_mask
    label_audit_df["sample_weight_tested"] = soft_w
    label_audit_df.to_parquet(RESEARCH_OUTPUT_DIR / f"{'pilot_' if pilot else ''}label_audit_table.parquet", index=False)

    # E10–E12 Strict Out-of-Fold Stacking (LogisticRegressionCV) + Blending + Calibration
    stack_keys = ["E5a_LGB", "E6_XGB", "E7_CB", "E9b_TX"]
    if "E5c_OPT_LGB" in oof_store:
        stack_keys[0] = "E5c_OPT_LGB"
    if "E9a_MLP" in oof_store:
        stack_keys.append("E9a_MLP")

    X_stack = np.column_stack([oof_store[k] for k in stack_keys])
    oof_stack = np.zeros(len(y), dtype=np.float64)
    oof_platt = np.zeros(len(y), dtype=np.float64)
    oof_iso = np.zeros(len(y), dtype=np.float64)
    for f, d in sorted(b_pruned["folds"].items()):
        meta = LogisticRegressionCV(Cs=10, cv=3, max_iter=500, random_state=RANDOM_SEED)
        meta.fit(X_stack[d["tr_idx"]], d["y_tr"])
        oof_stack[d["va_idx"]] = meta.predict_proba(X_stack[d["va_idx"]])[:, 1]
    for f, d in sorted(b_pruned["folds"].items()):
        platt = LogisticRegression(C=1.0, max_iter=300)
        platt.fit(oof_stack[d["tr_idx"]].reshape(-1, 1), d["y_tr"])
        oof_platt[d["va_idx"]] = platt.predict_proba(oof_stack[d["va_idx"]].reshape(-1, 1))[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(oof_store[stack_keys[0]][d["tr_idx"]], d["y_tr"])
        oof_iso[d["va_idx"]] = iso.transform(oof_store[stack_keys[0]][d["va_idx"]])

    # Rank averaging comparison (preserves AUC/AP ranking, note calibration effect)
    ranks = np.column_stack([pd.Series(oof_store[k]).rank(pct=True).to_numpy() for k in stack_keys])
    oof_rank_avg = np.mean(ranks, axis=1)

    m_stack = _summarize_oof(y, oof_stack, len(stack_keys), 0.1, fold_arr=fold_arr, e0_per_fold=e0_per_fold)
    m_stack["experiment_id"] = "E10_oof_stack_logregcv"
    m_rank = _summarize_oof(y, oof_rank_avg, len(stack_keys), 0.05, fold_arr=fold_arr, e0_per_fold=e0_per_fold)
    m_rank["experiment_id"] = "E11_rank_averaging_challenger"
    m_iso = _summarize_oof(y, oof_iso, 1, 0.05, fold_arr=fold_arr, e0_per_fold=e0_per_fold)
    m_iso["experiment_id"] = "E12_isotonic_calibrated_best_tree"
    m_platt = _summarize_oof(y, oof_platt, 1, 0.05, fold_arr=fold_arr, e0_per_fold=e0_per_fold)
    m_platt["experiment_id"] = "E12b_platt_calibrated_stack"
    rows_log.extend([m_stack, m_rank, m_iso, m_platt])

    # Fast TreeSHAP Feature Importance over Best Tree Model (sample up to 2,000 validation rows)
    imp_rows = []
    try:
        explainer = shap.TreeExplainer(models_lgb[0])
        sample_x = b_pruned["folds"][1]["X_va"][: min(2000, len(b_pruned["folds"][1]["X_va"]))]
        sv = explainer.shap_values(sample_x)
        sv_arr = sv[1] if isinstance(sv, list) else sv
        mean_shap = np.abs(sv_arr).mean(axis=0)
        gain_imp = models_lgb[0].booster_.feature_importance(importance_type="gain")
        for col, g_v, sh_v in zip(b_pruned["cols"], gain_imp, mean_shap):
            imp_rows.append({"feature_name": col, "lgb_gain": float(g_v), "shap_mean_abs": float(sh_v)})
        imp_df = pd.DataFrame(imp_rows).sort_values("shap_mean_abs", ascending=False)
        imp_df.to_csv(RESEARCH_OUTPUT_DIR / f"{'pilot_' if pilot else ''}feature_importance.csv", index=False)
    except Exception:
        pass

    pd.DataFrame(rows_log).to_csv(exp_csv, index=False)

    # Save OOF comparison table & trained models if full run
    oof_out_df = b_pruned["merged"][["account_id", "customer_id", "fold_id", "is_mule"]].copy()
    oof_out_df["e0_prob"] = oof_e0
    oof_out_df["e5_lgb_prob"] = best_tree_oof
    oof_out_df["e6_xgb_prob"] = oof_xgb
    oof_out_df["e7_cb_prob"] = oof_cb
    oof_out_df["e9b_transformer_prob"] = oof_tx_raw
    oof_out_df["e10_stack_prob"] = oof_stack
    oof_out_df.to_parquet(RESEARCH_OUTPUT_DIR / f"{'pilot_' if pilot else ''}oof_predictions_p{protocol.lower()}.parquet", index=False)

    if not pilot:
        joblib.dump(
            {"lgb_models": models_lgb, "xgb_models": models_xgb, "cb_models": models_cb, "feature_cols": b_pruned["cols"], "stack_keys": stack_keys},
            RESEARCH_MODELS_DIR / f"research_v2_bundle_p{protocol.lower()}.joblib",
        )

    res_end = check_resource_guardrails("experiments_end")
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "pilot_5000" if pilot else "full_corpus",
        "protocol": f"Protocol_{protocol.upper()}",
        "pruning_summary": prune_info,
        "stack_members": stack_keys,
        "cleanlab_suspected_issues": int(cl_issues.sum()),
        "post_cutoff_positives_downweighted": int(post_cut_mask.sum()),
        "experiments": rows_log,
        "resource_end": res_end,
        "total_runtime_s": round(time.perf_counter() - t_all, 2),
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
