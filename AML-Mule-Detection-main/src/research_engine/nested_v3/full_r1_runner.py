"""
src/research_engine/nested_v3/full_r1_runner.py
R1: Full-Corpus Strictly Nested Protocol A Validation across all 96,091 training accounts (2.7921% prevalence).

Guarantees:
  - Reuses validated full_candidate_matrix_pa.parquet static/txn features (zero 397M-row rebuild).
  - Outer folds: 5 canonical customer-grouped StratifiedGroupKFold folds (untouched until inference).
  - Inner stacking CV: StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42) (fixes GroupKFold imbalance).
  - Resumable per-outer-fold atomic checkpoints under output/research_v3_nested/full_protocol_a/checkpoints/.
  - Bounded RAM via single-fold processing + CUDA batched ResMLP + gc.collect() + 8 GiB disk abort circuit breaker.
  - Zero Optuna, zero Protocol B, zero test predictions, zero post-cutoff label weights, zero E11 deployment mixing.
"""
from __future__ import annotations

from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Tuple

from cleanlab.filter import find_label_issues
import duckdb
import joblib
import numpy as np
import pandas as pd
import psutil
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from src.research_engine.audit.baseline_and_forensics import best_f1_over_grid, compute_ece
from src.research_engine.config import (
    DUCKDB_MEMORY_LIMIT,
    DUCKDB_THREADS,
    DUCKDB_TMP_DIR,
    TEST_ACCOUNTS_PATH,
    check_resource_guardrails,
)
from src.research_engine.nested_v3.base_estimators import (
    fit_predict_cb_nested,
    fit_predict_et_nested,
    fit_predict_lgb_nested,
    fit_predict_xgb_nested,
)
from src.research_engine.nested_v3.config_v3 import (
    ACCOUNTS_ADD_PATH,
    ACCOUNTS_PATH,
    EVAL_V2_OOF_PATH,
    GRAPH_V1_DIR,
    LEGACY_MODELS_DIR,
    LEGACY_V4_FEATURES_PATH,
    N_SPLITS,
    RANDOM_SEED,
    RESEARCH_OUTPUT_DIR,
    ROOT_DIR,
    V3_OUTPUT_DIR,
    V5_FEATURES_DIR,
)
from src.research_engine.nested_v3.fold_ops import (
    _safe_inner_group_splits,
    build_fold_no_split,
    fold_strict_prune,
)

R1_OUT_DIR = V3_OUTPUT_DIR / "full_protocol_a"
R1_CKPT_DIR = R1_OUT_DIR / "checkpoints"
R1_MOD_DIR = ROOT_DIR / "models" / "research_v3_nested" / "full_protocol_a"
R1_REP_DIR = ROOT_DIR / "reports" / "remediation_r1"


def _to_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5))


def _fit_predict_mlp_batch_cuda(
    splits_payload: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    tmp_prefix: Path,
) -> Dict[str, np.ndarray]:
    """
    Execute fixed-epoch CUDA ResMLP across `(tag, X_tr, y_tr, X_va)` splits in one bounded subprocess,
    fitting q05/q95 & normalization strictly inside each split's X_tr (zero val/test leakage).
    """
    py2b = ROOT_DIR / ".venv-phase2b" / "Scripts" / "python.exe"
    assert py2b.exists(), f".venv-phase2b missing at {py2b}"
    in_npz = tmp_prefix.with_suffix(".in.npz")
    out_npz = tmp_prefix.with_suffix(".out.npz")

    save_dict: Dict[str, Any] = {}
    tags = []
    for tag, xtr, ytr, xva in splits_payload:
        tags.append(tag)
        save_dict[f"{tag}__X_tr"] = xtr.astype(np.float32)
        save_dict[f"{tag}__y_tr"] = ytr.astype(np.int32)
        save_dict[f"{tag}__X_va"] = xva.astype(np.float32)
    np.savez(in_npz, **save_dict)

    tags_repr = repr(tags)
    script = f"""
import numpy as np, torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
d = np.load(r'{in_npz}')
res = {{}}
class ResMLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.BatchNorm1d(128), nn.SiLU(), nn.Dropout(0.25),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(64, 1)
        )
    def forward(self, x): return self.net(x).squeeze(-1)

for tag in {tags_repr}:
    torch.manual_seed({RANDOM_SEED})
    Xtr = d[f'{{tag}}__X_tr']; ytr = d[f'{{tag}}__y_tr']; Xva = d[f'{{tag}}__X_va']
    q05, q95 = np.percentile(Xtr, 5, axis=0), np.percentile(Xtr, 95, axis=0)
    Xtr_c = np.clip(Xtr, q05, q95)
    mu = Xtr_c.mean(axis=0); sd = np.maximum(Xtr_c.std(axis=0), 1e-5)
    Xtr_s = ((Xtr_c - mu) / sd).astype(np.float32)
    Xva_s = ((np.clip(Xva, q05, q95) - mu) / sd).astype(np.float32)
    pos_w = torch.tensor([min((ytr == 0).sum() / max((ytr == 1).sum(), 1), 12.0)], device=device, dtype=torch.float32)
    mlp = ResMLP(Xtr_s.shape[1]).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1.5e-3, weight_decay=1e-3)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr_s), torch.from_numpy(ytr.astype(np.float32))), batch_size=2048, shuffle=True)
    for _ in range(12):
        mlp.train()
        for bx, by in dl:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(); loss = crit(mlp(bx), by); loss.backward(); opt.step()
    mlp.eval()
    with torch.no_grad():
        res[tag] = torch.sigmoid(mlp(torch.from_numpy(Xva_s).to(device))).cpu().numpy().astype(np.float64)
np.savez(r'{out_npz}', **res)
"""
    proc = subprocess.run([str(py2b), "-c", script], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"CUDA ResMLP batch failed: {proc.stderr[-800:]}")
    out_d = np.load(out_npz)
    preds = {tag: out_d[tag].copy() for tag in tags}
    out_d.close()
    for fp in (in_npz, out_npz):
        if fp.exists():
            fp.unlink()
    return preds


def _decile_calibration(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> List[Dict[str, Any]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        mask = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        cnt = int(mask.sum())
        rows.append({
            "bin": f"[{bins[i]:.1f}, {bins[i+1]:.1f}{']' if i==n_bins-1 else ')'}",
            "count": cnt,
            "pos": int(y[mask].sum()) if cnt > 0 else 0,
            "mean_pred": round(float(p[mask].mean()), 6) if cnt > 0 else None,
            "emp_rate": round(float(y[mask].mean()), 6) if cnt > 0 else None,
        })
    return rows


def _cm_dict(y: np.ndarray, pred: np.ndarray) -> Dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _customer_cluster_bootstrap(
    y: np.ndarray,
    groups: np.ndarray,
    e0_prob: np.ndarray,
    candidates: Dict[str, np.ndarray],
    *,
    n_boot: int = 1000,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Paired customer-cluster bootstrap (B=1000 over 95,820 customer clusters)."""
    rng = np.random.default_rng(seed)
    cust_codes, _ = pd.factorize(groups)
    n_cust = int(cust_codes.max() + 1)
    deltas = {k: {"auc": [], "ap": []} for k in candidates}
    for _ in range(n_boot):
        drawn = rng.integers(0, n_cust, size=n_cust)
        mult = np.bincount(drawn, minlength=n_cust)
        rw = mult[cust_codes]
        nz = rw > 0
        yw, ww = y[nz], rw[nz]
        auc0 = roc_auc_score(yw, e0_prob[nz], sample_weight=ww)
        ap0 = average_precision_score(yw, e0_prob[nz], sample_weight=ww)
        for k, pk in candidates.items():
            deltas[k]["auc"].append(float(roc_auc_score(yw, pk[nz], sample_weight=ww) - auc0))
            deltas[k]["ap"].append(float(average_precision_score(yw, pk[nz], sample_weight=ww) - ap0))

    summary = {}
    for k, d in deltas.items():
        da = np.asarray(d["auc"])
        dp = np.asarray(d["ap"])
        summary[k] = {
            "n_boot": int(n_boot),
            "n_customer_clusters": int(n_cust),
            "delta_auc_mean": round(float(da.mean()), 6),
            "delta_auc_ci95": [round(float(np.percentile(da, 2.5)), 6), round(float(np.percentile(da, 97.5)), 6)],
            "bootstrap_prop_auc_gt_e0": round(float((da > 0).mean()), 4),
            "delta_ap_mean": round(float(dp.mean()), 6),
            "delta_ap_ci95": [round(float(np.percentile(dp, 2.5)), 6), round(float(np.percentile(dp, 97.5)), 6)],
            "bootstrap_prop_ap_gt_e0": round(float((dp > 0).mean()), 4),
            "methodology_note": "Paired customer-cluster bootstrap CI & empirical exceedance proportion (NOT a parametric p-value).",
        }
    return summary


def run_r1_full_protocol_a(*, resume: bool = True, n_boot: int = 1000) -> Dict[str, Any]:
    for d in (R1_OUT_DIR, R1_CKPT_DIR, R1_MOD_DIR, R1_REP_DIR):
        d.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    res0 = check_resource_guardrails("r1_start")
    peak_rss_gib = res0["python_rss_gib"]
    min_free_gib = res0["free_disk_gib"]

    def _track_res(tag: str) -> Dict[str, Any]:
        nonlocal peak_rss_gib, min_free_gib
        r = check_resource_guardrails(tag)
        peak_rss_gib = max(peak_rss_gib, r["python_rss_gib"])
        min_free_gib = min(min_free_gib, r["free_disk_gib"])
        return r

    # 1. Load validated read-only inputs (96,091 training accounts only -> zero test prediction)
    folds_df = pd.read_parquet(RESEARCH_OUTPUT_DIR / "canonical_folds.parquet")
    test_accts = pd.read_parquet(TEST_ACCOUNTS_PATH)
    assert len(set(folds_df["account_id"]).intersection(set(test_accts["account_id"]))) == 0
    assert int((folds_df.groupby("customer_id")["fold_id"].nunique() > 1).sum()) == 0

    static_df = pd.read_parquet(V5_FEATURES_DIR / "full_candidate_matrix_pa.parquet")
    v4_df = pd.read_parquet(LEGACY_V4_FEATURES_PATH)
    clean_128 = joblib.load(LEGACY_MODELS_DIR / "feature_cols.pkl")
    eval_v2 = pd.read_parquet(EVAL_V2_OOF_PATH)[["account_id", "fold_id", "label", "temporal_transformer_score"]]
    accts_meta = pd.read_parquet(ACCOUNTS_PATH, columns=["account_id", "branch_code", "product_code", "product_family"])
    accts_add = pd.read_parquet(ACCOUNTS_ADD_PATH, columns=["account_id", "scheme_code"])

    base = (
        folds_df[["account_id", "customer_id", "is_mule", "fold_id"]]
        .merge(static_df, on="account_id", how="inner")
        .merge(v4_df[["account_id"] + clean_128], on="account_id", how="inner")
        .merge(accts_meta, on="account_id", how="left")
        .merge(accts_add, on="account_id", how="left")
        .merge(eval_v2[["account_id", "temporal_transformer_score"]], on="account_id", how="left")
        .sort_values("account_id")
        .reset_index(drop=True)
    )
    assert len(base) == 96091 and base["account_id"].is_unique
    train_aid_set = set(base["account_id"].tolist())

    del static_df, v4_df, accts_meta, accts_add, eval_v2
    gc.collect()
    _track_res("r1_inputs_loaded")

    con = duckdb.connect()
    edges_p = (GRAPH_V1_DIR / "edges.parquet").as_posix()
    edges_df = con.execute(f"SELECT account_id, counterparty_id, gross_amount::DOUBLE AS vol FROM read_parquet('{edges_p}')").df()
    con.close()
    edges_df = edges_df[edges_df["account_id"].isin(train_aid_set)].copy()
    gc.collect()
    _track_res("r1_edges_loaded")

    y = base["is_mule"].to_numpy(dtype=np.int32)
    fold_arr = base["fold_id"].to_numpy(dtype=np.int32)
    groups = base["customer_id"].astype(str).to_numpy()

    v5_static_cols = [c for c in base.columns if c.startswith(("ma_", "mb_", "mc_", "md_", "me_", "mf_", "mg_", "mh_", "mi_", "mj_", "mk_", "ml_", "mm_", "mp_"))]
    grp_txn = [c for c in v5_static_cols if c.startswith(("ma_", "mc_", "me_"))]
    grp_tmp = [c for c in v5_static_cols if c.startswith("mb_")]
    grp_phys = [c for c in v5_static_cols if c.startswith(("md_", "mi_", "mj_", "mk_"))]
    cols_e3 = list(clean_128) + grp_txn + grp_tmp + grp_phys
    cols_e4a = list(clean_128) + v5_static_cols
    num_cols_for_n = [c for c in v5_static_cols if pd.api.types.is_numeric_dtype(base[c])]

    model_keys = [
        "E0_nested_128_lgb",
        "E3_nested_flow_ch_geo_bal",
        "E4a_nested_static_graph",
        "E4a_plus_modN_nested_lgb",
        "E4b_nested_static_plus_NO",
        "E5a_nested_pruned_lgb",
        "E5d_nested_cleanlab_lgb",
        "E6_nested_pruned_xgb",
        "E7_nested_pruned_cb",
        "E8_nested_pruned_et",
        "E9a_nested_pruned_mlp",
        "E9b_conserved_transformer_ref",
        "E10_nested_tabular_stack",
        "E10b_nested_plus_conserved_tx",
        "E12_isotonic_nested_lgb",
        "E12b_platt_nested_stack",
    ]
    oof_preds: Dict[str, np.ndarray] = {k: np.zeros(len(y), dtype=np.float64) for k in model_keys}
    oof_preds["E9b_conserved_transformer_ref"][:] = base["temporal_transformer_score"].fillna(0.0).to_numpy(dtype=np.float64)

    tr_inner_oofs: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]] = {
        k: {} for k in ["E5a_nested_pruned_lgb", "E6_nested_pruned_xgb", "E7_nested_pruned_cb", "E8_nested_pruned_et", "E9a_nested_pruned_mlp", "E10_nested_tabular_stack"]
    }
    timings: Dict[str, float] = {k: 0.0 for k in model_keys}
    feat_counts_per_fold: Dict[str, List[int]] = {k: [] for k in model_keys}
    feat_counts_per_fold["E9b_conserved_transformer_ref"] = [1] * N_SPLITS
    best_iters: Dict[str, List[int]] = {"E0": [], "E5a": [], "E5d": [], "E6": [], "E7": []}

    no_manifests: List[Dict[str, Any]] = []
    pruning_manifests: List[Dict[str, Any]] = []
    cleanlab_manifests: List[Dict[str, Any]] = []
    stack_meta_records: List[Dict[str, Any]] = []
    fold_resource_log: List[Dict[str, Any]] = []
    saved_models_info: Dict[str, Any] = {"fold_kept_cols": {}, "fold_e5a_lgb": [], "fold_meta": []}

    for fold in sorted(np.unique(fold_arr).tolist()):
        ckpt_npz = R1_CKPT_DIR / f"fold_{fold}.npz"
        ckpt_meta = R1_CKPT_DIR / f"fold_{fold}_meta.json"
        va_m = fold_arr == fold
        tr_m = fold_arr != fold
        y_tr, g_tr = y[tr_m], groups[tr_m]

        if resume and ckpt_npz.exists() and ckpt_meta.exists():
            d_npz = np.load(ckpt_npz)
            meta_j = json.loads(ckpt_meta.read_text(encoding="utf-8"))
            for k in model_keys:
                if k != "E9b_conserved_transformer_ref":
                    oof_preds[k][va_m] = d_npz[f"va__{k}"]
                    feat_counts_per_fold[k].append(int(meta_j["feat_counts"][k]))
                    timings[k] += float(meta_j["timings"][k])
            for k in tr_inner_oofs:
                tr_inner_oofs[k][fold] = (y_tr, d_npz[f"in__{k}"].copy())
            for bk in best_iters:
                best_iters[bk].append(int(meta_j["best_iters"][bk]))
            no_manifests.append(meta_j["no_manifest"])
            pruning_manifests.append(meta_j["pruning_manifest"])
            cleanlab_manifests.append(meta_j["cleanlab_manifest"])
            stack_meta_records.append(meta_j["stack_meta"])
            fold_resource_log.append(meta_j["resource_telemetry"])
            d_npz.close()
            continue

        t_fold = time.perf_counter()
        f_timings: Dict[str, float] = {k: 0.0 for k in model_keys}
        f_counts: Dict[str, int] = {}
        f_iters: Dict[str, int] = {}
        va_fold_preds: Dict[str, np.ndarray] = {}

        # A. E0, E3, E4a strictly on outer tr_m -> va_m (inner ES split inside tr_m)
        for eid, cols in [("E0_nested_128_lgb", clean_128), ("E3_nested_flow_ch_geo_bal", cols_e3), ("E4a_nested_static_graph", cols_e4a)]:
            t0 = time.perf_counter()
            X_tr_c = base.loc[tr_m, cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            X_va_c = base.loc[va_m, cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            vp, _, nit = fit_predict_lgb_nested(X_tr_c, y_tr, g_tr, X_va_c, max_estimators=500, params={"num_leaves": 127}, seed=RANDOM_SEED)
            va_fold_preds[eid] = vp
            f_counts[eid] = len(cols)
            f_timings[eid] = time.perf_counter() - t0
            if eid == "E0_nested_128_lgb":
                f_iters["E0"] = nit
            del X_tr_c, X_va_c
        gc.collect()

        # B. Outer-Fold Module N & O strictly fitted on tr_m ONLY -> transform va_m
        t_no = time.perf_counter()
        no_tr, no_va, no_prov = build_fold_no_split(base, num_cols_for_n, edges_df, tr_m, va_m, y_tr, g_tr, seed=RANDOM_SEED)
        no_prov["outer_fold"] = int(fold)
        n_cols, o_cols = no_prov["n_cols"], no_prov["o_cols"]

        no_tr_idx = no_tr.set_index("account_id").loc[base.loc[tr_m, "account_id"]]
        no_va_idx = no_va.set_index("account_id").loc[base.loc[va_m, "account_id"]]
        tr_full_df = pd.concat([base.loc[tr_m, cols_e4a].reset_index(drop=True), no_tr_idx.reset_index(drop=True)], axis=1)
        va_full_df = pd.concat([base.loc[va_m, cols_e4a].reset_index(drop=True), no_va_idx.reset_index(drop=True)], axis=1)
        del no_tr, no_va, no_tr_idx, no_va_idx
        gc.collect()

        # E4a + Module N only vs E4b (+N+O)
        t0 = time.perf_counter()
        cols_en = cols_e4a + n_cols
        X_tr_en = tr_full_df[cols_en].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        X_va_en = va_full_df[cols_en].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        va_fold_preds["E4a_plus_modN_nested_lgb"], _, _ = fit_predict_lgb_nested(
            X_tr_en, y_tr, g_tr, X_va_en, max_estimators=500, params={"num_leaves": 127}, seed=RANDOM_SEED
        )
        f_counts["E4a_plus_modN_nested_lgb"] = len(cols_en)
        f_timings["E4a_plus_modN_nested_lgb"] = time.perf_counter() - t0
        del X_tr_en, X_va_en

        t0 = time.perf_counter()
        cols_e4b = cols_e4a + n_cols + o_cols
        X_tr_4b = tr_full_df[cols_e4b].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        X_va_4b = va_full_df[cols_e4b].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        va_fold_preds["E4b_nested_static_plus_NO"], _, _ = fit_predict_lgb_nested(
            X_tr_4b, y_tr, g_tr, X_va_4b, max_estimators=500, params={"num_leaves": 127}, seed=RANDOM_SEED
        )
        f_counts["E4b_nested_static_plus_NO"] = len(cols_e4b)
        f_timings["E4b_nested_static_plus_NO"] = (time.perf_counter() - t0) + (time.perf_counter() - t_no)
        del X_tr_4b, X_va_4b
        gc.collect()

        # C. Fold-Strict Pruning (strictly on tr_full_df ONLY)
        pr_info = fold_strict_prune(tr_full_df, cols_e4b, protected_cols=clean_128, corr_threshold=0.992, seed=RANDOM_SEED)
        pr_info["outer_fold"] = int(fold)
        kept = pr_info["kept_cols"]
        saved_models_info["fold_kept_cols"][int(fold)] = kept

        X_tr_p = tr_full_df[kept].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        X_va_p = va_full_df[kept].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        del tr_full_df, va_full_df
        gc.collect()

        # D. Outer base estimators (tr_m -> va_m)
        t0 = time.perf_counter()
        va_lgb, m_lgb, it_lgb = fit_predict_lgb_nested(X_tr_p, y_tr, g_tr, X_va_p, max_estimators=500, params={"num_leaves": 127}, seed=RANDOM_SEED)
        f_timings["E5a_nested_pruned_lgb"] = time.perf_counter() - t0
        va_fold_preds["E5a_nested_pruned_lgb"] = va_lgb
        f_counts["E5a_nested_pruned_lgb"] = len(kept)
        f_iters["E5a"] = it_lgb
        saved_models_info["fold_e5a_lgb"].append(m_lgb)

        t0 = time.perf_counter()
        va_xgb, _, it_xgb = fit_predict_xgb_nested(X_tr_p, y_tr, g_tr, X_va_p, max_estimators=300, seed=RANDOM_SEED)
        f_timings["E6_nested_pruned_xgb"] = time.perf_counter() - t0
        va_fold_preds["E6_nested_pruned_xgb"] = va_xgb
        f_counts["E6_nested_pruned_xgb"] = len(kept)
        f_iters["E6"] = it_xgb

        t0 = time.perf_counter()
        va_cb, _, it_cb = fit_predict_cb_nested(X_tr_p, y_tr, g_tr, X_va_p, max_iterations=400, seed=RANDOM_SEED)
        f_timings["E7_nested_pruned_cb"] = time.perf_counter() - t0
        va_fold_preds["E7_nested_pruned_cb"] = va_cb
        f_counts["E7_nested_pruned_cb"] = len(kept)
        f_iters["E7"] = it_cb

        t0 = time.perf_counter()
        va_et, _, _ = fit_predict_et_nested(X_tr_p, y_tr, X_va_p, seed=RANDOM_SEED)
        f_timings["E8_nested_pruned_et"] = time.perf_counter() - t0
        va_fold_preds["E8_nested_pruned_et"] = va_et
        f_counts["E8_nested_pruned_et"] = len(kept)

        # E. Inner 4-Fold Customer-Grouped Cross-Fitting inside tr_m ONLY (with inner N/O + inner pruning!)
        t_in = time.perf_counter()
        tr_base_sub = base.loc[tr_m].reset_index(drop=True)
        inner_splits = _safe_inner_group_splits(y_tr, g_tr, desired_splits=4, seed=RANDOM_SEED)
        in_oof_lgb = np.zeros(len(y_tr), dtype=np.float64)
        in_oof_xgb = np.zeros(len(y_tr), dtype=np.float64)
        in_oof_cb = np.zeros(len(y_tr), dtype=np.float64)
        in_oof_et = np.zeros(len(y_tr), dtype=np.float64)
        in_oof_mlp = np.zeros(len(y_tr), dtype=np.float64)

        mlp_payload: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = [("outer", X_tr_p, y_tr, X_va_p)]
        inner_iva_idx: Dict[str, np.ndarray] = {}

        for s_idx, (itr, iva) in enumerate(inner_splits):
            itr_mask = np.zeros(len(y_tr), dtype=bool)
            iva_mask = np.zeros(len(y_tr), dtype=bool)
            itr_mask[itr] = True
            iva_mask[iva] = True

            ino_tr, ino_va, _ = build_fold_no_split(
                tr_base_sub, num_cols_for_n, edges_df, itr_mask, iva_mask, y_tr[itr], g_tr[itr], seed=RANDOM_SEED
            )
            itr_aids = tr_base_sub.loc[itr_mask, "account_id"]
            iva_aids = tr_base_sub.loc[iva_mask, "account_id"]
            df_itr = pd.concat([tr_base_sub.loc[itr_mask, cols_e4a].reset_index(drop=True), ino_tr.set_index("account_id").loc[itr_aids].reset_index(drop=True)], axis=1)
            df_iva = pd.concat([tr_base_sub.loc[iva_mask, cols_e4a].reset_index(drop=True), ino_va.set_index("account_id").loc[iva_aids].reset_index(drop=True)], axis=1)
            in_pr = fold_strict_prune(df_itr, cols_e4b, protected_cols=clean_128, corr_threshold=0.992, seed=RANDOM_SEED)
            in_kept = in_pr["kept_cols"]

            Xi_tr = df_itr[in_kept].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            Xi_va = df_iva[in_kept].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
            yi_tr, gi_tr = y_tr[itr], g_tr[itr]

            in_oof_lgb[iva], _, _ = fit_predict_lgb_nested(Xi_tr, yi_tr, gi_tr, Xi_va, max_estimators=500, params={"num_leaves": 127}, seed=RANDOM_SEED)
            in_oof_xgb[iva], _, _ = fit_predict_xgb_nested(Xi_tr, yi_tr, gi_tr, Xi_va, max_estimators=300, seed=RANDOM_SEED)
            in_oof_cb[iva], _, _ = fit_predict_cb_nested(Xi_tr, yi_tr, gi_tr, Xi_va, max_iterations=400, seed=RANDOM_SEED)
            in_oof_et[iva], _, _ = fit_predict_et_nested(Xi_tr, yi_tr, Xi_va, seed=RANDOM_SEED)

            tag = f"in_{s_idx}"
            mlp_payload.append((tag, Xi_tr, yi_tr, Xi_va))
            inner_iva_idx[tag] = iva

            del ino_tr, ino_va, df_itr, df_iva, Xi_tr, Xi_va
            gc.collect()

        # Run batched CUDA ResMLP for outer split + all 4 inner splits in one clean call
        t_mlp = time.perf_counter()
        mlp_res = _fit_predict_mlp_batch_cuda(mlp_payload, R1_CKPT_DIR / f"mlp_fold_{fold}")
        f_timings["E9a_nested_pruned_mlp"] = time.perf_counter() - t_mlp
        va_mlp = mlp_res["outer"]
        va_fold_preds["E9a_nested_pruned_mlp"] = va_mlp
        f_counts["E9a_nested_pruned_mlp"] = len(kept)
        for tag, iva_arr in inner_iva_idx.items():
            in_oof_mlp[iva_arr] = mlp_res[tag]
        del mlp_payload, mlp_res
        gc.collect()

        # F. Corrected E5d Cleanlab (strictly on tr_m inner-OOF, ZERO post-cutoff flags!)
        t0 = time.perf_counter()
        cl_probs = np.column_stack([1.0 - in_oof_lgb, in_oof_lgb])
        cl_tr_flags = find_label_issues(labels=y_tr, pred_probs=cl_probs, return_indices_ranked_by=None, n_jobs=1)
        sw_tr = np.where(cl_tr_flags, 0.35, 1.0).astype(np.float32)
        va_sw, _, it_sw = fit_predict_lgb_nested(
            X_tr_p, y_tr, g_tr, X_va_p, sample_weight_tr=sw_tr, max_estimators=500, params={"num_leaves": 127}, seed=RANDOM_SEED
        )
        va_fold_preds["E5d_nested_cleanlab_lgb"] = va_sw
        f_counts["E5d_nested_cleanlab_lgb"] = len(kept)
        f_iters["E5d"] = it_sw
        f_timings["E5d_nested_cleanlab_lgb"] = time.perf_counter() - t0
        cl_rec = {
            "outer_fold": int(fold),
            "tr_rows": int(len(y_tr)),
            "cleanlab_tr_flagged_count": int(cl_tr_flags.sum()),
            "cleanlab_tr_pos_flagged": int((cl_tr_flags & (y_tr == 1)).sum()),
            "cleanlab_tr_neg_flagged": int((cl_tr_flags & (y_tr == 0)).sum()),
            "post_cutoff_weighting_applied": False,
            "va_labels_touched": False,
        }
        del X_tr_p, X_va_p
        gc.collect()

        # G. E10 2-Level Nested Tabular Stack using StratifiedGroupKFold(3) (Requirement 4 fix!)
        Z_tr = np.column_stack([_to_logit(in_oof_lgb), _to_logit(in_oof_xgb), _to_logit(in_oof_cb), _to_logit(in_oof_et), _to_logit(in_oof_mlp)])
        Z_va = np.column_stack([_to_logit(va_lgb), _to_logit(va_xgb), _to_logit(va_cb), _to_logit(va_et), _to_logit(va_mlp)])

        sgkf_meta = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED).split(Z_tr, y_tr, groups=g_tr))
        meta = LogisticRegressionCV(Cs=10, cv=sgkf_meta, max_iter=500, random_state=RANDOM_SEED).fit(Z_tr, y_tr)
        va_stack = meta.predict_proba(Z_va)[:, 1]
        va_fold_preds["E10_nested_tabular_stack"] = va_stack
        f_counts["E10_nested_tabular_stack"] = 5
        f_timings["E10_nested_tabular_stack"] = time.perf_counter() - t_in
        saved_models_info["fold_meta"].append(meta)

        # Strict inner meta-OOF predictions across sgkf_meta for E12b Platt & E10 threshold selection
        in_meta_oof = np.zeros(len(y_tr), dtype=np.float64)
        for mitr, miva in sgkf_meta:
            sub_m = LogisticRegression(C=float(meta.C_[0]), max_iter=500).fit(Z_tr[mitr], y_tr[mitr])
            in_meta_oof[miva] = sub_m.predict_proba(Z_tr[miva])[:, 1]

        stack_rec = {
            "outer_fold": int(fold),
            "meta_cv_type": "StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)",
            "chosen_C": float(meta.C_[0]),
            "intercept": round(float(meta.intercept_[0]), 5),
            "coefs_lgb_xgb_cb_et_mlp": [round(float(c), 5) for c in meta.coef_[0]],
        }

        # Exploratory + Conserved Transformer partner (explicitly conserved outer OOF ref)
        Z_tr_b = np.column_stack([Z_tr, _to_logit(tr_base_sub["temporal_transformer_score"].fillna(0.0).to_numpy())])
        Z_va_b = np.column_stack([Z_va, _to_logit(oof_preds["E9b_conserved_transformer_ref"][va_m])])
        meta_b = LogisticRegressionCV(Cs=10, cv=sgkf_meta, max_iter=500, random_state=RANDOM_SEED).fit(Z_tr_b, y_tr)
        va_fold_preds["E10b_nested_plus_conserved_tx"] = meta_b.predict_proba(Z_va_b)[:, 1]
        f_counts["E10b_nested_plus_conserved_tx"] = 6

        # H. Calibration fitted strictly on tr_m inner-OOF -> untouched outer va_m
        iso = IsotonicRegression(out_of_bounds="clip").fit(in_oof_lgb, y_tr)
        va_fold_preds["E12_isotonic_nested_lgb"] = iso.transform(va_lgb)
        f_counts["E12_isotonic_nested_lgb"] = 1

        platt = LogisticRegression(C=1.0, max_iter=300).fit(_to_logit(in_meta_oof).reshape(-1, 1), y_tr)
        va_fold_preds["E12b_platt_nested_stack"] = platt.predict_proba(_to_logit(va_stack).reshape(-1, 1))[:, 1]
        f_counts["E12b_platt_nested_stack"] = 1

        # Store outer fold results into aggregate trackers
        for k in model_keys:
            if k != "E9b_conserved_transformer_ref":
                oof_preds[k][va_m] = va_fold_preds[k]
                feat_counts_per_fold[k].append(int(f_counts[k]))
                timings[k] += float(f_timings[k])
        tr_inner_oofs["E5a_nested_pruned_lgb"][fold] = (y_tr, in_oof_lgb)
        tr_inner_oofs["E6_nested_pruned_xgb"][fold] = (y_tr, in_oof_xgb)
        tr_inner_oofs["E7_nested_pruned_cb"][fold] = (y_tr, in_oof_cb)
        tr_inner_oofs["E8_nested_pruned_et"][fold] = (y_tr, in_oof_et)
        tr_inner_oofs["E9a_nested_pruned_mlp"][fold] = (y_tr, in_oof_mlp)
        tr_inner_oofs["E10_nested_tabular_stack"][fold] = (y_tr, in_meta_oof)
        for bk in best_iters:
            best_iters[bk].append(int(f_iters[bk]))

        r_fold = _track_res(f"outer_fold_{fold}_done")
        r_fold["fold_duration_s"] = round(time.perf_counter() - t_fold, 2)
        fold_res_rec = {"outer_fold": int(fold), **r_fold}
        no_manifests.append(no_prov)
        pruning_manifests.append({k: v for k, v in pr_info.items() if k != "kept_cols"} | {"kept_count": len(kept), "kept_cols": kept})
        cleanlab_manifests.append(cl_rec)
        stack_meta_records.append(stack_rec)
        fold_resource_log.append(fold_res_rec)

        # Atomic Fold Checkpoint Persistence
        save_arrays = {f"va__{k}": va_fold_preds[k] for k in model_keys if k != "E9b_conserved_transformer_ref"}
        save_arrays["in__E5a_nested_pruned_lgb"] = in_oof_lgb
        save_arrays["in__E6_nested_pruned_xgb"] = in_oof_xgb
        save_arrays["in__E7_nested_pruned_cb"] = in_oof_cb
        save_arrays["in__E8_nested_pruned_et"] = in_oof_et
        save_arrays["in__E9a_nested_pruned_mlp"] = in_oof_mlp
        save_arrays["in__E10_nested_tabular_stack"] = in_meta_oof
        tmp_npz = ckpt_npz.with_suffix(".tmp.npz")
        np.savez(tmp_npz, **save_arrays)
        tmp_npz.replace(ckpt_npz)

        meta_payload = {
            "outer_fold": int(fold),
            "feat_counts": f_counts,
            "timings": f_timings,
            "best_iters": f_iters,
            "no_manifest": no_prov,
            "pruning_manifest": pruning_manifests[-1],
            "cleanlab_manifest": cl_rec,
            "stack_meta": stack_rec,
            "resource_telemetry": fold_res_rec,
        }
        tmp_js = ckpt_meta.with_suffix(".tmp.json")
        tmp_js.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
        tmp_js.replace(ckpt_meta)
        gc.collect()

    # Assemble required machine-readable deliverables across all 96,091 accounts
    fold_metric_rows: List[Dict[str, Any]] = []
    agg_experiments: List[Dict[str, Any]] = []
    calib_summary: Dict[str, Any] = {}

    for k in model_keys:
        p = oof_preds[k]
        p50 = (p >= 0.50).astype(np.int32)
        p46 = (p >= 0.46).astype(np.int32)
        pred_fh = np.zeros(len(y), dtype=np.int32)
        fh_ths: List[float] = []

        aucs_f, aps_f, fh_f = [], [], []
        for idx_f, f_id in enumerate(sorted(np.unique(fold_arr).tolist())):
            tr_m = fold_arr != f_id
            va_m = fold_arr == f_id
            if k in tr_inner_oofs and f_id in tr_inner_oofs[k]:
                y_src, p_src = tr_inner_oofs[k][f_id]
            else:
                y_src, p_src = y[tr_m], p[tr_m]

            th_tr = float(best_f1_over_grid(y_src, p_src)["best_threshold"])
            fh_ths.append(round(th_tr, 2))
            va_p_fh = (p[va_m] >= th_tr).astype(np.int32)
            va_p_50 = (p[va_m] >= 0.50).astype(np.int32)
            pred_fh[va_m] = va_p_fh

            auc_v = round(float(roc_auc_score(y[va_m], p[va_m])), 6)
            ap_v = round(float(average_precision_score(y[va_m], p[va_m])), 6)
            f1_fh_v = round(float(f1_score(y[va_m], va_p_fh, zero_division=0)), 6)
            aucs_f.append(auc_v)
            aps_f.append(ap_v)
            fh_f.append(f1_fh_v)
            cm50 = _cm_dict(y[va_m], va_p_50)
            cmfh = _cm_dict(y[va_m], va_p_fh)
            fold_metric_rows.append({
                "experiment_id": k,
                "fold_id": int(f_id),
                "va_n": int(va_m.sum()),
                "va_pos": int(y[va_m].sum()),
                "va_prevalence": round(float(y[va_m].mean()), 6),
                "feature_count": int(feat_counts_per_fold[k][idx_f]),
                "roc_auc": auc_v,
                "pr_auc": ap_v,
                "brier": round(float(brier_score_loss(y[va_m], p[va_m])), 6),
                "ece_10bin": round(compute_ece(y[va_m], p[va_m]), 6),
                "f1_fixed_050": round(float(f1_score(y[va_m], va_p_50, zero_division=0)), 6),
                "prec_050": round(float(precision_score(y[va_m], va_p_50, zero_division=0)), 6),
                "rec_050": round(float(recall_score(y[va_m], va_p_50, zero_division=0)), 6),
                "f1_fold_honest": f1_fh_v,
                "prec_fh": round(float(precision_score(y[va_m], va_p_fh, zero_division=0)), 6),
                "rec_fh": round(float(recall_score(y[va_m], va_p_fh, zero_division=0)), 6),
                "tr_tuned_threshold": round(th_tr, 2),
                "tp_050": cm50["tp"], "fp_050": cm50["fp"], "fn_050": cm50["fn"], "tn_050": cm50["tn"],
                "tp_fh": cmfh["tp"], "fp_fh": cmfh["fp"], "fn_fh": cmfh["fn"], "tn_fh": cmfh["tn"],
            })

        oof_upper = best_f1_over_grid(y, p)
        agg_rec = {
            "experiment_id": k,
            "feature_counts_per_fold": feat_counts_per_fold[k],
            "roc_auc": round(float(roc_auc_score(y, p)), 6),
            "pr_auc": round(float(average_precision_score(y, p)), 6),
            "brier": round(float(brier_score_loss(y, p)), 6),
            "ece_10bin": round(compute_ece(y, p), 6),
            "f1_fixed_050": round(float(f1_score(y, p50, zero_division=0)), 6),
            "prec_fixed_050": round(float(precision_score(y, p50, zero_division=0)), 6),
            "rec_fixed_050": round(float(recall_score(y, p50, zero_division=0)), 6),
            "confusion_matrix_fixed_050": _cm_dict(y, p50),
            "f1_fixed_046": round(float(f1_score(y, p46, zero_division=0)), 6),
            "f1_fold_honest": round(float(f1_score(y, pred_fh, zero_division=0)), 6),
            "prec_fold_honest": round(float(precision_score(y, pred_fh, zero_division=0)), 6),
            "rec_fold_honest": round(float(recall_score(y, pred_fh, zero_division=0)), 6),
            "confusion_matrix_fold_honest": _cm_dict(y, pred_fh),
            "fold_honest_thresholds": fh_ths,
            "oof_opt_threshold_BIASED_UPPER_BOUND": oof_upper["best_threshold"],
            "f1_oof_tuned_BIASED_UPPER_BOUND": oof_upper["f1"],
            "fold_roc_auc_mean": round(float(np.mean(aucs_f)), 6),
            "fold_roc_auc_std": round(float(np.std(aucs_f, ddof=1)), 6),
            "fold_pr_auc_mean": round(float(np.mean(aps_f)), 6),
            "fold_pr_auc_std": round(float(np.std(aps_f, ddof=1)), 6),
            "runtime_s": round(timings[k], 2),
        }
        agg_experiments.append(agg_rec)
        if k in {"E0_nested_128_lgb", "E5a_nested_pruned_lgb", "E5d_nested_cleanlab_lgb", "E6_nested_pruned_xgb", "E7_nested_pruned_cb", "E9a_nested_pruned_mlp", "E9b_conserved_transformer_ref", "E10_nested_tabular_stack", "E12_isotonic_nested_lgb", "E12b_platt_nested_stack"}:
            calib_summary[k] = {
                "mean_pred_prob": round(float(p.mean()), 6),
                "true_prevalence": round(float(y.mean()), 6),
                "brier": agg_rec["brier"],
                "ece_10bin": agg_rec["ece_10bin"],
                "deciles": _decile_calibration(y, p, 10),
            }

    # Customer-cluster paired bootstrap across all 95,820 customers
    boot_targets = {k: oof_preds[k] for k in ["E3_nested_flow_ch_geo_bal", "E4a_nested_static_graph", "E4a_plus_modN_nested_lgb", "E4b_nested_static_plus_NO", "E5a_nested_pruned_lgb", "E5d_nested_cleanlab_lgb", "E7_nested_pruned_cb", "E9b_conserved_transformer_ref", "E10_nested_tabular_stack", "E10b_nested_plus_conserved_tx"]}
    boot_res = _customer_cluster_bootstrap(y, groups, oof_preds["E0_nested_128_lgb"], boot_targets, n_boot=n_boot, seed=RANDOM_SEED)

    # Save required outputs
    oof_out = base[["account_id", "customer_id", "fold_id", "is_mule"]].copy()
    for k, arr in oof_preds.items():
        oof_out[k] = arr
    oof_out.to_parquet(R1_OUT_DIR / "outer_oof_predictions.parquet", index=False)

    fold_df = pd.DataFrame(fold_metric_rows)
    fold_df.to_csv(R1_OUT_DIR / "fold_metrics.csv", index=False)

    ablation_ids = ["E0_nested_128_lgb", "E3_nested_flow_ch_geo_bal", "E4a_nested_static_graph", "E4a_plus_modN_nested_lgb", "E4b_nested_static_plus_NO", "E5a_nested_pruned_lgb", "E5d_nested_cleanlab_lgb"]
    pd.DataFrame([r for r in agg_experiments if r["experiment_id"] in ablation_ids]).to_csv(R1_OUT_DIR / "feature_ablation.csv", index=False)

    res_end = _track_res("r1_end")
    tmp_bytes = sum(f.stat().st_size for f in R1_CKPT_DIR.rglob("*") if f.is_file())

    agg_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cohort_accounts": int(len(base)),
        "positives": int(y.sum()),
        "true_prevalence_pct": round(float(y.mean()) * 100.0, 4),
        "unique_customers": int(base["customer_id"].nunique()),
        "e11_rank_averaging_status": "EXCLUDED_FROM_STANDARD_DEPLOYMENT_COMPARISON_DUE_TO_TRANSDUCTIVE_COHORT_DEPENDENCE",
        "experiments": agg_experiments,
    }
    (R1_OUT_DIR / "aggregate_metrics.json").write_text(json.dumps(agg_payload, indent=2), encoding="utf-8")
    (R1_OUT_DIR / "calibration_metrics.json").write_text(json.dumps(calib_summary, indent=2), encoding="utf-8")
    (R1_OUT_DIR / "bootstrap_results.json").write_text(json.dumps(boot_res, indent=2), encoding="utf-8")

    manifest_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "nested_validation_protocol": "2-level nested StratifiedGroupKFold (5 outer x 4 inner) + StratifiedGroupKFold(3) meta-CV",
        "e11_status": "EXCLUDED_TRANSDUCTIVE",
        "optuna_enabled": False,
        "protocol_b_enabled": False,
        "test_predictions_generated": False,
        "post_cutoff_weighting_applied": False,
        "no_provenance_manifests": no_manifests,
        "pruning_manifests": [{k: v for k, v in p.items() if k != "kept_cols"} for p in pruning_manifests],
        "cleanlab_manifests": cleanlab_manifests,
        "stack_meta_coefficients": stack_meta_records,
    }
    (R1_OUT_DIR / "experiment_manifest.json").write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    telem_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_s": round(time.perf_counter() - t_start, 2),
        "peak_python_rss_gib": round(peak_rss_gib, 3),
        "min_free_disk_gib": round(min_free_gib, 3),
        "end_free_disk_gib": res_end["free_disk_gib"],
        "duckdb_memory_limit_configured": DUCKDB_MEMORY_LIMIT,
        "duckdb_threads": DUCKDB_THREADS,
        "checkpoint_dir_mb": round(tmp_bytes / (1024 ** 2), 2),
        "per_experiment_runtime_s": {k: round(v, 2) for k, v in timings.items()},
        "per_outer_fold_telemetry": fold_resource_log,
    }
    (R1_OUT_DIR / "resource_telemetry.json").write_text(json.dumps(telem_payload, indent=2), encoding="utf-8")

    if saved_models_info["fold_e5a_lgb"]:
        joblib.dump(saved_models_info, R1_MOD_DIR / "r1_nested_bundle.joblib")

    return {"aggregate": agg_payload, "telemetry": telem_payload}


if __name__ == "__main__":
    out = run_r1_full_protocol_a(resume=True, n_boot=1000)
    print("R1_COMPLETE_OK | runtime_s:", out["telemetry"]["total_runtime_s"], "| peak_rss_gib:", out["telemetry"]["peak_python_rss_gib"])
