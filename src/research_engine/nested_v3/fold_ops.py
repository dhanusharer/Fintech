"""
src/research_engine/nested_v3/fold_ops.py
Strictly fold-isolated feature pruning and Module N / Module O construction.
INVARIANT: Outer (or inner) validation labels NEVER influence pruning thresholds,
variance/correlation masks, unsupervised scalers/PCA/KMeans/IsolationForest,
categorical Laplace encodings, or bipartite counterparty neighbour risk.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import RobustScaler

from src.research_engine.config import (
    FORBIDDEN_DEMOGRAPHIC_COLS,
    FORBIDDEN_TARGET_OR_LEAKAGE_COLS,
    RANDOM_SEED,
)


def fold_strict_prune(
    X_tr_df: pd.DataFrame,
    candidate_cols: Sequence[str],
    *,
    protected_cols: Sequence[str] = (),
    corr_threshold: float = 0.992,
    sample_n: int = 25000,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """
    Fit constant-feature and collinearity filters strictly on training fold rows `X_tr_df`.
    Zero access to any validation account features or labels.
    """
    prot_set = set(protected_cols)
    cols = [c for c in candidate_cols if c not in FORBIDDEN_TARGET_OR_LEAKAGE_COLS and c not in FORBIDDEN_DEMOGRAPHIC_COLS]
    tr_mat = X_tr_df[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    stds = tr_mat.std()
    non_const = stds[stds > 1e-8].index.tolist()
    dropped_const = [c for c in cols if c not in set(non_const)]

    sample_df = tr_mat[non_const].sample(n=min(sample_n, len(tr_mat)), random_state=seed)
    corr = sample_df.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    dropped_coll = [col for col in upper.columns if col not in prot_set and any(upper[col] > corr_threshold)]
    kept_cols = [c for c in non_const if c not in set(dropped_coll)]

    return {
        "kept_cols": kept_cols,
        "dropped_constant": dropped_const,
        "dropped_collinear": dropped_coll,
        "train_rows_fit": int(len(X_tr_df)),
        "corr_threshold": float(corr_threshold),
    }


def _safe_inner_group_splits(y_tr: np.ndarray, groups_tr: np.ndarray, desired_splits: int = 4, seed: int = RANDOM_SEED) -> List[Tuple[np.ndarray, np.ndarray]]:
    pos_groups = len(set(groups_tr[y_tr == 1]))
    neg_groups = len(set(groups_tr[y_tr == 0]))
    n_splits = max(2, min(desired_splits, pos_groups, neg_groups))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y_tr)), y_tr, groups=groups_tr))


def _nested_laplace_encode_split(
    tr_cats: pd.Series,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    va_cats: pd.Series,
    *,
    prior: float,
    smoothing: float = 20.0,
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray]:
    tr_arr = tr_cats.astype(str).fillna("UNK").to_numpy()
    va_arr = va_cats.astype(str).fillna("UNK").to_numpy()
    tr_out = np.full(len(tr_arr), prior, dtype=np.float32)

    for itr, iva in inner_splits:
        tmp = pd.DataFrame({"k": tr_arr[itr], "y": y_tr[itr]})
        st = tmp.groupby("k")["y"].agg(["count", "sum"])
        m = ((st["sum"] + smoothing * prior) / (st["count"] + smoothing)).to_dict()
        tr_out[iva] = pd.Series(tr_arr[iva]).map(m).fillna(prior).to_numpy(dtype=np.float32)

    full_tmp = pd.DataFrame({"k": tr_arr, "y": y_tr})
    full_st = full_tmp.groupby("k")["y"].agg(["count", "sum"])
    full_m = ((full_st["sum"] + smoothing * prior) / (full_st["count"] + smoothing)).to_dict()
    va_out = pd.Series(va_arr).map(full_m).fillna(prior).to_numpy(dtype=np.float32)
    return tr_out, va_out


def build_fold_no_split(
    base_df: pd.DataFrame,
    num_cols: Sequence[str],
    edges_df: pd.DataFrame,
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    *,
    seed: int = RANDOM_SEED,
    smoothing_cp: float = 50.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Strictly isolate and compute Module N (25 unsupervised) + Module O (15 inner-OOF supervised)
    features using ONLY `tr_mask` rows & labels (`y_tr`, `groups_tr`), then transform `va_mask`.
    Neither `va_mask` features nor any `va_mask` labels ever touch fit state.
    """
    tr_mask = np.asarray(tr_mask, dtype=bool)
    va_mask = np.asarray(va_mask, dtype=bool)
    assert not np.any(tr_mask & va_mask), "Train and val masks overlap!"

    tr_groups_set = set(pd.Series(groups_tr).astype(str))
    if "customer_id" in base_df.columns:
        va_groups_set = set(base_df.loc[va_mask, "customer_id"].astype(str))
        assert len(tr_groups_set & va_groups_set) == 0, "Customer group overlap between tr_mask and va_mask!"

    X_all = base_df[list(num_cols)].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
    X_tr_raw = X_all[tr_mask]
    X_va_raw = X_all[va_mask]
    prior = float(np.mean(y_tr)) if len(y_tr) > 0 else 0.03

    # --- MODULE N (fitted strictly on X_tr_raw) ---
    imp = SimpleImputer(strategy="median")
    scl = RobustScaler(quantile_range=(5.0, 95.0))
    X_tr = np.clip(scl.fit_transform(imp.fit_transform(X_tr_raw)), -10.0, 10.0)
    X_va = np.clip(scl.transform(imp.transform(X_va_raw)), -10.0, 10.0)

    n_comp = min(16, max(2, X_tr.shape[1]), max(2, len(X_tr) - 1))
    pca = PCA(n_components=n_comp, random_state=seed)
    Z_tr = pca.fit_transform(X_tr)
    Z_va = pca.transform(X_va)

    rec_tr = np.sqrt(np.mean((X_tr - pca.inverse_transform(Z_tr)) ** 2, axis=1)).astype(np.float32)
    rec_va = np.sqrt(np.mean((X_va - pca.inverse_transform(Z_va)) ** 2, axis=1)).astype(np.float32)

    cov = np.cov(Z_tr, rowvar=False) + np.eye(n_comp) * 1e-3
    inv_cov = np.linalg.pinv(cov)
    mu_z = Z_tr.mean(axis=0)

    def _maha(Z: np.ndarray) -> np.ndarray:
        dz = Z - mu_z
        return np.sqrt(np.maximum(np.sum((dz @ inv_cov) * dz, axis=1), 0.0)).astype(np.float32)

    maha_tr = _maha(Z_tr)
    maha_va = _maha(Z_va)

    iforest = IsolationForest(
        n_estimators=100,
        max_samples=min(512, len(X_tr)),
        contamination="auto",
        random_state=seed,
        n_jobs=2,
    )
    iforest.fit(X_tr)
    if_tr = (-iforest.score_samples(X_tr)).astype(np.float32)
    if_va = (-iforest.score_samples(X_va)).astype(np.float32)

    k8 = min(8, max(2, len(Z_tr) // 4))
    k24 = min(24, max(2, len(Z_tr) // 4))
    km8 = MiniBatchKMeans(n_clusters=k8, batch_size=1024, random_state=seed, n_init=3).fit(Z_tr)
    km24 = MiniBatchKMeans(n_clusters=k24, batch_size=1024, random_state=seed, n_init=3).fit(Z_tr)

    d8_tr, d8_va = km8.transform(Z_tr).astype(np.float32), km8.transform(Z_va).astype(np.float32)
    d24_tr, d24_va = km24.transform(Z_tr).astype(np.float32), km24.transform(Z_va).astype(np.float32)
    c8_tr, c8_va = km8.predict(Z_tr), km8.predict(Z_va)
    c24_tr, c24_va = km24.predict(Z_tr), km24.predict(Z_va)

    def _assemble_mod_n(aids: pd.Series, rec: np.ndarray, maha: np.ndarray, ifs: np.ndarray, d8: np.ndarray, d24: np.ndarray, Z: np.ndarray) -> pd.DataFrame:
        out = pd.DataFrame({"account_id": aids.to_numpy()})
        out["mn_pca_recon_err"] = rec
        out["mn_mahalanobis_pca"] = maha
        out["mn_iforest_anomaly"] = ifs
        out["mn_km8_min_dist"] = d8.min(axis=1)
        out["mn_km8_mean_dist"] = d8.mean(axis=1)
        d8_sorted = np.sort(d8, axis=1)
        sec_col = d8_sorted[:, 1] if d8_sorted.shape[1] > 1 else d8_sorted[:, 0]
        out["mn_km8_dist_ratio"] = d8.min(axis=1) / np.maximum(sec_col, 1e-6)
        out["mn_km24_min_dist"] = d24.min(axis=1)
        out["mn_km24_mean_dist"] = d24.mean(axis=1)
        for pc in range(10):
            out[f"mn_pca_dim_{pc:02d}"] = Z[:, pc].astype(np.float32) if pc < Z.shape[1] else np.float32(0.0)
        for ci in range(7):
            out[f"mn_km8_dist_c{ci}"] = d8[:, ci] if ci < d8.shape[1] else np.float32(0.0)
        return out

    n_tr_df = _assemble_mod_n(base_df.loc[tr_mask, "account_id"], rec_tr, maha_tr, if_tr, d8_tr, d24_tr, Z_tr)
    n_va_df = _assemble_mod_n(base_df.loc[va_mask, "account_id"], rec_va, maha_va, if_va, d8_va, d24_va, Z_va)

    # --- MODULE O (nested inner-OOF strictly on tr_mask, full tr_mask map onto va_mask) ---
    inner_splits = _safe_inner_group_splits(y_tr, groups_tr, desired_splits=4, seed=seed)
    tr_aids = base_df.loc[tr_mask, "account_id"].to_numpy()
    va_aids = base_df.loc[va_mask, "account_id"].to_numpy()

    o_tr_df = pd.DataFrame({"account_id": tr_aids})
    o_va_df = pd.DataFrame({"account_id": va_aids})

    oof_sources = [
        ("mo_oof_branch", base_df.loc[tr_mask, "branch_code"], base_df.loc[va_mask, "branch_code"]),
        ("mo_oof_product", base_df.loc[tr_mask, "product_code"], base_df.loc[va_mask, "product_code"]),
        ("mo_oof_scheme", base_df.loc[tr_mask, "scheme_code"], base_df.loc[va_mask, "scheme_code"]),
        ("mo_oof_family", base_df.loc[tr_mask, "product_family"], base_df.loc[va_mask, "product_family"]),
        ("mo_oof_km8_cluster", pd.Series(c8_tr.astype(str)), pd.Series(c8_va.astype(str))),
        ("mo_oof_km24_cluster", pd.Series(c24_tr.astype(str)), pd.Series(c24_va.astype(str))),
    ]
    for fname, s_tr, s_va in oof_sources:
        enc_tr, enc_va = _nested_laplace_encode_split(
            s_tr, y_tr, groups_tr, s_va, prior=prior, smoothing=20.0, inner_splits=inner_splits
        )
        o_tr_df[fname] = enc_tr
        o_va_df[fname] = enc_va

    # Counterparty 1-hop neighbour risk strictly via inner-OOF on tr_mask -> full tr_mask on va_mask
    hr_thresh = max(prior * 2.0, prior + 0.04)

    def _score_cp(src_aids: np.ndarray, src_y: np.ndarray, tgt_aids: np.ndarray) -> pd.DataFrame:
        if edges_df.empty:
            return pd.DataFrame({"account_id": tgt_aids}).assign(
                mo_oof_cp_nbr_mean=prior,
                mo_oof_cp_nbr_max=prior,
                mo_oof_cp_nbr_min=prior,
                mo_oof_cp_nbr_weighted=prior,
                mo_oof_cp_high_risk_cnt=0.0,
            )
        src_df = pd.DataFrame({"account_id": src_aids, "y": src_y.astype(np.float64)})
        e_src = edges_df.merge(src_df, on="account_id", how="inner")
        cp_stats = e_src.groupby("counterparty_id")["y"].agg(["count", "sum"])
        e_tgt = edges_df[edges_df["account_id"].isin(set(tgt_aids.tolist()))].merge(cp_stats, on="counterparty_id", how="left")
        if len(e_tgt) == 0:
            return pd.DataFrame({"account_id": tgt_aids}).assign(
                mo_oof_cp_nbr_mean=prior,
                mo_oof_cp_nbr_max=prior,
                mo_oof_cp_nbr_min=prior,
                mo_oof_cp_nbr_weighted=prior,
                mo_oof_cp_high_risk_cnt=0.0,
            )
        cnt = e_tgt["count"].fillna(0.0).to_numpy(dtype=np.float64)
        s_y = e_tgt["sum"].fillna(0.0).to_numpy(dtype=np.float64)
        cp_rate = (s_y + smoothing_cp * prior) / (cnt + smoothing_cp)
        log_w = np.log1p(np.maximum(e_tgt["vol"].to_numpy(dtype=np.float64), 0.0))
        e_tgt["cp_oof_rate"] = cp_rate
        e_tgt["w_cp_oof_rate"] = cp_rate * log_w
        e_tgt["log_w"] = log_w
        e_tgt["is_hr"] = (cp_rate > hr_thresh).astype(np.float64)
        nbr = e_tgt.groupby("account_id", as_index=False).agg(
            mo_oof_cp_nbr_mean=("cp_oof_rate", "mean"),
            mo_oof_cp_nbr_max=("cp_oof_rate", "max"),
            mo_oof_cp_nbr_min=("cp_oof_rate", "min"),
            w_sum=("w_cp_oof_rate", "sum"),
            w_tot=("log_w", "sum"),
            mo_oof_cp_high_risk_cnt=("is_hr", "sum"),
        )
        nbr["mo_oof_cp_nbr_weighted"] = nbr["w_sum"] / np.maximum(nbr["w_tot"], 1e-6)
        return nbr[["account_id", "mo_oof_cp_nbr_mean", "mo_oof_cp_nbr_max", "mo_oof_cp_nbr_min", "mo_oof_cp_nbr_weighted", "mo_oof_cp_high_risk_cnt"]]

    cp_tr_parts = [_score_cp(tr_aids[itr], y_tr[itr], tr_aids[iva]) for itr, iva in inner_splits]
    cp_tr_df = pd.concat(cp_tr_parts, ignore_index=True).drop_duplicates(subset=["account_id"])
    cp_va_df = _score_cp(tr_aids, y_tr, va_aids)

    def _finalize_o(o_df: pd.DataFrame, cp_df: pd.DataFrame) -> pd.DataFrame:
        out = o_df.merge(cp_df, on="account_id", how="left")
        for col in ["mo_oof_cp_nbr_mean", "mo_oof_cp_nbr_max", "mo_oof_cp_nbr_min", "mo_oof_cp_nbr_weighted"]:
            out[col] = out[col].fillna(prior)
        out["mo_oof_cp_high_risk_cnt"] = out["mo_oof_cp_high_risk_cnt"].fillna(0.0)
        out["mo_oof_branch_x_cp_nbr"] = (out["mo_oof_branch"] * out["mo_oof_cp_nbr_weighted"]).astype(np.float32)
        out["mo_oof_branch_minus_prior"] = (out["mo_oof_branch"] - prior).astype(np.float32)
        out["mo_oof_cp_nbr_minus_prior"] = (out["mo_oof_cp_nbr_weighted"] - prior).astype(np.float32)
        out["mo_oof_composite_prior"] = (
            0.35 * out["mo_oof_branch"] + 0.45 * out["mo_oof_cp_nbr_weighted"] + 0.20 * out["mo_oof_km24_cluster"]
        ).astype(np.float32)
        return out

    o_tr_final = _finalize_o(o_tr_df, cp_tr_df)
    o_va_final = _finalize_o(o_va_df, cp_va_df)

    tr_merged = n_tr_df.merge(o_tr_final, on="account_id", how="inner")
    va_merged = n_va_df.merge(o_va_final, on="account_id", how="inner")
    for df_out in (tr_merged, va_merged):
        for c in df_out.columns:
            if c != "account_id":
                df_out[c] = df_out[c].astype(np.float32)

    prov = {
        "tr_rows": int(len(tr_merged)),
        "va_rows": int(len(va_merged)),
        "tr_positives": int(y_tr.sum()),
        "prior": round(prior, 6),
        "inner_splits_used": len(inner_splits),
        "n_cols": [c for c in tr_merged.columns if c.startswith("mn_")],
        "o_cols": [c for c in tr_merged.columns if c.startswith("mo_")],
        "va_labels_accessed": False,
        "customer_group_overlap": 0,
    }
    return tr_merged, va_merged, prov
