"""
src/research_engine/feature_engineering/mod_n_o_fold_isolated.py
Modules N (~25 unsupervised fold-isolated features) & O (~15 nested inner-OOF supervised encodings).
STRICT INVARIANT: Fitted strictly inside each training fold tr_idx! Validation fold va_idx
and test_accounts never contribute labels, centroids, PCA axes, or scalers to training.
"""
from __future__ import annotations

from datetime import datetime, timezone
import gc
from pathlib import Path
from typing import Any, Dict, List, Tuple
import duckdb
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import RobustScaler

from src.research_engine.config import ACCOUNTS_ADD_PATH, ACCOUNTS_PATH, GRAPH_V1_DIR, RANDOM_SEED
from src.research_engine.feature_engineering.manifest import FeatureSpec


def _laplace_encode_series(tr_cats: pd.Series, tr_y: np.ndarray, tr_groups: np.ndarray, te_cats: pd.Series, prior: float, smoothing: float = 20.0) -> Tuple[np.ndarray, np.ndarray]:
    """Compute nested 4-fold StratifiedGroupKFold OOF target encoding on tr, and full tr mapping on te."""
    tr_out = np.full(len(tr_cats), prior, dtype=np.float32)
    inner_cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=RANDOM_SEED)
    cats_arr = tr_cats.astype(str).fillna("UNK").to_numpy()
    te_arr = te_cats.astype(str).fillna("UNK").to_numpy()

    for itr, iva in inner_cv.split(np.zeros(len(tr_y)), tr_y, groups=tr_groups):
        df_tmp = pd.DataFrame({"k": cats_arr[itr], "y": tr_y[itr]})
        stats = df_tmp.groupby("k")["y"].agg(["count", "sum"])
        enc_map = ((stats["sum"] + smoothing * prior) / (stats["count"] + smoothing)).to_dict()
        tr_out[iva] = pd.Series(cats_arr[iva]).map(enc_map).fillna(prior).to_numpy(dtype=np.float32)

    df_full = pd.DataFrame({"k": cats_arr, "y": tr_y})
    full_stats = df_full.groupby("k")["y"].agg(["count", "sum"])
    full_map = ((full_stats["sum"] + smoothing * prior) / (full_stats["count"] + smoothing)).to_dict()
    te_out = pd.Series(te_arr).map(full_map).fillna(prior).to_numpy(dtype=np.float32)
    return tr_out, te_out


def compute_fold_n_o_features(
    full_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    test_ids: List[str],
    out_dir: Path,
    *,
    shared_ip_parquet: Path | None = None,
) -> List[Dict[str, Any]]:
    """
    Generate per-fold Parquet files (`fold_1.parquet`..`fold_5.parquet`) storing strictly
    fold-isolated Module N (Unsupervised anomalies) & Module O (Supervised inner-OOF encodings)
    for all train + test accounts in `full_df`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    accts_meta = pd.read_parquet(ACCOUNTS_PATH, columns=["account_id", "branch_code", "product_code", "product_family"])
    accts_add = pd.read_parquet(ACCOUNTS_ADD_PATH, columns=["account_id", "scheme_code"])

    base = full_df.merge(accts_meta, on="account_id", how="left").merge(accts_add, on="account_id", how="left")
    base = base.merge(folds_df[["account_id", "customer_id", "is_mule", "fold_id"]], on="account_id", how="left")

    # Select clean numeric feature matrix for Module N unsupervised models
    excluded_non_feat = {"account_id", "branch_code", "product_code", "product_family", "scheme_code", "customer_id", "is_mule", "fold_id"}
    num_cols = [c for c in base.columns if c not in excluded_non_feat and pd.api.types.is_numeric_dtype(base[c])]
    X_raw = base[num_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)

    train_mask = base["fold_id"].notna().to_numpy()
    test_mask = base["account_id"].isin(set(test_ids)).to_numpy()

    # Load verified bipartite edges once for fold-strict OOF counterparty neighbour risk (Module O)
    con = duckdb.connect()
    edges_p = (GRAPH_V1_DIR / "edges.parquet").as_posix()
    valid_aids = base["account_id"].tolist()
    edges_df = con.execute(
        f"""
        SELECT account_id, counterparty_id, gross_amount::DOUBLE AS vol
        FROM read_parquet('{edges_p}')
        """
    ).df()
    con.close()
    aid_set = set(valid_aids)
    edges_df = edges_df[edges_df["account_id"].isin(aid_set)].copy()

    fold_records: List[Dict[str, Any]] = []
    manifest_specs: List[FeatureSpec] = []

    for fold in sorted(base.loc[train_mask, "fold_id"].astype(int).unique().tolist()):
        tr_m = (base["fold_id"] != fold).to_numpy() & train_mask
        va_m = (base["fold_id"] == fold).to_numpy()
        eval_m = va_m | test_mask  # validation fold + test accounts receive strict train-only params

        X_tr_raw = X_raw[tr_m]
        y_tr = base.loc[tr_m, "is_mule"].to_numpy(dtype=np.int32)
        g_tr = base.loc[tr_m, "customer_id"].astype(str).to_numpy()
        prior = float(np.mean(y_tr))

        # --- MODULE N (25 Unsupervised Features fitted strictly on tr_m) ---
        imp = SimpleImputer(strategy="median")
        scl = RobustScaler(quantile_range=(5.0, 95.0))
        X_tr = np.clip(scl.fit_transform(imp.fit_transform(X_tr_raw)), -10.0, 10.0)
        X_all_clean = np.clip(scl.transform(imp.transform(X_raw)), -10.0, 10.0)

        n_comp = min(16, max(2, X_tr.shape[1]))
        pca = PCA(n_components=n_comp, random_state=RANDOM_SEED)
        Z_tr = pca.fit_transform(X_tr)
        Z_all = pca.transform(X_all_clean)
        X_all_rec = pca.inverse_transform(Z_all)
        rec_err = np.sqrt(np.mean((X_all_clean - X_all_rec) ** 2, axis=1)).astype(np.float32)

        # Regularized Mahalanobis distance wrt train distribution
        cov = np.cov(Z_tr, rowvar=False) + np.eye(n_comp) * 1e-3
        inv_cov = np.linalg.pinv(cov)
        mu_z = Z_tr.mean(axis=0)
        diff_z = Z_all - mu_z
        maha = np.sqrt(np.maximum(np.sum((diff_z @ inv_cov) * diff_z, axis=1), 0.0)).astype(np.float32)

        # Isolation Forest (subsampled cleanly at max_samples=512 on train fold)
        iforest = IsolationForest(n_estimators=100, max_samples=min(512, len(X_tr)), contamination="auto", random_state=RANDOM_SEED, n_jobs=4)
        iforest.fit(X_tr)
        if_score = (-iforest.score_samples(X_all_clean)).astype(np.float32)

        # K-Means behavioural clusters (k=8 and k=24)
        km8 = MiniBatchKMeans(n_clusters=8, batch_size=1024, random_state=RANDOM_SEED, n_init=3)
        km8.fit(Z_tr)
        d8 = km8.transform(Z_all).astype(np.float32)
        c8_lbl = km8.predict(Z_all)

        km24 = MiniBatchKMeans(n_clusters=24, batch_size=1024, random_state=RANDOM_SEED, n_init=3)
        km24.fit(Z_tr)
        d24 = km24.transform(Z_all).astype(np.float32)
        c24_lbl = km24.predict(Z_all)

        mod_n_df = pd.DataFrame({"account_id": base["account_id"]})
        mod_n_df["mn_pca_recon_err"] = rec_err
        mod_n_df["mn_mahalanobis_pca"] = maha
        mod_n_df["mn_iforest_anomaly"] = if_score
        mod_n_df["mn_km8_min_dist"] = d8.min(axis=1)
        mod_n_df["mn_km8_mean_dist"] = d8.mean(axis=1)
        mod_n_df["mn_km8_dist_ratio"] = d8.min(axis=1) / np.maximum(np.sort(d8, axis=1)[:, 1], 1e-6)
        mod_n_df["mn_km24_min_dist"] = d24.min(axis=1)
        mod_n_df["mn_km24_mean_dist"] = d24.mean(axis=1)
        for pc in range(min(10, n_comp)):
            mod_n_df[f"mn_pca_dim_{pc:02d}"] = Z_all[:, pc].astype(np.float32)
        for ci in range(min(7, 8)):
            mod_n_df[f"mn_km8_dist_c{ci}"] = d8[:, ci]

        # --- MODULE O (15 Supervised Fold-Isolated Nested Inner-OOF Features) ---
        mod_o_df = pd.DataFrame({"account_id": base["account_id"]})
        oof_sources = {
            "mo_oof_branch": base["branch_code"],
            "mo_oof_product": base["product_code"],
            "mo_oof_scheme": base["scheme_code"],
            "mo_oof_family": base["product_family"],
            "mo_oof_km8_cluster": pd.Series(c8_lbl.astype(str), index=base.index),
            "mo_oof_km24_cluster": pd.Series(c24_lbl.astype(str), index=base.index),
        }
        for fname, ser in oof_sources.items():
            tr_enc, eval_enc = _laplace_encode_series(
                ser.iloc[tr_m], y_tr, g_tr, ser.iloc[eval_m], prior=prior, smoothing=20.0
            )
            arr = np.full(len(base), prior, dtype=np.float32)
            arr[tr_m] = tr_enc
            arr[eval_m] = eval_enc
            mod_o_df[fname] = arr

        # Strict Fold-Isolated Nested 4-Fold Inner-OOF 1-Hop Counterparty Neighbour Risk (zero LOO self-subtraction!)
        smoothing_cp = 50.0
        hr_thresh = max(prior * 2.0, prior + 0.04)

        def _score_cp_targets(src_aids: np.ndarray, src_y: np.ndarray, tgt_aids: np.ndarray) -> pd.DataFrame:
            src_df = pd.DataFrame({"account_id": src_aids, "y": src_y.astype(np.float64)})
            e_src = edges_df.merge(src_df, on="account_id", how="inner")
            cp_stats = e_src.groupby("counterparty_id")["y"].agg(["count", "sum"])
            tgt_set = set(tgt_aids.tolist())
            e_tgt = edges_df[edges_df["account_id"].isin(tgt_set)].merge(cp_stats, on="counterparty_id", how="left")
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
            acct_nbr = e_tgt.groupby("account_id", as_index=False).agg(
                mo_oof_cp_nbr_mean=("cp_oof_rate", "mean"),
                mo_oof_cp_nbr_max=("cp_oof_rate", "max"),
                mo_oof_cp_nbr_min=("cp_oof_rate", "min"),
                w_sum=("w_cp_oof_rate", "sum"),
                w_tot=("log_w", "sum"),
                mo_oof_cp_high_risk_cnt=("is_hr", "sum"),
            )
            acct_nbr["mo_oof_cp_nbr_weighted"] = acct_nbr["w_sum"] / np.maximum(acct_nbr["w_tot"], 1e-6)
            return acct_nbr[["account_id", "mo_oof_cp_nbr_mean", "mo_oof_cp_nbr_max", "mo_oof_cp_nbr_min", "mo_oof_cp_nbr_weighted", "mo_oof_cp_high_risk_cnt"]]

        tr_aids = base.loc[tr_m, "account_id"].to_numpy()
        eval_aids = base.loc[eval_m, "account_id"].to_numpy()
        inner_cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=RANDOM_SEED)
        cp_chunks: List[pd.DataFrame] = []
        for itr, iva in inner_cv.split(np.zeros(len(y_tr)), y_tr, groups=g_tr):
            cp_chunks.append(_score_cp_targets(tr_aids[itr], y_tr[itr], tr_aids[iva]))
        cp_chunks.append(_score_cp_targets(tr_aids, y_tr, eval_aids))
        cp_all_df = pd.concat(cp_chunks, ignore_index=True).drop_duplicates(subset=["account_id"])

        mod_o_df = mod_o_df.merge(cp_all_df, on="account_id", how="left")
        for col_cp in ["mo_oof_cp_nbr_mean", "mo_oof_cp_nbr_max", "mo_oof_cp_nbr_min", "mo_oof_cp_nbr_weighted"]:
            mod_o_df[col_cp] = mod_o_df[col_cp].fillna(prior)
        mod_o_df["mo_oof_cp_high_risk_cnt"] = mod_o_df["mo_oof_cp_high_risk_cnt"].fillna(0.0)
        mod_o_df["mo_oof_branch_x_cp_nbr"] = (mod_o_df["mo_oof_branch"] * mod_o_df["mo_oof_cp_nbr_weighted"]).astype(np.float32)
        mod_o_df["mo_oof_branch_minus_prior"] = (mod_o_df["mo_oof_branch"] - prior).astype(np.float32)
        mod_o_df["mo_oof_cp_nbr_minus_prior"] = (mod_o_df["mo_oof_cp_nbr_weighted"] - prior).astype(np.float32)
        mod_o_df["mo_oof_composite_prior"] = (0.35 * mod_o_df["mo_oof_branch"] + 0.45 * mod_o_df["mo_oof_cp_nbr_weighted"] + 0.20 * mod_o_df["mo_oof_km24_cluster"]).astype(np.float32)

        merged_no = mod_n_df.merge(mod_o_df, on="account_id", how="inner")
        for c in merged_no.columns:
            if c != "account_id":
                merged_no[c] = merged_no[c].astype(np.float32)

        fold_file = out_dir / f"fold_{fold}.parquet"
        merged_no.to_parquet(fold_file, index=False)
        fold_records.append({"fold": fold, "file": str(fold_file), "rows": len(merged_no), "cols": len(merged_no.columns) - 1})

        if fold == 1:
            for c in merged_no.columns:
                if c != "account_id":
                    mod_lbl = "N_Unsupervised_Anomalies" if c.startswith("mn_") else "O_OOF_Supervised"
                    manifest_specs.append(
                        FeatureSpec(
                            feature_name=c,
                            module=mod_lbl,
                            formula=f"Fold-strict fit ({c})",
                            description=f"Strictly fold-isolated {mod_lbl} feature: {c}",
                            input_columns="tr_idx_features_and_labels",
                            source_table="per_fold_train_only",
                            behavioural_pattern="anomaly_or_fold_safe_prior",
                            leakage_risk="FOLD_ISOLATED_VERIFIED",
                        )
                    )
        del mod_n_df, mod_o_df, merged_no, cp_all_df, cp_chunks
        gc.collect()
    return fold_records
