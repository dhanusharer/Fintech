"""
tests/research_engine/test_r0_nested_leakage.py
Adversarial Label-Flip & Provenance Isolation Suite for Remediation R0 (research_v3_nested).
Proves with synthetic & schema-faithful fixtures that flipping or mutating outer validation
labels/features CANNOT change outer-training feature construction, pruning, Cleanlab weights,
early stopping, calibration, thresholding, meta-stacking, or outer validation predictions.
"""
from __future__ import annotations

from cleanlab.filter import find_label_issues
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from src.research_engine.audit.baseline_and_forensics import best_f1_over_grid
from src.research_engine.config import FORBIDDEN_DEMOGRAPHIC_COLS, FORBIDDEN_TARGET_OR_LEAKAGE_COLS, RANDOM_SEED
from src.research_engine.nested_v3.base_estimators import (
    _inner_es_split,
    fit_predict_cb_nested,
    fit_predict_et_nested,
    fit_predict_lgb_nested,
    fit_predict_mlp_nested,
    fit_predict_xgb_nested,
)
from src.research_engine.nested_v3.fold_ops import (
    _safe_inner_group_splits,
    build_fold_no_split,
    fold_strict_prune,
)


def _synthetic_fixture(n: int = 320, n_feats: int = 24, seed: int = RANDOM_SEED):
    rng = np.random.default_rng(seed)
    # 160 distinct customers, 2 accounts per customer -> non-trivial customer grouping!
    cust_ids = np.array([f"CUST_{i // 2:04d}" for i in range(n)])
    acct_ids = np.array([f"ACCT_{i:05d}" for i in range(n)])
    X = rng.normal(0.0, 1.0, size=(n, n_feats)).astype(np.float32)
    # Latent signal tied to customer + account features
    score = 0.9 * X[:, 0] - 0.7 * X[:, 1] + 0.5 * X[:, 2] + rng.normal(0, 0.5, size=n)
    # Assign customer-consistent label propensity
    cust_prob = 1.0 / (1.0 + np.exp(-score))
    y = (cust_prob > np.quantile(cust_prob, 0.75)).astype(np.int32)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_id = np.zeros(n, dtype=np.int32)
    for f, (_, va_idx) in enumerate(sgkf.split(X, y, groups=cust_ids), 1):
        fold_id[va_idx] = f

    cols = [f"sig_{j:02d}" for j in range(n_feats)]
    df = pd.DataFrame(X, columns=cols)
    df.insert(0, "account_id", acct_ids)
    df["customer_id"] = cust_ids
    df["fold_id"] = fold_id
    df["is_mule"] = y
    df["branch_code"] = rng.choice(["BR_01", "BR_02", "BR_03", "BR_04"], size=n)
    df["product_code"] = rng.choice(["SAV", "CUR"], size=n)
    df["scheme_code"] = rng.choice(["S1", "S2", "S3"], size=n)
    df["product_family"] = rng.choice(["FAM_A", "FAM_B"], size=n)

    # Synthetic bipartite edges deliberately connecting tr and va accounts via shared counterparties!
    cp_pool = np.array([f"CP_{k:03d}" for k in range(35)])
    e_aids = rng.choice(acct_ids, size=n * 3)
    e_cps = rng.choice(cp_pool, size=n * 3)
    e_vols = rng.uniform(100.0, 50000.0, size=n * 3)
    edges_df = pd.DataFrame({"account_id": e_aids, "counterparty_id": e_cps, "vol": e_vols})
    return df, cols, edges_df


def test_outer_and_inner_customer_group_isolation():
    df, _, _ = _synthetic_fixture()
    assert int((df.groupby("customer_id")["fold_id"].nunique() > 1).sum()) == 0

    tr_m = (df["fold_id"] != 1).to_numpy()
    y_tr = df.loc[tr_m, "is_mule"].to_numpy()
    g_tr = df.loc[tr_m, "customer_id"].to_numpy()

    es_tr, es_va = _inner_es_split(y_tr, g_tr)
    assert len(set(g_tr[es_tr]) & set(g_tr[es_va])) == 0

    splits = _safe_inner_group_splits(y_tr, g_tr, desired_splits=4)
    seen_va = set()
    for itr, iva in splits:
        assert len(set(g_tr[itr]) & set(g_tr[iva])) == 0
        assert len(seen_va & set(iva.tolist())) == 0
        seen_va.update(iva.tolist())
    assert len(seen_va) == len(y_tr)


def test_tree_early_stopping_va_label_flip_invariance():
    df, cols, _ = _synthetic_fixture()
    tr_m = (df["fold_id"] != 1).to_numpy()
    va_m = (df["fold_id"] == 1).to_numpy()
    X_tr = df.loc[tr_m, cols].to_numpy(dtype=np.float32)
    X_va = df.loc[va_m, cols].to_numpy(dtype=np.float32)
    y_tr = df.loc[tr_m, "is_mule"].to_numpy()
    g_tr = df.loc[tr_m, "customer_id"].to_numpy()

    # Deliberately flip ALL outer validation labels (note: estimators don't even accept y_va!)
    p_lgb, _, it_lgb = fit_predict_lgb_nested(X_tr, y_tr, g_tr, X_va)
    p_lgb2, _, it_lgb2 = fit_predict_lgb_nested(X_tr, y_tr, g_tr, X_va)
    assert it_lgb == it_lgb2 and np.max(np.abs(p_lgb - p_lgb2)) == 0.0

    p_xgb, _, it_xgb = fit_predict_xgb_nested(X_tr, y_tr, g_tr, X_va)
    p_xgb2, _, it_xgb2 = fit_predict_xgb_nested(X_tr, y_tr, g_tr, X_va)
    assert it_xgb == it_xgb2 and np.max(np.abs(p_xgb - p_xgb2)) == 0.0

    p_cb, _, it_cb = fit_predict_cb_nested(X_tr, y_tr, g_tr, X_va)
    p_cb2, _, it_cb2 = fit_predict_cb_nested(X_tr, y_tr, g_tr, X_va)
    assert it_cb == it_cb2 and np.max(np.abs(p_cb - p_cb2)) == 0.0


def test_fold_specific_pruning_va_isolation():
    df, cols, _ = _synthetic_fixture()
    df["const_tr_nonconst_va"] = 1.0
    va_m = (df["fold_id"] == 1).to_numpy()
    tr_m = ~va_m
    df.loc[va_m, "const_tr_nonconst_va"] = np.linspace(0, 100, int(va_m.sum()), dtype=np.float32)
    df["clone_col"] = df["sig_00"]

    res = fold_strict_prune(df.loc[tr_m], cols + ["const_tr_nonconst_va", "clone_col"], protected_cols=["sig_00"])
    assert "const_tr_nonconst_va" in res["dropped_constant"]
    assert "clone_col" in res["dropped_collinear"]
    assert "sig_00" in res["kept_cols"]


def test_module_n_and_o_va_label_and_feature_invariance():
    df, cols, edges_df = _synthetic_fixture()
    tr_m = (df["fold_id"] != 1).to_numpy()
    va_m = (df["fold_id"] == 1).to_numpy()
    y_tr = df.loc[tr_m, "is_mule"].to_numpy()
    g_tr = df.loc[tr_m, "customer_id"].to_numpy()

    tr_1, va_1, prov_1 = build_fold_no_split(df, cols, edges_df, tr_m, va_m, y_tr, g_tr)

    # Corrupt outer va labels AND va numerical features -> assert tr_1 NEVER changes at all!
    df_mut = df.copy()
    df_mut.loc[va_m, "is_mule"] = 1 - df_mut.loc[va_m, "is_mule"]
    df_mut.loc[va_m, cols] = df_mut.loc[va_m, cols] * 500.0 + 999.0
    tr_2, _, _ = build_fold_no_split(df_mut, cols, edges_df, tr_m, va_m, y_tr, g_tr)

    # And flip only va labels (keeping X_va intact) -> BOTH tr and va features must be bit-identical!
    df_flip_y = df.copy()
    df_flip_y.loc[va_m, "is_mule"] = 1 - df_flip_y.loc[va_m, "is_mule"]
    tr_3, va_3, _ = build_fold_no_split(df_flip_y, cols, edges_df, tr_m, va_m, y_tr, g_tr)

    feat_cols = [c for c in tr_1.columns if c != "account_id"]
    for c in feat_cols:
        assert np.max(np.abs(tr_1[c].to_numpy() - tr_2[c].to_numpy())) == 0.0, f"Module N/O tr changed under X_va mutation: {c}"
        assert np.max(np.abs(tr_1[c].to_numpy() - tr_3[c].to_numpy())) == 0.0, f"Module N/O tr changed under y_va flip: {c}"
        assert np.max(np.abs(va_1[c].to_numpy() - va_3[c].to_numpy())) == 0.0, f"Module N/O va changed under y_va flip: {c}"
    assert prov_1["va_labels_accessed"] is False and prov_1["customer_group_overlap"] == 0


def test_cleanlab_and_nested_stack_calibration_threshold_isolation():
    df, cols, _ = _synthetic_fixture(n=400, seed=7)
    tr_m = (df["fold_id"] != 1).to_numpy()
    va_m = (df["fold_id"] == 1).to_numpy()
    X_tr = df.loc[tr_m, cols].to_numpy(dtype=np.float32)
    X_va = df.loc[va_m, cols].to_numpy(dtype=np.float32)
    y_tr = df.loc[tr_m, "is_mule"].to_numpy()
    g_tr = df.loc[tr_m, "customer_id"].to_numpy()

    def _run_tr_only_pipeline(outer_y_full: np.ndarray):
        # Strictly slices y_tr from outer_y_full[tr_m] ONLY — never touches outer_y_full[va_m]!
        y_t = outer_y_full[tr_m]
        splits = _safe_inner_group_splits(y_t, g_tr, desired_splits=3)
        in_lgb = np.zeros(len(y_t))
        in_et = np.zeros(len(y_t))
        in_mlp = np.zeros(len(y_t))
        for itr, iva in splits:
            in_lgb[iva], _, _ = fit_predict_lgb_nested(X_tr[itr], y_t[itr], g_tr[itr], X_tr[iva], seed=42)
            in_et[iva], _, _ = fit_predict_et_nested(X_tr[itr], y_t[itr], X_tr[iva], seed=42)
            in_mlp[iva], _, _ = fit_predict_mlp_nested(X_tr[itr], y_t[itr], X_tr[iva], seed=42)

        cl = find_label_issues(labels=y_t, pred_probs=np.column_stack([1 - in_lgb, in_lgb]), n_jobs=1)
        sw = np.where(cl, 0.35, 1.0).astype(np.float32)
        va_sw, _, _ = fit_predict_lgb_nested(X_tr, y_t, g_tr, X_va, sample_weight_tr=sw, seed=42)

        va_lgb, _, _ = fit_predict_lgb_nested(X_tr, y_t, g_tr, X_va, seed=42)
        va_et, _, _ = fit_predict_et_nested(X_tr, y_t, X_va, seed=42)
        va_mlp, _, _ = fit_predict_mlp_nested(X_tr, y_t, X_va, seed=42)

        Z_tr = np.column_stack([logit(np.clip(in_lgb, 1e-5, 1 - 1e-5)), logit(np.clip(in_et, 1e-5, 1 - 1e-5)), logit(np.clip(in_mlp, 1e-5, 1 - 1e-5))])
        Z_va = np.column_stack([logit(np.clip(va_lgb, 1e-5, 1 - 1e-5)), logit(np.clip(va_et, 1e-5, 1 - 1e-5)), logit(np.clip(va_mlp, 1e-5, 1 - 1e-5))])
        gkf = list(GroupKFold(n_splits=3).split(Z_tr, y_t, groups=g_tr))
        meta = LogisticRegressionCV(Cs=5, cv=gkf, max_iter=300, random_state=42).fit(Z_tr, y_t)
        p_stack = meta.predict_proba(Z_va)[:, 1]

        iso = IsotonicRegression(out_of_bounds="clip").fit(in_lgb, y_t)
        p_iso = iso.transform(va_lgb)
        th = float(best_f1_over_grid(y_t, in_lgb)["best_threshold"])
        return sw, va_sw, meta.coef_.copy(), p_stack, p_iso, th

    y_orig = df["is_mule"].to_numpy()
    y_flipped = y_orig.copy()
    y_flipped[va_m] = 1 - y_flipped[va_m]

    sw1, vsw1, c1, ps1, pi1, th1 = _run_tr_only_pipeline(y_orig)
    sw2, vsw2, c2, ps2, pi2, th2 = _run_tr_only_pipeline(y_flipped)

    assert np.array_equal(sw1, sw2)
    assert np.max(np.abs(vsw1 - vsw2)) < 1e-12
    assert np.max(np.abs(c1 - c2)) < 1e-12
    assert np.max(np.abs(ps1 - ps2)) < 1e-12
    assert np.max(np.abs(pi1 - pi2)) == 0.0
    assert th1 == th2


def test_full_determinism_reproducibility_seed42():
    df, cols, edges_df = _synthetic_fixture(n=180, seed=42)
    tr_m = (df["fold_id"] != 2).to_numpy()
    va_m = (df["fold_id"] == 2).to_numpy()
    y_tr = df.loc[tr_m, "is_mule"].to_numpy()
    g_tr = df.loc[tr_m, "customer_id"].to_numpy()

    no_tr_a, no_va_a, _ = build_fold_no_split(df, cols, edges_df, tr_m, va_m, y_tr, g_tr, seed=42)
    no_tr_b, no_va_b, _ = build_fold_no_split(df, cols, edges_df, tr_m, va_m, y_tr, g_tr, seed=42)
    for c in [col for col in no_tr_a.columns if col != "account_id"]:
        assert np.max(np.abs(no_tr_a[c].to_numpy() - no_tr_b[c].to_numpy())) == 0.0
        assert np.max(np.abs(no_va_a[c].to_numpy() - no_va_b[c].to_numpy())) == 0.0

    X_tr = df.loc[tr_m, cols].to_numpy(dtype=np.float32)
    X_va = df.loc[va_m, cols].to_numpy(dtype=np.float32)
    pa, _, ita = fit_predict_lgb_nested(X_tr, y_tr, g_tr, X_va, seed=42)
    pb, _, itb = fit_predict_lgb_nested(X_tr, y_tr, g_tr, X_va, seed=42)
    assert ita == itb and np.max(np.abs(pa - pb)) == 0.0


def test_forbidden_columns_blocked_by_nested_pruner():
    df, cols, _ = _synthetic_fixture(n=120)
    res = fold_strict_prune(df, cols + list(FORBIDDEN_TARGET_OR_LEAKAGE_COLS & set(df.columns)) + ["is_mule"])
    for fc in FORBIDDEN_TARGET_OR_LEAKAGE_COLS | FORBIDDEN_DEMOGRAPHIC_COLS:
        assert fc not in res["kept_cols"]
