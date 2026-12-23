"""
src/fih26_engine/tests_leakage_and_compliance.py
Adversarial leakage, identity isolation, federated D2 compliance,
post-snapshot inclusion, and protected legacy SHA-256 verification tests.
"""
from __future__ import annotations

import json
import pandas as pd

from src.fih26_engine.config import (
    BANNED_DIRECT_ACCOUNT_FEATURES,
    D1_ROOT,
    FEATURES_DIR,
    OUTPUT_DIR,
)
from src.fih26_engine.manifest_and_guards import audit_feature_columns, verify_protected_artifacts


def run_all_tests() -> None:
    print("=== RUNNING ADVERSARIAL LEAKAGE & COMPLIANCE TESTS ===")

    # 1. Protected 11 legacy SHA-256 hashes
    rep = verify_protected_artifacts(save_report=True)
    assert rep["all_match"], "Legacy protected SHA-256 mismatch!"
    print(f"  [PASS] 1. Protected legacy artifacts: {rep['matched']}/{rep['total']} SHA-256 match")

    # 2. Identity cluster fold isolation & post-snapshot preservation
    mf_p = FEATURES_DIR / "account_master_folds.parquet"
    assert mf_p.exists(), f"Missing {mf_p}"
    mf = pd.read_parquet(mf_p)
    max_f = int(mf.groupby("identity_cluster_id")["fold_id"].nunique().max())
    assert max_f == 1, f"Cross-fold identity leakage! max_folds={max_f}"
    n_sub = int(mf["in_d1_sub"].sum())
    assert n_sub == 1_151_692, f"Expected 1,151,692 D1 sub rows, got {n_sub}"
    n_post_sub = int(((mf["is_post_snapshot"] == 1) & (mf["in_d1_sub"] == 1)).sum())
    assert n_post_sub == 60_418, f"Post-snapshot accounts dropped! got {n_post_sub}"
    print(f"  [PASS] 2. Identity cluster isolation (max_folds=1) & post-snapshot preservation ({n_post_sub:,} rows)")

    # 3. Static feature matrix banned-column audit
    st_p = FEATURES_DIR / "static_account_customer_features.parquet"
    if st_p.exists():
        st_cols = list(pd.read_parquet(st_p, columns=None).columns)
        audit_feature_columns(st_cols, mode="D1_GLOBAL")
        print(f"  [PASS] 3. Static features banned-column audit ({len(st_cols)} cols, 0 banned)")

    # 4. Identity/Device matrix federated D2 separation audit
    id_p = FEATURES_DIR / "identity_device_graph_features.parquet"
    if id_p.exists():
        id_cols = list(pd.read_parquet(id_p, columns=None).columns)
        d2_safe = [c for c in id_cols if not c.startswith("xbnk_") and c != "account_id"]
        audit_feature_columns(d2_safe, mode="D2_FEDERATED")
        xbnk_cnt = sum(1 for c in id_cols if c.startswith("xbnk_"))
        assert xbnk_cnt >= 10, f"Expected global xbnk_ features, found {xbnk_cnt}"
        print(f"  [PASS] 4. Federated D2 isolation ({len(d2_safe)} D2-safe cols, {xbnk_cnt} xbnk_-isolated cols)")

    print("=== ALL LEAKAGE & COMPLIANCE TESTS PASSED ===")


if __name__ == "__main__":
    run_all_tests()
