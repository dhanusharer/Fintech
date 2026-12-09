"""
scripts/phase1c_eval_diagnostics.py
Strictly read-only Phase 1C scientific evaluation readiness, leakage-guard,
and robustness-claim-boundary diagnostic module and CLI.

Compatible with pandas==1.5.3, numpy==1.23.5, scikit-learn==1.1.3, pyarrow==16.0.0.
Never writes to repo directories, never retrains models, and never outputs PII or raw IDs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from pydantic import ValidationError
from sklearn.model_selection import StratifiedGroupKFold

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.motifs.contracts import DetectionStatus, MotifType  # noqa: E402
from src.ml.motifs.motif_catalog import load_motif_catalog  # noqa: E402
from src.ml.motifs.motif_features import MOTIF_FEATURE_VERSION  # noqa: E402
from src.schemas.sensitivity import (  # noqa: E402
    MaskingStrategy,
    RankStabilityStatus,
    RecommendationStability,
    SensitivityRunRequest,
)
from src.services.sensitivity import SensitivityService  # noqa: E402


FROZEN_MOTIF_CATALOG_SHA256 = (
    "2ee565a20638b52d8d66188eef6d94d901ac4c3bcd1479aea8f0093250ab2f17"
)

PROTECTED_ARTIFACT_SHA256S: Dict[str, str] = {
    "models/lgb_models.pkl": (
        "429b1435096d13c26290887e5e0dd85cdddd18f3d7ceb1fe3b183e199853d9d7"
    ),
    "models/xgb_models.pkl": (
        "fd8b94e7863047b3d178655e4a97cd08fb6d3de45413774378f5f806efbabfdf"
    ),
    "models/cb_models.pkl": (
        "46f00241ac150ce241f765f5525e432c2bba8e48bce2b256c73be793146f2c0a"
    ),
    "models/feature_cols.pkl": (
        "27df7fea6a683207ab1761dc8f5cdcc6ddfe8bbfc92f902088828dd37eb7a7ad"
    ),
    "models/ensemble_weights.pkl": (
        "95d9696228e73fa627800356e402c4ca55dbf1a94cbccf6b6ebf32ebfa2e6eb0"
    ),
    "models/best_threshold.pkl": (
        "eb8a9aef66bf386390319a2e158516fb14cfc0a32192a0cdc96a452e0b27d756"
    ),
    "models/score_transform.pkl": (
        "9441f2a419b3167e0d940bf01befb1238fbed6df086902c505a29a307e13c74b"
    ),
    "models/model_registry.json": (
        "27d48fcccb5ce49f9b64f1474605fae3d8092a3605b7fa88a0240346163972c0"
    ),
    "data/serving/account_dimension.parquet": (
        "3600027400b2791a84041ecf681d3b5a5fb8327e65d8be43d5e25bd2f751a419"
    ),
    "data/serving/account_predictions.parquet": (
        "fbc279167ebd32251e54272e57e0af543357a4a9f1d1244294bd92e6e4d7b61b"
    ),
    "features/all_features_v4.parquet": (
        "4a4e9c9239cb64cd2c4505c6db375928a60c4b716b181a2762e91fe7734a0149"
    ),
}

ORIGINAL_REQUEST_SHA256_TYPOS: Dict[str, Dict[str, str]] = {
    "models/xgb_models.pkl": {
        "prompt_transcribed_sha256": (
            "fd8b94e7863047b3d718655e4a97cd08fb6d3de45413774378f5f806efbabfdf"
        ),
        "verified_baseline_sha256": (
            "fd8b94e7863047b3d178655e4a97cd08fb6d3de45413774378f5f806efbabfdf"
        ),
        "discrepancy": "1-based pos 18-19 (0-based 17-18): 'd718' in ORIGINAL_REQUEST.md vs true 'd178'",
    },
    "models/cb_models.pkl": {
        "prompt_transcribed_sha256": (
            "46f00241ac150ce241f765f5525e402c2bba8e48bce2b256c73be793146f2c0a"
        ),
        "verified_baseline_sha256": (
            "46f00241ac150ce241f765f5525e432c2bba8e48bce2b256c73be793146f2c0a"
        ),
        "discrepancy": "1-based pos 30 (0-based 29): 'e402c' in ORIGINAL_REQUEST.md vs true 'e432c'",
    },
    "models/ensemble_weights.pkl": {
        "prompt_transcribed_sha256": (
            "95d9696228e73fa627800356e400c4ca55dbf1a94cbccf6b6ebf32ebfa2e6eb0"
        ),
        "verified_baseline_sha256": (
            "95d9696228e73fa627800356e402c4ca55dbf1a94cbccf6b6ebf32ebfa2e6eb0"
        ),
        "discrepancy": "1-based pos 28 (0-based 27): '400c4' in ORIGINAL_REQUEST.md vs true '402c4'",
    },
}

EXPECTED_EPISODE_GAPS: Dict[str, int] = {
    "FAN_IN": 72,
    "FAN_OUT": 72,
    "RAPID_INFLOW_OUTFLOW": 72,
    "BURST_ACTIVITY": 72,
    "DORMANT_TO_ACTIVE": 168,
    "REPEATED_AMOUNT_PATTERN": 168,
}

EXPECTED_RULE_TIME_WINDOWS: Dict[str, int] = {
    "FAN_IN": 24,
    "FAN_OUT": 24,
    "RAPID_INFLOW_OUTFLOW": 24,
    "BURST_ACTIVITY": 24,
    "DORMANT_TO_ACTIVE": 168,
    "REPEATED_AMOUNT_PATTERN": 72,
}

EXPECTED_RULE_STATUSES: Dict[str, str] = {
    "FAN_IN": "EXPERIMENTAL",
    "FAN_OUT": "EXPERIMENTAL",
    "RAPID_INFLOW_OUTFLOW": "POLICY_ALIGNED",
    "BURST_ACTIVITY": "POLICY_ALIGNED",
    "DORMANT_TO_ACTIVE": "POLICY_ALIGNED",
    "REPEATED_AMOUNT_PATTERN": "EXPERIMENTAL",
}

FORBIDDEN_FREEZE_COLS = {
    "f_account_frozen",
    "f_ever_frozen",
    "f_freeze_unfreeze",
    "f_days_frozen",
}

FORBIDDEN_LEAKY_PREFIXES = (
    "f_branch_mule",
    "f_branch_is_hotspot",
    "f_account_at_flagged",
    "f_account_at_top5",
    "f_n_mule_counterparty",
    "f_mule_flow",
    "f_mule_neighbor",
    "f_mule_txn",
    "f_has_mule",
    "f_log_mule",
    "f_cp2_",
    "f_cp_weighted",
    "f_cp_mean",
    "f_cp_max",
    "f_cp_n_hot",
    "f_cp_hot_cp",
    "f_cp_mule",
    "f_cp_n_mule",
    "f_gp_",
    "f_iter_",
    "f_br_alert_",
)

ALLOWED_SAFE_EXCEPTIONS = {
    "f_branch_mule_rate_v2",
    "f_branch_is_hotspot_v2",
}

EXPECTED_EXCLUDED_V4_COLS = {
    "f_account_frozen",
    "f_ever_frozen",
    "f_freeze_unfreeze",
    "f_days_frozen",
    "f_branch_is_hotspot",
    "f_account_at_flagged_branch",
    "f_account_at_top5_hotspot",
    "f_cp2_n_hot_cps",
    "f_cp2_hot_cp_ratio",
    "f_cp2_max_mule_score",
    "f_cp2_mean_mule_score",
    "f_cp2_top3_mule_score",
    "f_cp2_mule_vol",
    "f_cp2_mule_vol_ratio",
    "f_cp2_log_mule_vol",
    "f_cp2_weighted_mule_score",
    "f_cp2_has_hot_cp",
    "f_cp2_n_cps",
    "f_cp2_avg_cp_mule_score",
}

FORBIDDEN_TEST_LABEL_COLS = {
    "is_mule",
    "mule_flag_date",
    "alert_reason",
    "flagged_by_branch",
}


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_frozen_motif_catalog(
    catalog_path: Path,
    expected_sha256: Optional[str] = FROZEN_MOTIF_CATALOG_SHA256,
) -> Dict[str, Any]:
    path = Path(catalog_path)
    errors: List[str] = []
    if not path.exists():
        return {
            "passed": False,
            "errors": [f"Motif catalog not found: {path.name}"],
        }

    actual_sha256 = compute_sha256(path)
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        errors.append(
            f"Catalog SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
        )

    raw_catalog: Optional[Dict[str, Any]] = None
    try:
        with open(path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
        if not isinstance(loaded, dict):
            errors.append("Malformed motif catalog YAML: expected top-level mapping")
        else:
            raw_catalog = loaded
    except yaml.YAMLError as exc:
        errors.append(f"Malformed motif catalog YAML: {exc}")

    if raw_catalog is None:
        return {
            "passed": False,
            "errors": errors,
            "sha256": actual_sha256,
            "motif_feature_version": MOTIF_FEATURE_VERSION,
        }

    required_top_keys = (
        "version",
        "episode_grouping",
        "rules",
        "observation_cutoff_utc",
        "dataset_history_start_utc",
        "negative_posting_policy",
        "max_supporting_transaction_ids",
        "system_counterparty_ids",
    )
    for key in required_top_keys:
        if key not in raw_catalog or raw_catalog.get(key) is None:
            errors.append(f"Missing required motif catalog key: '{key}'")

    ep_cfg = raw_catalog.get("episode_grouping")
    if not isinstance(ep_cfg, dict):
        errors.append(
            "Malformed motif catalog YAML: 'episode_grouping' must be a mapping"
        )
    else:
        for ep_key in (
            "rule_version",
            "default_max_gap_hours",
            "max_supporting_transaction_ids",
            "max_gap_hours_by_motif",
        ):
            if ep_key not in ep_cfg or ep_cfg.get(ep_key) is None:
                errors.append(
                    f"Missing required episode_grouping key: 'episode_grouping.{ep_key}'"
                )
        if "max_gap_hours_by_motif" in ep_cfg and not isinstance(
            ep_cfg.get("max_gap_hours_by_motif"), dict
        ):
            errors.append(
                "Malformed motif catalog YAML: 'episode_grouping.max_gap_hours_by_motif' must be a mapping"
            )

    raw_rules = raw_catalog.get("rules")
    has_non_dict_rule = False
    if not isinstance(raw_rules, list):
        errors.append("Malformed motif catalog YAML: 'rules' must be a list")
    else:
        for idx, raw_rule in enumerate(raw_rules):
            if not isinstance(raw_rule, dict):
                has_non_dict_rule = True
                errors.append(
                    f"Malformed motif catalog YAML: 'rules[{idx}]' must be a mapping"
                )
                continue
            for rule_key in ("rule_id", "motif_type", "status", "time_window_hours"):
                if rule_key not in raw_rule or raw_rule.get(rule_key) is None:
                    errors.append(
                        f"Missing required rule key: 'rules[{idx}].{rule_key}'"
                    )
            raw_status = str(raw_rule.get("status", "")).strip().upper()
            if raw_status == "VALIDATED":
                rule_id = raw_rule.get("rule_id", f"index_{idx}")
                errors.append(
                    f"Rule status must never be VALIDATED in frozen Phase 1C catalog ({rule_id})"
                )

    if not isinstance(ep_cfg, dict) or not isinstance(raw_rules, list) or has_non_dict_rule:
        return {
            "passed": False,
            "errors": errors,
            "sha256": actual_sha256,
            "motif_feature_version": MOTIF_FEATURE_VERSION,
        }

    try:
        meta, rules = load_motif_catalog(path)
    except (
        ValidationError,
        yaml.YAMLError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
    ) as exc:
        errors.append(f"Catalog schema/validation error: {exc}")
        return {
            "passed": False,
            "errors": errors,
            "sha256": actual_sha256,
            "motif_feature_version": MOTIF_FEATURE_VERSION,
        }

    if meta.get("version") != "1.0.0":
        errors.append(f"Unexpected catalogue version: {meta.get('version')}")
    if meta.get("episode_grouping_rule_version") != "episode_v1.0":
        errors.append(
            f"Unexpected episode_grouping_rule_version: {meta.get('episode_grouping_rule_version')}"
        )
    if meta.get("observation_cutoff_utc") != "2025-06-30T23:59:59Z":
        errors.append(
            f"Unexpected observation_cutoff_utc: {meta.get('observation_cutoff_utc')}"
        )
    if meta.get("dataset_history_start_utc") != "2020-07-01T00:00:00Z":
        errors.append(
            f"Unexpected dataset_history_start_utc: {meta.get('dataset_history_start_utc')}"
        )
    if meta.get("negative_posting_policy") != "ISOLATE_FROM_GROSS_FLOWS":
        errors.append(
            f"Unexpected negative_posting_policy: {meta.get('negative_posting_policy')}"
        )
    if meta.get("episode_default_max_gap_hours") != 72:
        errors.append(
            f"Unexpected episode_default_max_gap_hours: {meta.get('episode_default_max_gap_hours')}"
        )
    if meta.get("max_supporting_transaction_ids") != 25:
        errors.append(
            f"Unexpected max_supporting_transaction_ids: {meta.get('max_supporting_transaction_ids')}"
        )
    if meta.get("episode_max_supporting_transaction_ids") != 50:
        errors.append(
            f"Unexpected episode_max_supporting_transaction_ids: {meta.get('episode_max_supporting_transaction_ids')}"
        )
    if meta.get("system_counterparty_ids") != ["BANK_INTEREST"]:
        errors.append(
            f"Unexpected system_counterparty_ids: {meta.get('system_counterparty_ids')}"
        )

    gap_map = meta.get("episode_max_gap_hours_by_motif", {})
    if gap_map != EXPECTED_EPISODE_GAPS:
        errors.append(
            f"Episode gap hours mismatch: expected {EXPECTED_EPISODE_GAPS}, got {gap_map}"
        )

    if len(rules) != 6:
        errors.append(f"Expected 6 motif rules, got {len(rules)}")

    actual_statuses = {r.motif_type.value: r.status.value for r in rules}
    if any(str(s).upper() == "VALIDATED" for s in actual_statuses.values()):
        errors.append("Rule status must never be VALIDATED in frozen Phase 1C catalog")
    if actual_statuses != EXPECTED_RULE_STATUSES:
        errors.append(
            f"Rule statuses mismatch: expected {EXPECTED_RULE_STATUSES}, got {actual_statuses}"
        )

    actual_time_windows = {r.motif_type.value: int(r.time_window_hours) for r in rules}
    if actual_time_windows != EXPECTED_RULE_TIME_WINDOWS:
        errors.append(
            f"Rule time_window_hours mismatch: expected {EXPECTED_RULE_TIME_WINDOWS}, got {actual_time_windows}"
        )

    if MOTIF_FEATURE_VERSION != "motif_v1.0":
        errors.append(
            f"Unexpected MOTIF_FEATURE_VERSION: {MOTIF_FEATURE_VERSION}"
        )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "sha256": actual_sha256,
        "version": meta.get("version"),
        "episode_grouping_rule_version": meta.get("episode_grouping_rule_version"),
        "episode_default_max_gap_hours": meta.get("episode_default_max_gap_hours"),
        "observation_cutoff_utc": meta.get("observation_cutoff_utc"),
        "dataset_history_start_utc": meta.get("dataset_history_start_utc"),
        "rule_count": len(rules),
        "rule_statuses": actual_statuses,
        "rule_time_window_hours": actual_time_windows,
        "episode_gap_hours": gap_map,
        "motif_feature_version": MOTIF_FEATURE_VERSION,
    }


def check_protected_artifacts(
    root_dir: Path = ROOT_DIR,
    expected_hashes: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    base = Path(root_dir)
    hashes = expected_hashes if expected_hashes is not None else PROTECTED_ARTIFACT_SHA256S
    missing: List[str] = []
    mismatches: List[str] = []
    artifacts: Dict[str, Dict[str, Any]] = {}

    for rel_path, expected_sha in hashes.items():
        full_path = base / rel_path
        if not full_path.exists():
            missing.append(rel_path)
            artifacts[rel_path] = {
                "exists": False,
                "matched": False,
                "expected_sha256": expected_sha,
                "actual_sha256": None,
            }
            continue
        actual_sha = compute_sha256(full_path)
        matched = actual_sha == expected_sha
        if not matched:
            mismatches.append(rel_path)
        artifacts[rel_path] = {
            "exists": True,
            "matched": matched,
            "size_bytes": int(full_path.stat().st_size),
            "expected_sha256": expected_sha,
            "actual_sha256": actual_sha,
        }

    verified_count = sum(1 for item in artifacts.values() if item["matched"])
    return {
        "passed": len(missing) == 0 and len(mismatches) == 0,
        "verified_count": verified_count,
        "total_expected": len(hashes),
        "missing": missing,
        "mismatches": mismatches,
        "artifacts": artifacts,
        "audit_transparency_notes": ORIGINAL_REQUEST_SHA256_TYPOS,
    }


def verify_customer_grouped_splits(
    df: pd.DataFrame,
    label_col: str = "is_mule",
    group_col: str = "customer_id",
    n_splits: int = 5,
    random_state: int = 42,
    fold_assignments: Optional[Sequence[int]] = None,
    raise_on_error: bool = True,
) -> Dict[str, Any]:
    """
    Validate customer-grouped StratifiedGroupKFold preconditions, fold disjointness,
    non-empty validation folds, 100% coverage, and determinism.
    """
    def _fail(msg: str) -> Dict[str, Any]:
        if raise_on_error:
            raise ValueError(msg)
        return {"passed": False, "errors": [msg]}

    if df is None or len(df) == 0:
        return _fail("Input DataFrame must be non-empty.")
    if label_col not in df.columns or group_col not in df.columns:
        return _fail(f"DataFrame must contain '{label_col}' and '{group_col}'.")
    if n_splits < 2:
        return _fail(f"n_splits must be >= 2, got {n_splits}.")

    null_groups = int(df[group_col].isna().sum())
    if null_groups > 0:
        return _fail(f"Found {null_groups} null values in '{group_col}'.")

    null_labels = int(df[label_col].isna().sum())
    if null_labels > 0:
        return _fail(f"Found {null_labels} null values in '{label_col}'.")

    n_samples = len(df)
    if n_samples < n_splits:
        return _fail(
            f"n_samples ({n_samples}) < n_splits ({n_splits})."
        )

    groups = df[group_col].astype(str).to_numpy()
    raw_labels = df[label_col]
    if pd.api.types.is_bool_dtype(raw_labels) or (
        raw_labels.dtype == object
        and any(isinstance(v, (bool, np.bool_)) for v in raw_labels)
    ):
        return _fail(
            f"Target '{label_col}' must contain integer values in {{0, 1}}, got boolean values."
        )

    if pd.api.types.is_integer_dtype(raw_labels):
        y = raw_labels.to_numpy(dtype=np.int64)
    else:
        try:
            numeric_series = pd.to_numeric(raw_labels, errors="raise")
            numeric_arr = numeric_series.to_numpy(dtype=np.float64)
        except (ValueError, TypeError) as exc:
            return _fail(f"Target '{label_col}' must be integer-convertible: {exc}")

        if not np.all(np.isfinite(numeric_arr)):
            return _fail(
                f"Target '{label_col}' contains non-finite values (NaN/inf)."
            )
        if not np.all(numeric_arr == np.floor(numeric_arr)):
            return _fail(
                f"Target '{label_col}' must contain integer-valued labels without fractional parts."
            )
        invalid_float_values = sorted(
            {float(v) for v in np.unique(numeric_arr)} - {0.0, 1.0}
        )
        if invalid_float_values:
            return _fail(
                f"Target '{label_col}' must contain only binary values in {{0, 1}}, found {invalid_float_values}."
            )
        y = numeric_arr.astype(np.int64)

    invalid_values = sorted(set(y.tolist()) - {0, 1})
    if invalid_values:
        return _fail(
            f"Target '{label_col}' must contain only binary values in {{0, 1}}, found {invalid_values}."
        )
    n_unique_groups = int(len(np.unique(groups)))
    if n_unique_groups < n_splits:
        return _fail(
            f"n_unique_groups ({n_unique_groups}) < n_splits ({n_splits}); "
            "sklearn StratifiedGroupKFold would produce empty validation folds."
        )

    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        return _fail(
            f"Target '{label_col}' must contain at least 2 classes, found {len(unique_classes)}."
        )

    if fold_assignments is not None:
        try:
            fold_arr = np.asarray(list(fold_assignments), dtype=int)
        except (ValueError, TypeError) as exc:
            return _fail(f"fold_assignments must be integer-convertible: {exc}")
        if len(fold_arr) != n_samples:
            return _fail(
                f"fold_assignments length ({len(fold_arr)}) != n_samples ({n_samples})."
            )
        unique_folds = sorted(set(fold_arr.tolist()))
        if len(unique_folds) != n_splits:
            return _fail(
                f"fold_assignments has {len(unique_folds)} unique folds, expected {n_splits}."
            )
        splits = [
            (np.where(fold_arr != f)[0], np.where(fold_arr == f)[0])
            for f in unique_folds
        ]
        deterministic = True
    else:
        sgkf_1 = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        sgkf_2 = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        X_dummy = np.zeros((n_samples, 1), dtype=np.float32)
        splits = list(sgkf_1.split(X_dummy, y, groups))
        splits_2 = list(sgkf_2.split(X_dummy, y, groups))
        deterministic = len(splits) == len(splits_2) and all(
            np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
            for a, b in zip(splits, splits_2)
        )
        if not deterministic:
            return _fail("StratifiedGroupKFold split was not deterministic across repeated calls.")

    fold_sizes: List[int] = []
    fold_unique_groups: List[int] = []
    fold_positive_counts: List[int] = []
    fold_positive_rates: List[float] = []
    seen_val_indices: List[int] = []
    max_group_overlap = 0

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        if len(val_idx) == 0:
            return _fail(f"Fold {fold_idx} produced an empty validation split.")
        if len(train_idx) == 0:
            return _fail(f"Fold {fold_idx} produced an empty training split.")

        train_groups = set(groups[train_idx].tolist())
        val_groups = set(groups[val_idx].tolist())
        overlap_count = len(train_groups & val_groups)
        max_group_overlap = max(max_group_overlap, overlap_count)
        if overlap_count > 0:
            return _fail(
                f"Customer group leakage detected in fold {fold_idx}: "
                f"{overlap_count} shared groups between train and val."
            )

        pos_count = int(np.sum(y[val_idx] == 1))
        val_size = int(len(val_idx))
        fold_sizes.append(val_size)
        fold_unique_groups.append(len(val_groups))
        fold_positive_counts.append(pos_count)
        fold_positive_rates.append(round(pos_count / val_size, 6))
        seen_val_indices.extend(val_idx.tolist())

    if len(seen_val_indices) != n_samples or len(set(seen_val_indices)) != n_samples:
        return _fail(
            "Validation folds do not form a 100% disjoint partition of all samples."
        )

    return {
        "passed": True,
        "errors": [],
        "n_splits": len(splits),
        "n_samples": int(n_samples),
        "n_unique_groups": n_unique_groups,
        "fold_sizes": fold_sizes,
        "fold_unique_groups": fold_unique_groups,
        "fold_positive_counts": fold_positive_counts,
        "fold_positive_rates": fold_positive_rates,
        "max_group_overlap": int(max_group_overlap),
        "coverage_ratio": 1.0,
        "deterministic": bool(deterministic),
    }


def check_train_test_leakage_boundaries(
    train_labels_df: pd.DataFrame,
    test_accounts_df: pd.DataFrame,
    linkage_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Verify account disjointness, absence of labels in test_accounts, customer linkage
    completeness, and quantify cross-split shared customers without leaking raw IDs.
    """
    errors: List[str] = []

    forbidden_in_test = sorted(FORBIDDEN_TEST_LABEL_COLS & set(test_accounts_df.columns))
    if forbidden_in_test:
        errors.append(
            f"test_accounts contains forbidden label/metadata columns: {forbidden_in_test}"
        )

    if "account_id" not in train_labels_df.columns:
        errors.append("train_labels_df missing 'account_id'")
    if "account_id" not in test_accounts_df.columns:
        errors.append("test_accounts_df missing 'account_id'")
    if "account_id" not in linkage_df.columns or "customer_id" not in linkage_df.columns:
        errors.append("linkage_df must contain 'account_id' and 'customer_id'")

    if errors:
        return {"passed": False, "errors": errors}

    train_dups = int(train_labels_df["account_id"].duplicated().sum())
    test_dups = int(test_accounts_df["account_id"].duplicated().sum())
    linkage_dups = int(linkage_df["account_id"].duplicated().sum())
    if train_dups > 0:
        errors.append(f"train_labels has {train_dups} duplicate account_ids")
    if test_dups > 0:
        errors.append(f"test_accounts has {test_dups} duplicate account_ids")
    if linkage_dups > 0:
        errors.append(f"linkage_df has {linkage_dups} duplicate account_ids")

    train_accts = set(train_labels_df["account_id"].astype(str).tolist())
    test_accts = set(test_accounts_df["account_id"].astype(str).tolist())
    account_overlap_count = len(train_accts & test_accts)
    if account_overlap_count > 0:
        errors.append(
            f"Found {account_overlap_count} overlapping account_ids between train and test"
        )

    train_merged = train_labels_df.merge(
        linkage_df[["account_id", "customer_id"]], on="account_id", how="left"
    )
    test_merged = test_accounts_df.merge(
        linkage_df[["account_id", "customer_id"]], on="account_id", how="left"
    )

    train_null_cust = int(train_merged["customer_id"].isna().sum())
    test_null_cust = int(test_merged["customer_id"].isna().sum())
    if train_null_cust > 0:
        errors.append(f"{train_null_cust} train accounts missing customer_id linkage")
    if test_null_cust > 0:
        errors.append(f"{test_null_cust} test accounts missing customer_id linkage")

    train_custs = set(train_merged["customer_id"].dropna().astype(str).tolist())
    test_custs = set(test_merged["customer_id"].dropna().astype(str).tolist())
    shared_custs = train_custs & test_custs
    shared_cust_count = len(shared_custs)

    shared_train_pos = 0
    if "is_mule" in train_merged.columns and shared_cust_count > 0:
        shared_mask = train_merged["customer_id"].astype(str).isin(shared_custs)
        shared_train_pos = int((train_merged.loc[shared_mask, "is_mule"] == 1).sum())

    train_pos = (
        int((train_labels_df["is_mule"] == 1).sum())
        if "is_mule" in train_labels_df.columns
        else 0
    )
    train_prev = (
        round(train_pos / max(len(train_labels_df), 1), 8)
        if "is_mule" in train_labels_df.columns
        else 0.0
    )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "train_accounts_count": int(len(train_labels_df)),
        "test_accounts_count": int(len(test_accounts_df)),
        "union_accounts_count": int(len(train_accts | test_accts)),
        "account_overlap_count": int(account_overlap_count),
        "train_null_customer_count": train_null_cust,
        "test_null_customer_count": test_null_cust,
        "train_unique_customers": int(len(train_custs)),
        "test_unique_customers": int(len(test_custs)),
        "shared_customer_ids_count": int(shared_cust_count),
        "shared_customer_train_positive_count": int(shared_train_pos),
        "train_positive_count": train_pos,
        "train_prevalence": train_prev,
        "holdout_untouched": False,
        "shared_customer_disclosure_required": True,
    }


def check_forbidden_feature_columns(
    feature_cols: Sequence[str],
    all_feature_cols: Optional[Sequence[str]] = None,
    expected_active_count: Optional[int] = 128,
) -> Dict[str, Any]:
    """
    Verify active feature list contains zero post-outcome freeze, branch-hotspot,
    or target-encoded counterparty columns, and optionally reconcile against the
    full feature matrix schema.
    """
    errors: List[str] = []
    cols = [str(c) for c in feature_cols]
    if len(cols) != len(set(cols)):
        errors.append("Duplicate column names detected in active feature_cols")

    if expected_active_count is not None and len(cols) != expected_active_count:
        errors.append(
            f"Expected {expected_active_count} active features, found {len(cols)}"
        )

    forbidden_found: List[str] = []
    safe_exceptions_present: List[str] = []
    for col in cols:
        if col in FORBIDDEN_FREEZE_COLS:
            forbidden_found.append(col)
            continue
        if col in ALLOWED_SAFE_EXCEPTIONS:
            safe_exceptions_present.append(col)
            continue
        if any(col.startswith(prefix) for prefix in FORBIDDEN_LEAKY_PREFIXES):
            forbidden_found.append(col)

    if forbidden_found:
        errors.append(
            f"Forbidden post-outcome/leaky columns found in active features: {sorted(forbidden_found)}"
        )

    excluded_cols: Optional[List[str]] = None
    if all_feature_cols is not None:
        all_set = set(str(c) for c in all_feature_cols)
        missing_active = sorted(set(cols) - all_set)
        if missing_active:
            errors.append(
                f"Active feature columns missing from feature matrix schema: {missing_active[:10]}"
            )
        excluded_cols = sorted(
            c for c in all_set if c.startswith("f_") and c not in set(cols)
        )
        missing_exclusions = sorted(EXPECTED_EXCLUDED_V4_COLS - set(excluded_cols))
        if missing_exclusions and len(all_set) >= 140:
            errors.append(
                f"Expected excluded columns missing from full matrix schema: {missing_exclusions}"
            )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "active_feature_count": len(cols),
        "forbidden_found": sorted(forbidden_found),
        "safe_exceptions_present": sorted(set(safe_exceptions_present)),
        "excluded_from_matrix_count": (
            len(excluded_cols) if excluded_cols is not None else None
        ),
        "excluded_from_matrix_cols": excluded_cols,
    }


def check_sensitivity_claim_boundaries(response: Any) -> Dict[str, Any]:
    """
    Verify SensitivityRunResponse enforces STRUCTURAL_NETWORK_ONLY scope,
    ml_model_rescored=False, score invariance, and the 15% degree-delta cliff rule.
    """
    errors: List[str] = []
    ml_rescored = getattr(response, "ml_model_rescored", None)
    eval_scope = getattr(response, "evaluation_scope", None)
    scope_note = str(getattr(response, "stability_scope_note", ""))
    verdict = str(getattr(response, "model_graph_dependency_verdict", ""))
    disclaimer = str(getattr(response, "limitations_disclaimer", ""))
    baseline_risk = float(getattr(response, "baseline_risk_score", 0.0))
    scenarios = list(getattr(response, "scenarios", []) or [])

    if ml_rescored is not False:
        errors.append(f"ml_model_rescored must be False, got {ml_rescored!r}")
    if eval_scope != "STRUCTURAL_NETWORK_ONLY":
        errors.append(
            f"evaluation_scope must be 'STRUCTURAL_NETWORK_ONLY', got {eval_scope!r}"
        )
    if "NOT re-executed" not in scope_note:
        errors.append("stability_scope_note must disclose GBDT inference was NOT re-executed")
    if "NOT re-executed" not in verdict:
        errors.append(
            "model_graph_dependency_verdict must disclose GBDT inference was NOT re-executed"
        )
    if "NOT establish ML model robustness" not in disclaimer:
        errors.append(
            "limitations_disclaimer must explicitly state results do NOT establish ML model robustness"
        )
    if not scenarios:
        errors.append("Sensitivity response contains zero scenarios")

    saw_20pct_cliff = False
    for sc in scenarios:
        inv = getattr(sc, "model_score_invariant", None)
        delta = getattr(sc, "risk_score_delta", None)
        sim_score = getattr(sc, "simulated_risk_score", None)
        deg_delta = float(getattr(sc, "degree_delta_pct", 0.0))
        vol_ret = float(getattr(sc, "volume_retention_pct", 0.0))
        rate = float(getattr(sc, "masking_rate", 0.0))
        rank_stab = getattr(sc, "rank_stability", None)
        rank_val = getattr(rank_stab, "value", str(rank_stab))

        if inv is not True:
            errors.append(f"Scenario {getattr(sc, 'scenario_id', '?')} model_score_invariant != True")
        if delta != 0.0:
            errors.append(f"Scenario {getattr(sc, 'scenario_id', '?')} risk_score_delta={delta} != 0.0")
        if sim_score != round(baseline_risk, 4):
            errors.append(
                f"Scenario {getattr(sc, 'scenario_id', '?')} simulated_risk_score={sim_score} "
                f"!= round(baseline_risk, 4)={round(baseline_risk, 4)}"
            )
        if (abs(deg_delta) > 15.0 or vol_ret < 75.0) and rank_val == RankStabilityStatus.STABLE.value:
            errors.append(
                f"Scenario {getattr(sc, 'scenario_id', '?')} violated <=15% degree / >=75% vol rule"
            )
        if abs(rate - 0.20) < 1e-6 and abs(deg_delta) > 15.0 and rank_val != RankStabilityStatus.STABLE.value:
            saw_20pct_cliff = True

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "ml_model_rescored": ml_rescored,
        "evaluation_scope": eval_scope,
        "total_scenarios_checked": len(scenarios),
        "saw_20pct_cliff_boundary": saw_20pct_cliff,
    }


class _SyntheticSensitivityStore:
    def get_account_record(self, account_id: str) -> Optional[Dict[str, Any]]:
        return {"account_id": account_id, "model_score": 0.72, "risk_tier": "HIGH"}

    def has_account(self, account_id: str) -> bool:
        return False


class _SyntheticTxnReader:
    def __init__(self, df: pd.DataFrame):
        self._df = df

    def get_account_transactions(self, account_id: str, limit: int = 2000) -> pd.DataFrame:
        return self._df.head(limit).copy()


def verify_live_sensitivity_contract(
    service: Optional[SensitivityService] = None,
    account_id: str = "SYNTH_ACCT_001",
) -> Dict[str, Any]:
    """
    Exercise SensitivityService on an isolated 10-counterparty synthetic transaction
    DataFrame (never scanning disk or mutating global singletons) to verify the
    STRUCTURAL_NETWORK_ONLY contract and the 20% degree-delta cliff.
    """
    if service is None:
        rows = [
            {
                "transaction_id": f"TX_{i:02d}",
                "account_id": account_id,
                "counterparty_id": f"CP_{i:02d}",
                "amount": 1000.0,
                "ts": f"2025-01-{i + 1:02d}T12:00:00Z",
            }
            for i in range(10)
        ]
        synth_svc = SensitivityService(max_cache_size=4)
        synth_svc.store = _SyntheticSensitivityStore()
        synth_svc.txn_mgr = _SyntheticTxnReader(pd.DataFrame(rows))
    else:
        synth_svc = service

    req = SensitivityRunRequest(
        strategies=[MaskingStrategy.RANDOM_EDGE_MASKING],
        masking_rates=[0.10, 0.20],
        seeds=[42],
    )
    resp = synth_svc.run_sensitivity_analysis(account_id, req)
    boundary = check_sensitivity_claim_boundaries(resp)

    errors = list(boundary["errors"])
    by_rate = {round(sc.masking_rate, 2): sc for sc in resp.scenarios}
    sc_10 = by_rate.get(0.10)
    sc_20 = by_rate.get(0.20)
    if sc_10 is None or sc_20 is None:
        errors.append("Expected 0.10 and 0.20 masking rate scenarios")
    else:
        if sc_10.rank_stability != RankStabilityStatus.STABLE:
            errors.append(
                f"Expected STABLE at 10% masking (-10% degree, 90% vol), got {sc_10.rank_stability.value}"
            )
        if sc_20.rank_stability != RankStabilityStatus.MODERATE_SHIFT:
            errors.append(
                f"Expected MODERATE_SHIFT at 20% masking (-20% degree, 80% vol), got {sc_20.rank_stability.value}"
            )
        if sc_20.recommendation_stability != RecommendationStability.ATTENUATED:
            errors.append(
                f"Expected ATTENUATED at 20% masking, got {sc_20.recommendation_stability.value}"
            )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "ml_model_rescored": boundary["ml_model_rescored"],
        "evaluation_scope": boundary["evaluation_scope"],
        "rate_10pct_rank_stability": sc_10.rank_stability.value if sc_10 else None,
        "rate_20pct_rank_stability": sc_20.rank_stability.value if sc_20 else None,
        "rate_20pct_volume_retention": sc_20.volume_retention_pct if sc_20 else None,
        "rate_20pct_degree_delta": sc_20.degree_delta_pct if sc_20 else None,
    }


def check_model_registry_claims(registry_path: Path) -> Dict[str, Any]:
    path = Path(registry_path)
    errors: List[str] = []
    if not path.exists():
        return {"passed": False, "errors": [f"Model registry missing: {path.name}"]}

    with open(path, "r", encoding="utf-8") as f:
        reg = json.load(f)

    if reg.get("authoritative_model_name") != "v7_GBDT_Ensemble":
        errors.append(
            f"Unexpected authoritative_model_name: {reg.get('authoritative_model_name')}"
        )
    if reg.get("active_feature_count") != 128:
        errors.append(
            f"Unexpected active_feature_count: {reg.get('active_feature_count')}"
        )
    if reg.get("temporal_cutoff") != "2025-06-30T23:59:59Z":
        errors.append(f"Unexpected temporal_cutoff: {reg.get('temporal_cutoff')}")

    disc = reg.get("authoritative_metrics", {}).get("discrimination_ranking", {})
    if disc.get("authoritative_production_model_average_precision") != 0.74630:
        errors.append("Unexpected ensemble OOF AP in model_registry.json")
    if disc.get("authoritative_production_model_roc_auc") != 0.95078:
        errors.append("Unexpected ensemble OOF ROC-AUC in model_registry.json")
    if disc.get("prevalence_baseline_average_precision") != 0.02792:
        errors.append("Unexpected prevalence baseline AP in model_registry.json")

    boundaries = reg.get("frozen_model_claims_and_governance_boundaries", {})
    required_boundary_keys = (
        "validation_boundary",
        "external_generalization_status",
        "expert_validation_status",
        "sensitivity_extrapolation_status",
        "the_20pct_cliff_mechanism",
        "separation_of_concerns",
    )
    missing_keys = [k for k in required_boundary_keys if not boundaries.get(k)]
    if missing_keys:
        errors.append(f"Missing governance boundary keys in registry: {missing_keys}")
    if "INTERNAL validation scheme" not in str(boundaries.get("validation_boundary", "")):
        errors.append(
            "validation_boundary must disclose 5-fold CV is an INTERNAL validation scheme"
        )
    if "UNVERIFIED" not in str(boundaries.get("external_generalization_status", "")):
        errors.append(
            "external_generalization_status must disclose external generalization remains UNVERIFIED"
        )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "registry_version": reg.get("registry_version"),
        "authoritative_model_name": reg.get("authoritative_model_name"),
        "active_feature_count": reg.get("active_feature_count"),
        "temporal_cutoff": reg.get("temporal_cutoff"),
        "ensemble_oof_roc_auc": disc.get("authoritative_production_model_roc_auc"),
        "ensemble_oof_average_precision": disc.get(
            "authoritative_production_model_average_precision"
        ),
        "prevalence_baseline_ap": disc.get("prevalence_baseline_average_precision"),
        "governance_boundary_keys": sorted(boundaries.keys()),
    }


def _check_temporal_label_audit(train_labels_df: pd.DataFrame, eval_labels_df: pd.DataFrame) -> Dict[str, Any]:
    errors: List[str] = []
    equals_eval = bool(train_labels_df.equals(eval_labels_df))
    if not equals_eval:
        errors.append("data/train_labels.parquet differs from data/evaluation/train_labels.parquet")

    flag_dates = pd.to_datetime(train_labels_df["mule_flag_date"], errors="coerce")
    non_null_dates = flag_dates.dropna()
    post_cutoff_count = int((non_null_dates > pd.Timestamp("2025-06-30")).sum())
    pre_history_count = int((non_null_dates < pd.Timestamp("2020-07-01")).sum())
    in_window_count = int(
        ((non_null_dates >= pd.Timestamp("2020-07-01")) & (non_null_dates <= pd.Timestamp("2025-06-30"))).sum()
    )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "train_equals_eval_duplicate": equals_eval,
        "mule_flag_date_non_null": int(len(non_null_dates)),
        "mule_flag_date_pre_2020_07_01": pre_history_count,
        "mule_flag_date_in_window": in_window_count,
        "mule_flag_date_post_2025_06_30": post_cutoff_count,
        "alert_reason_non_null": int(train_labels_df["alert_reason"].notna().sum()),
        "alert_reason_unique_typologies": int(train_labels_df["alert_reason"].nunique(dropna=True)),
        "flagged_by_branch_unique_count": int(train_labels_df["flagged_by_branch"].nunique(dropna=True)),
    }


def check_account_dimension_and_metrics_reconciliation(
    root_dir: Path = ROOT_DIR,
) -> Dict[str, Any]:
    """
    Verify data/serving/account_dimension.parquet row/split/linkage invariants
    and absence of label columns, and reconcile output/metrics.json against
    models/model_registry.json (without emitting any PII or raw IDs).
    """
    base = Path(root_dir)
    errors: List[str] = []

    acct_dim_path = base / "data" / "serving" / "account_dimension.parquet"
    metrics_path = base / "output" / "metrics.json"
    registry_path = base / "models" / "model_registry.json"

    dim_info: Dict[str, Any] = {}
    if not acct_dim_path.exists():
        errors.append("Missing data/serving/account_dimension.parquet")
    else:
        dim_schema = pq.read_schema(acct_dim_path)
        forbidden_found = sorted(FORBIDDEN_TEST_LABEL_COLS & set(dim_schema.names))
        if forbidden_found:
            errors.append(
                f"account_dimension.parquet contains forbidden label columns: {forbidden_found}"
            )

        required_dim_cols = [c for c in ("account_id", "customer_id", "split") if c in dim_schema.names]
        missing_dim_cols = sorted({"account_id", "customer_id", "split"} - set(required_dim_cols))
        if missing_dim_cols:
            errors.append(
                f"account_dimension.parquet missing required columns: {missing_dim_cols}"
            )
            dim_info = {
                "num_rows": int(pq.read_metadata(acct_dim_path).num_rows),
                "num_columns": len(dim_schema.names),
                "forbidden_label_cols_found": forbidden_found,
            }
        else:
            dim_df = pd.read_parquet(acct_dim_path, columns=["account_id", "customer_id", "split"])
            num_rows = int(len(dim_df))
            null_customer_id = int(dim_df["customer_id"].isna().sum())
            split_counts = {
                str(k): int(v) for k, v in dim_df["split"].value_counts(dropna=False).to_dict().items()
            }
            if num_rows != 160153:
                errors.append(
                    f"account_dimension.parquet row count mismatch: expected 160153, got {num_rows}"
                )
            if null_customer_id != 0:
                errors.append(
                    f"account_dimension.parquet has {null_customer_id} null customer_id values"
                )
            if split_counts.get("train") != 96091 or split_counts.get("test") != 64062:
                errors.append(
                    f"account_dimension.parquet split counts mismatch: got {split_counts}"
                )
            dim_info = {
                "num_rows": num_rows,
                "num_columns": len(dim_schema.names),
                "null_customer_id": null_customer_id,
                "unique_customer_id_count": int(dim_df["customer_id"].nunique(dropna=True)),
                "train_split_count": split_counts.get("train", 0),
                "test_split_count": split_counts.get("test", 0),
                "forbidden_label_cols_found": forbidden_found,
            }

    metrics_info: Dict[str, Any] = {}
    if not metrics_path.exists():
        errors.append("Missing output/metrics.json")
    elif not registry_path.exists():
        errors.append("Missing models/model_registry.json for metrics reconciliation")
    else:
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        with open(registry_path, "r", encoding="utf-8") as f:
            reg = json.load(f)

        reg_disc = reg.get("authoritative_metrics", {}).get("discrimination_ranking", {})
        reg_thresh = reg.get("operating_thresholds", {})

        auc_roc = metrics.get("auc_roc")
        best_f1 = metrics.get("best_f1")
        n_train = metrics.get("n_train")
        n_features = metrics.get("n_features")
        best_threshold = metrics.get("best_threshold")

        if auc_roc != 0.95078:
            errors.append(f"output/metrics.json auc_roc mismatch: expected 0.95078, got {auc_roc}")
        if best_f1 != 0.79628:
            errors.append(f"output/metrics.json best_f1 mismatch: expected 0.79628, got {best_f1}")
        if n_train != 96091:
            errors.append(f"output/metrics.json n_train mismatch: expected 96091, got {n_train}")
        if n_features != 128:
            errors.append(f"output/metrics.json n_features mismatch: expected 128, got {n_features}")

        reconciled = (
            auc_roc == reg_disc.get("authoritative_production_model_roc_auc")
            and n_train == reg.get("total_training_accounts")
            and n_features == reg.get("active_feature_count")
            and best_threshold == reg_thresh.get("optimal_f1_threshold")
        )
        if not reconciled:
            errors.append(
                "output/metrics.json does not reconcile with models/model_registry.json"
            )

        excluded_listed = metrics.get("leakage_features_excluded", [])
        metrics_info = {
            "auc_roc": auc_roc,
            "best_f1": best_f1,
            "best_threshold": best_threshold,
            "n_train": n_train,
            "n_features": n_features,
            "listed_excluded_count": len(excluded_listed),
            "listed_excluded_cols": list(excluded_listed),
            "registry_reconciled": reconciled,
            "reconciliation_note": (
                "Legacy output/metrics.json lists 4 freeze columns and omits AP/ECE/Brier; "
                "models/feature_cols.pkl + model_registry.json exclude all 19 leaky columns."
            ),
        }

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "account_dimension": dim_info,
        "metrics_reconciliation": metrics_info,
    }


def run_diagnostics(root_dir: Path = ROOT_DIR, skip_data: bool = False) -> Dict[str, Any]:
    base = Path(root_dir)
    results: Dict[str, Any] = {}

    results["frozen_motif_catalog"] = check_frozen_motif_catalog(
        base / "configs" / "motif_rules_v1.yaml"
    )
    results["protected_artifacts"] = check_protected_artifacts(base)
    results["model_registry_claims"] = check_model_registry_claims(
        base / "models" / "model_registry.json"
    )

    fcols_path = base / "models" / "feature_cols.pkl"
    v4_path = base / "features" / "all_features_v4.parquet"
    if fcols_path.exists():
        with open(fcols_path, "rb") as f:
            feature_cols = pickle.load(f)
        all_v4_cols = pq.read_schema(v4_path).names if v4_path.exists() else None
        feat_res = check_forbidden_feature_columns(
            feature_cols, all_feature_cols=all_v4_cols, expected_active_count=128
        )
        if v4_path.exists() and all_v4_cols is not None:
            v4_forbidden = sorted(FORBIDDEN_TEST_LABEL_COLS & set(all_v4_cols))
            v4_num_rows = int(pq.read_metadata(v4_path).num_rows)
            feat_res["v4_num_rows"] = v4_num_rows
            feat_res["v4_forbidden_label_cols_found"] = v4_forbidden
            if v4_forbidden:
                feat_res["errors"].append(
                    f"features/all_features_v4.parquet contains forbidden label columns: {v4_forbidden}"
                )
            if v4_num_rows != 160153:
                feat_res["errors"].append(
                    f"features/all_features_v4.parquet row count mismatch: expected 160153, got {v4_num_rows}"
                )
            feat_res["passed"] = len(feat_res["errors"]) == 0
        results["forbidden_feature_columns"] = feat_res
    else:
        results["forbidden_feature_columns"] = {
            "passed": False,
            "errors": ["models/feature_cols.pkl missing"],
        }

    results["sensitivity_claim_boundaries"] = verify_live_sensitivity_contract()

    if not skip_data:
        train_path = base / "data" / "train_labels.parquet"
        eval_train_path = base / "data" / "evaluation" / "train_labels.parquet"
        test_path = base / "data" / "test_accounts.parquet"
        linkage_path = base / "data" / "customer_account_linkage.parquet"
        preds_path = base / "data" / "serving" / "account_predictions.parquet"

        missing_data = [
            p.name
            for p in (train_path, eval_train_path, test_path, linkage_path)
            if not p.exists()
        ]
        if missing_data:
            results["data_partition_checks"] = {
                "passed": False,
                "errors": [f"Missing required parquet files: {missing_data}"],
            }
        else:
            train_df = pd.read_parquet(train_path)
            eval_train_df = pd.read_parquet(eval_train_path)
            test_df = pd.read_parquet(test_path)
            linkage_df = pd.read_parquet(linkage_path)

            results["label_temporal_audit"] = _check_temporal_label_audit(
                train_df, eval_train_df
            )
            results["train_test_leakage_boundaries"] = check_train_test_leakage_boundaries(
                train_df, test_df, linkage_df
            )

            merged_train = train_df[["account_id", "is_mule"]].merge(
                linkage_df[["account_id", "customer_id"]], on="account_id", how="left"
            )
            results["customer_grouped_cv"] = verify_customer_grouped_splits(
                merged_train,
                label_col="is_mule",
                group_col="customer_id",
                n_splits=5,
                random_state=42,
                raise_on_error=False,
            )

            if preds_path.exists():
                pred_meta = pq.read_metadata(preds_path)
                pred_schema = pq.read_schema(preds_path)
                results["serving_predictions_metadata"] = {
                    "passed": pred_meta.num_rows == 160153,
                    "num_rows": int(pred_meta.num_rows),
                    "columns": list(pred_schema.names),
                }

            results["account_dimension_and_metrics_reconciliation"] = (
                check_account_dimension_and_metrics_reconciliation(base)
            )

    all_passed = all(bool(section.get("passed", False)) for section in results.values())
    return {
        "status": "PASS" if all_passed else "FAIL",
        "skip_data": bool(skip_data),
        "zero_untouched_holdout_disclosed": True,
        "pii_exposed": False,
        "checks": results,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only Phase 1C scientific evaluation readiness diagnostics (zero PII)."
    )
    parser.add_argument(
        "--skip-data",
        action="store_true",
        help="Skip loading full label/linkage parquet datasets (run metadata, config, feature, registry, and sensitivity contract checks only).",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional output path to write JSON diagnostics. Defaults to stdout only.",
    )
    args = parser.parse_args(argv)

    report = run_diagnostics(root_dir=ROOT_DIR, skip_data=args.skip_data)
    payload = json.dumps(report, indent=2, sort_keys=False)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")

    print(payload)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
