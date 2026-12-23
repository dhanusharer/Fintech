"""
src/ml/temporal/fold_manifest.py
Canonical evaluation split reproduction matching scripts/retrain_leakage_free_ensemble.py:
  StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) grouped by customer_id.

Never stores or leaks target labels inside event sequence tensors; isolates all accounts
and sequence chunks of any customer_id to a single evaluation fold.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.core.config import settings
from src.ml.temporal.event_schema import AccountSequenceChunkRef


SPLIT_CONFIG_VERSION = "sgkf_5_seed42_customer_id_v1"
DATASET_SNAPSHOT_ID = "RBIH_NFPC_PHASE_2_FROZEN_202611"


@dataclass(frozen=True)
class FoldAssignmentRecord:
    account_id: str
    customer_id: str
    split: str          # "train" or "test"
    fold_id: Optional[int]  # 1..5 for train validation fold, None for test
    is_mule: Optional[int]  # Kept strictly in manifest target map, never in features
    has_cross_split_customer_bridge: bool


@dataclass
class FoldManifest:
    split_config_version: str
    dataset_snapshot: str
    n_splits: int
    random_state: int
    shuffle: bool
    group_col: str
    records_by_account: Dict[str, FoldAssignmentRecord]
    fold_summary: Dict[int, Dict[str, float]]
    shared_customer_ids_train_test: Set[str]
    manifest_sha256: str

    def get_account(self, account_id: str) -> Optional[FoldAssignmentRecord]:
        return self.records_by_account.get(account_id)

    def train_accounts_for_eval_fold(self, eval_fold: int) -> List[str]:
        """Return account_ids belonging to the TRAINING side when `eval_fold` is held out."""
        return sorted(
            aid
            for aid, rec in self.records_by_account.items()
            if rec.split == "train" and rec.fold_id is not None and rec.fold_id != eval_fold
        )

    def val_accounts_for_eval_fold(self, eval_fold: int) -> List[str]:
        """Return account_ids belonging to the VALIDATION fold `eval_fold`."""
        return sorted(
            aid
            for aid, rec in self.records_by_account.items()
            if rec.split == "train" and rec.fold_id == eval_fold
        )

    def test_accounts(self) -> List[str]:
        return sorted(
            aid for aid, rec in self.records_by_account.items() if rec.split == "test"
        )

    def label_for(self, account_id: str) -> Optional[int]:
        rec = self.records_by_account.get(account_id)
        return None if rec is None else rec.is_mule


def _compute_manifest_sha256(records: Sequence[FoldAssignmentRecord]) -> str:
    h = hashlib.sha256()
    for rec in sorted(records, key=lambda r: r.account_id):
        line = f"{rec.account_id}|{rec.customer_id}|{rec.split}|{rec.fold_id}|{rec.is_mule}|{int(rec.has_cross_split_customer_bridge)}\n"
        h.update(line.encode("utf-8"))
    return h.hexdigest()


def build_fold_manifest_from_frames(
    train_labels_df: pd.DataFrame,
    linkage_df: pd.DataFrame,
    test_accounts_df: Optional[pd.DataFrame] = None,
    feature_account_ids: Optional[Sequence[str]] = None,
    n_splits: int = 5,
    random_state: int = 42,
    shuffle: bool = True,
    dataset_snapshot: str = DATASET_SNAPSHOT_ID,
) -> FoldManifest:
    """
    Reproduce the canonical StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    customer-grouped split matching scripts/retrain_leakage_free_ensemble.py exactly.
    """
    if "account_id" not in train_labels_df.columns or "is_mule" not in train_labels_df.columns:
        raise ValueError("train_labels_df must contain 'account_id' and 'is_mule'")
    if "account_id" not in linkage_df.columns or "customer_id" not in linkage_df.columns:
        raise ValueError("linkage_df must contain 'account_id' and 'customer_id'")

    merged = train_labels_df[["account_id", "is_mule"]].merge(
        linkage_df[["account_id", "customer_id"]], on="account_id", how="left"
    )
    if feature_account_ids is not None:
        feat_order = pd.DataFrame({"account_id": list(feature_account_ids)})
        merged = merged.merge(feat_order, on="account_id", how="inner")

    if merged["customer_id"].isna().any():
        raise ValueError("Null customer_id encountered in train linkage merge.")
    if merged["is_mule"].isna().any():
        raise ValueError("Null is_mule encountered in train labels.")
    if len(merged) < n_splits:
        raise ValueError(f"Training rows ({len(merged)}) < n_splits ({n_splits}).")

    X_dummy = np.zeros((len(merged), 1), dtype=np.float32)
    y = merged["is_mule"].to_numpy(dtype=np.int64)
    groups = merged["customer_id"].astype(str).to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    fold_ids = np.zeros(len(merged), dtype=np.int64)
    for fold_num, (_, val_idx) in enumerate(sgkf.split(X_dummy, y, groups=groups), start=1):
        fold_ids[val_idx] = fold_num

    if np.any(fold_ids == 0):
        raise AssertionError("Unassigned validation fold encountered during StratifiedGroupKFold.")

    train_customers = set(groups.tolist())
    test_customers: Set[str] = set()
    test_merged = pd.DataFrame(columns=["account_id", "customer_id"])
    if test_accounts_df is not None and len(test_accounts_df) > 0:
        test_merged = test_accounts_df[["account_id"]].merge(
            linkage_df[["account_id", "customer_id"]], on="account_id", how="left"
        )
        if test_merged["customer_id"].isna().any():
            raise ValueError("Null customer_id encountered in test linkage merge.")
        test_customers = set(test_merged["customer_id"].astype(str).tolist())

    shared_customers = train_customers & test_customers

    records_by_account: Dict[str, FoldAssignmentRecord] = {}
    for aid, cid, lbl, fid in zip(
        merged["account_id"].astype(str).tolist(),
        groups.tolist(),
        y.tolist(),
        fold_ids.tolist(),
    ):
        records_by_account[aid] = FoldAssignmentRecord(
            account_id=aid,
            customer_id=cid,
            split="train",
            fold_id=int(fid),
            is_mule=int(lbl),
            has_cross_split_customer_bridge=(cid in shared_customers),
        )

    for aid, cid in zip(
        test_merged.get("account_id", pd.Series([], dtype=str)).astype(str).tolist(),
        test_merged.get("customer_id", pd.Series([], dtype=str)).astype(str).tolist(),
    ):
        if aid in records_by_account:
            raise ValueError(f"Account '{aid}' appears in both train and test!")
        records_by_account[aid] = FoldAssignmentRecord(
            account_id=aid,
            customer_id=cid,
            split="test",
            fold_id=None,
            is_mule=None,
            has_cross_split_customer_bridge=(cid in shared_customers),
        )

    fold_summary: Dict[int, Dict[str, float]] = {}
    for fid in range(1, n_splits + 1):
        mask = fold_ids == fid
        pos = int(y[mask].sum())
        cnt = int(mask.sum())
        fold_summary[fid] = {
            "val_accounts": cnt,
            "val_positives": pos,
            "val_prevalence": round(pos / max(cnt, 1), 8),
            "unique_customers": int(len(set(groups[mask].tolist()))),
        }

    manifest = FoldManifest(
        split_config_version=SPLIT_CONFIG_VERSION,
        dataset_snapshot=dataset_snapshot,
        n_splits=n_splits,
        random_state=random_state,
        shuffle=shuffle,
        group_col="customer_id",
        records_by_account=records_by_account,
        fold_summary=fold_summary,
        shared_customer_ids_train_test=shared_customers,
        manifest_sha256=_compute_manifest_sha256(list(records_by_account.values())),
    )
    verify_fold_manifest(manifest)
    return manifest


def build_canonical_fold_manifest(
    root_dir: Optional[Path] = None,
    include_feature_inner_check: bool = True,
) -> FoldManifest:
    """Load repository Parquet sources and construct the canonical 160,153-account fold manifest."""
    base = Path(root_dir) if root_dir is not None else settings.data_dir.parent
    train_df = pd.read_parquet(base / "data" / "train_labels.parquet")
    test_df = pd.read_parquet(base / "data" / "test_accounts.parquet")
    linkage_df = pd.read_parquet(base / "data" / "customer_account_linkage.parquet")

    feat_ids: Optional[List[str]] = None
    feat_path = base / "features" / "all_features_v4.parquet"
    if include_feature_inner_check and feat_path.exists():
        feat_ids = pd.read_parquet(feat_path, columns=["account_id"])["account_id"].astype(str).tolist()

    return build_fold_manifest_from_frames(
        train_labels_df=train_df,
        linkage_df=linkage_df,
        test_accounts_df=test_df,
        feature_account_ids=feat_ids,
        n_splits=5,
        random_state=42,
        shuffle=True,
    )


def verify_fold_manifest(manifest: FoldManifest) -> None:
    """Assert zero customer-level leakage across folds and disjoint train/test membership."""
    customer_folds: Dict[str, Set[int]] = {}
    customer_splits: Dict[str, Set[str]] = {}
    for rec in manifest.records_by_account.values():
        customer_splits.setdefault(rec.customer_id, set()).add(rec.split)
        if rec.split == "train":
            if rec.fold_id is None or not (1 <= rec.fold_id <= manifest.n_splits):
                raise AssertionError(f"Invalid fold_id for train account {rec.account_id}: {rec.fold_id}")
            customer_folds.setdefault(rec.customer_id, set()).add(rec.fold_id)
        else:
            if rec.fold_id is not None:
                raise AssertionError(f"Test account {rec.account_id} must not carry a CV fold_id")

    leaky_customers = [cid for cid, fset in customer_folds.items() if len(fset) > 1]
    if leaky_customers:
        raise AssertionError(
            f"Customer-level cross-fold leakage detected for {len(leaky_customers)} customer(s): {leaky_customers[:5]}"
        )


def attach_chunk_fold_membership(
    chunks: Sequence[AccountSequenceChunkRef],
    manifest: FoldManifest,
) -> List[AccountSequenceChunkRef]:
    """Attach canonical customer/fold membership to every sequence chunk of an account."""
    out: List[AccountSequenceChunkRef] = []
    for ch in chunks:
        rec = manifest.get_account(ch.account_id)
        if rec is None:
            raise KeyError(f"Account '{ch.account_id}' absent from FoldManifest")
        out.append(
            ch.model_copy(
                update={
                    "customer_id": rec.customer_id,
                    "fold_id": rec.fold_id,
                    "split_membership": rec.split,
                }
            )
        )
    return out


def export_fold_manifest_parquet(
    manifest: FoldManifest,
    output_path: Path,
    account_subset: Optional[Sequence[str]] = None,
) -> Path:
    """Write PII-free fold manifest table to an external / non-protected Parquet file."""
    rows: List[Dict[str, object]] = []
    keys = (
        sorted(account_subset)
        if account_subset is not None
        else sorted(manifest.records_by_account.keys())
    )
    for aid in keys:
        rec = manifest.records_by_account[aid]
        rows.append(
            {
                "account_id": rec.account_id,
                "customer_id": rec.customer_id,
                "split": rec.split,
                "fold_id": rec.fold_id if rec.fold_id is not None else -1,
                "has_cross_split_customer_bridge": rec.has_cross_split_customer_bridge,
                "dataset_snapshot": manifest.dataset_snapshot,
                "split_config_version": manifest.split_config_version,
            }
        )
    df = pd.DataFrame(rows)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return out


def save_fold_manifest_metadata_json(manifest: FoldManifest, output_path: Path) -> Path:
    payload = {
        "split_config_version": manifest.split_config_version,
        "dataset_snapshot": manifest.dataset_snapshot,
        "n_splits": manifest.n_splits,
        "random_state": manifest.random_state,
        "shuffle": manifest.shuffle,
        "group_col": manifest.group_col,
        "total_accounts": len(manifest.records_by_account),
        "train_accounts": sum(1 for r in manifest.records_by_account.values() if r.split == "train"),
        "test_accounts": sum(1 for r in manifest.records_by_account.values() if r.split == "test"),
        "shared_customer_ids_train_test_count": len(manifest.shared_customer_ids_train_test),
        "fold_summary": manifest.fold_summary,
        "manifest_sha256": manifest.manifest_sha256,
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out
