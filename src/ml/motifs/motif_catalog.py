"""
src/ml/motifs/motif_catalog.py
Loads and validates versioned temporal motif rules and episode grouping rules from configs/motif_rules_v1.yaml.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import yaml

from src.core.config import ROOT_DIR
from src.ml.motifs.contracts import MotifRuleDefinition


DEFAULT_CATALOG_PATH = ROOT_DIR / "configs" / "motif_rules_v1.yaml"


def load_motif_catalog(
    catalog_path: Optional[Path] = None,
) -> Tuple[Dict[str, Any], List[MotifRuleDefinition]]:
    """Load catalogue metadata, episode grouping settings, and typed MotifRuleDefinition list from YAML."""
    path = catalog_path or DEFAULT_CATALOG_PATH
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    ep_cfg = raw.get("episode_grouping", {}) or {}
    meta = {
        "version": str(raw.get("version", "1.0.0")),
        "catalogue_name": str(raw.get("catalogue_name", "MULE-X Temporal Motif Catalogue")),
        "observation_cutoff_utc": str(raw.get("observation_cutoff_utc", "2025-06-30T23:59:59Z")),
        "dataset_history_start_utc": str(raw.get("dataset_history_start_utc", "2020-07-01T00:00:00Z")),
        "max_supporting_transaction_ids": int(raw.get("max_supporting_transaction_ids", 25)),
        "negative_posting_policy": str(raw.get("negative_posting_policy", "ISOLATE_FROM_GROSS_FLOWS")),
        "system_counterparty_ids": [str(x) for x in raw.get("system_counterparty_ids", ["BANK_INTEREST"])],
        "episode_grouping_rule_version": str(ep_cfg.get("rule_version", "episode_v1.0")),
        "episode_default_max_gap_hours": int(ep_cfg.get("default_max_gap_hours", 72)),
        "episode_max_supporting_transaction_ids": min(
            50, int(ep_cfg.get("max_supporting_transaction_ids", 50))
        ),
        "episode_max_gap_hours_by_motif": {
            str(k): int(v) for k, v in (ep_cfg.get("max_gap_hours_by_motif", {}) or {}).items()
        },
    }

    rules = [MotifRuleDefinition(**r) for r in raw.get("rules", [])]
    return meta, rules
