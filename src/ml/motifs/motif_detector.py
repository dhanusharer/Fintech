"""
src/ml/motifs/motif_detector.py
Deterministic, explainable Temporal Motif Detection core and episode grouper (Phase 1B).
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from src.data.store import account_store
from src.ml.motifs.contracts import (
    AccountMotifAnalysisResult,
    DetectionStatus,
    HistoryCoverageReport,
    MotifEpisode,
    MotifInstance,
    MotifRuleDefinition,
    MotifRuleEvaluation,
    MotifType,
    NegativePostingClass,
    RuleStatus,
)
from src.ml.motifs.motif_catalog import load_motif_catalog
from src.ml.motifs.transaction_semantics import (
    PartitionLoadMetadata,
    load_account_transactions_with_coverage,
    normalize_and_classify_transactions,
)


def _deterministic_motif_id(
    account_id: str,
    rule_id: str,
    rule_version: str,
    window_start: str,
    window_end: str,
    supporting_ids: List[str],
) -> str:
    payload = json.dumps(
        {
            "account_id": account_id,
            "rule_id": rule_id,
            "rule_version": rule_version,
            "window_start": window_start,
            "window_end": window_end,
            "supporting_ids": sorted(supporting_ids),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"MOTIF-{hashlib.sha256(payload).hexdigest()[:12].upper()}"


def _deterministic_episode_id(
    account_id: str,
    motif_type: str,
    episode_grouping_rule_version: str,
    first_observed_at: str,
    last_observed_at: str,
    supporting_motif_ids: List[str],
) -> str:
    payload = json.dumps(
        {
            "account_id": account_id,
            "motif_type": motif_type,
            "episode_grouping_rule_version": episode_grouping_rule_version,
            "first_observed_at": first_observed_at,
            "last_observed_at": last_observed_at,
            "supporting_motif_ids": sorted(supporting_motif_ids),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"EP-{hashlib.sha256(payload).hexdigest()[:12].upper()}"


def _to_iso_utc(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_utc_ns(iso_str: str) -> int:
    ts = pd.Timestamp(iso_str)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return int(ts.value)


def _select_non_overlapping(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Deterministically select non-overlapping windows prioritizing higher event count / impact,
    with earliest start timestamp and lexical ID as deterministic tie-breakers.
    """
    ordered = sorted(
        candidates,
        key=lambda c: (
            -int(c["score_rank"]),
            c["start_ns"],
            c["end_ns"],
            c["supporting_ids"][0] if c["supporting_ids"] else "",
        ),
    )
    selected: List[Dict[str, Any]] = []
    for cand in ordered:
        overlap = any(
            not (cand["end_ns"] < s["start_ns"] or cand["start_ns"] > s["end_ns"])
            for s in selected
        )
        if not overlap:
            selected.append(cand)
    selected.sort(key=lambda c: (c["start_ns"], c["end_ns"]))
    return selected


def group_motifs_into_episodes(
    account_id: str,
    motifs: List[MotifInstance],
    max_gap_hours_by_motif: Optional[Dict[str, int]] = None,
    default_max_gap_hours: int = 72,
    episode_grouping_rule_version: str = "episode_v1.0",
    max_supporting_transaction_ids: int = 50,
    full_ids_by_motif_id: Optional[Dict[str, List[str]]] = None,
) -> List[MotifEpisode]:
    """
    Group temporally proximate same-type MotifInstance windows into MotifEpisode objects
    without altering or discarding any underlying MotifInstance records.
    Consecutive windows of the same motif_type are merged iff
    (next.window_start - current_episode.last_observed_at) <= max_gap_hours.
    """
    if not motifs:
        return []

    gap_map = max_gap_hours_by_motif or {}
    max_ep_support = min(50, max(1, int(max_supporting_transaction_ids)))

    by_type: Dict[MotifType, List[MotifInstance]] = {}
    for m in motifs:
        by_type.setdefault(m.motif_type, []).append(m)

    episodes: List[MotifEpisode] = []
    for mtype in sorted(by_type.keys(), key=lambda t: t.value):
        max_gap_hours = int(gap_map.get(mtype.value, default_max_gap_hours))
        max_gap_ns = max_gap_hours * 3600 * 1_000_000_000

        ordered_instances = sorted(
            by_type[mtype],
            key=lambda m: (_parse_iso_utc_ns(m.window_start), _parse_iso_utc_ns(m.window_end), m.motif_id),
        )

        groups: List[List[MotifInstance]] = []
        current_group: List[MotifInstance] = []
        current_last_ns = 0

        for inst in ordered_instances:
            start_ns = _parse_iso_utc_ns(inst.window_start)
            end_ns = _parse_iso_utc_ns(inst.window_end)
            if not current_group:
                current_group = [inst]
                current_last_ns = end_ns
                continue

            if (start_ns - current_last_ns) <= max_gap_ns:
                current_group.append(inst)
                if end_ns > current_last_ns:
                    current_last_ns = end_ns
            else:
                groups.append(current_group)
                current_group = [inst]
                current_last_ns = end_ns

        if current_group:
            groups.append(current_group)

        for grp in groups:
            first_inst = min(grp, key=lambda m: _parse_iso_utc_ns(m.window_start))
            last_inst = max(grp, key=lambda m: _parse_iso_utc_ns(m.window_end))
            first_at = first_inst.window_start
            last_at = last_inst.window_end
            supp_motif_ids = [m.motif_id for m in grp]

            unique_tids_set = set()
            any_member_truncated = False
            for m in grp:
                if full_ids_by_motif_id is not None and m.motif_id in full_ids_by_motif_id:
                    unique_tids_set.update(full_ids_by_motif_id[m.motif_id])
                else:
                    unique_tids_set.update(m.supporting_transaction_ids)
                    if m.supporting_ids_truncated:
                        any_member_truncated = True

            sorted_tids = sorted(unique_tids_set)
            ep_truncated = (len(sorted_tids) > max_ep_support) or any_member_truncated
            bounded_tids = sorted_tids[:max_ep_support]

            ep_id = _deterministic_episode_id(
                account_id=account_id,
                motif_type=mtype.value,
                episode_grouping_rule_version=episode_grouping_rule_version,
                first_observed_at=first_at,
                last_observed_at=last_at,
                supporting_motif_ids=supp_motif_ids,
            )
            episodes.append(
                MotifEpisode(
                    episode_id=ep_id,
                    account_id=account_id,
                    motif_type=mtype,
                    rule_id=grp[0].rule_id,
                    rule_version=grp[0].rule_version,
                    rule_status=grp[0].rule_status,
                    first_observed_at=first_at,
                    last_observed_at=last_at,
                    window_count=len(grp),
                    unique_transaction_count=len(sorted_tids),
                    supporting_motif_ids=supp_motif_ids,
                    supporting_transaction_ids=bounded_tids,
                    supporting_ids_truncated=ep_truncated,
                    max_gap_hours_applied=max_gap_hours,
                    episode_grouping_rule_version=episode_grouping_rule_version,
                    limitations=grp[0].limitations,
                )
            )

    episodes.sort(key=lambda ep: (_parse_iso_utc_ns(ep.first_observed_at), ep.motif_type.value, ep.episode_id))
    return episodes


class TemporalMotifDetector:
    """Deterministic account-level temporal motif detector using versioned YAML catalogue rules."""

    def __init__(self, catalog_path: Optional[Path] = None):
        self.meta, self.rules = load_motif_catalog(catalog_path)

    def _build_instance(
        self,
        account_id: str,
        rule: MotifRuleDefinition,
        cand: Dict[str, Any],
        coverage: HistoryCoverageReport,
        generated_at: str,
        max_support_ids: int,
    ) -> Tuple[MotifInstance, List[str]]:
        all_ids = sorted(set(cand["supporting_ids"]))
        truncated = len(all_ids) > max_support_ids
        bounded_ids = all_ids[:max_support_ids]
        w_start = cand["window_start"]
        w_end = cand["window_end"]
        inst = MotifInstance(
            motif_id=_deterministic_motif_id(
                account_id, rule.rule_id, rule.rule_version, w_start, w_end, all_ids
            ),
            account_id=account_id,
            motif_type=rule.motif_type,
            rule_id=rule.rule_id,
            rule_version=rule.rule_version,
            rule_status=rule.status,
            window_start=w_start,
            window_end=w_end,
            transaction_count=int(cand["transaction_count"]),
            counterparty_count=cand.get("counterparty_count"),
            total_inflow=cand.get("total_inflow"),
            total_outflow=cand.get("total_outflow"),
            supporting_transaction_ids=bounded_ids,
            total_supporting_events=len(all_ids),
            supporting_ids_truncated=truncated,
            observation_cutoff=coverage.observation_cutoff,
            history_coverage=coverage,
            detection_status=DetectionStatus.DETECTED,
            limitations=rule.limitations.strip(),
            evidence_metadata=cand.get("metadata", {}),
            generated_at=generated_at,
        )
        return inst, all_ids

    def _detect_fan(
        self,
        df: pd.DataFrame,
        rule: MotifRuleDefinition,
        target_flow: NegativePostingClass,
    ) -> List[Dict[str, Any]]:
        sub = df[
            (df["flow_class"] == target_flow.value)
            & (df["cp_clean"].notna())
            & (~df["is_system_counterparty"])
        ].copy()
        min_tx_amt = float(rule.amount_conditions.get("min_transaction_amount_inr", 0.0))
        if min_tx_amt > 0:
            sub = sub[sub["amount_num"] >= min_tx_amt]
        if len(sub) < rule.min_event_count:
            return []

        sub = sub.reset_index(drop=True)
        ns_arr = sub["ts_utc"].astype("int64").tolist()
        amt_arr = sub["amount_num"].tolist()
        cp_arr = sub["cp_clean"].tolist()
        tid_arr = sub["transaction_id"].tolist()
        win_ns = int(rule.time_window_hours) * 3600 * 1_000_000_000
        min_cp = int(rule.min_counterparty_count or 1)
        min_win_vol = float(
            rule.amount_conditions.get(
                "min_window_total_inflow_inr"
                if target_flow == NegativePostingClass.POSITIVE_INFLOW
                else "min_window_total_outflow_inr",
                0.0,
            )
        )

        candidates: List[Dict[str, Any]] = []
        n = len(sub)
        j = 0
        for i in range(n):
            if j < i:
                j = i
            while j < n and (ns_arr[j] - ns_arr[i]) <= win_ns:
                j += 1
            cnt = j - i
            if cnt < rule.min_event_count:
                continue
            win_cps = set(cp_arr[i:j])
            if len(win_cps) < min_cp:
                continue
            win_vol = round(float(sum(amt_arr[i:j])), 2)
            if win_vol < min_win_vol:
                continue
            is_in = target_flow == NegativePostingClass.POSITIVE_INFLOW
            candidates.append(
                {
                    "start_ns": ns_arr[i],
                    "end_ns": ns_arr[j - 1],
                    "window_start": _to_iso_utc(sub["ts_utc"].iloc[i]),
                    "window_end": _to_iso_utc(sub["ts_utc"].iloc[j - 1]),
                    "transaction_count": cnt,
                    "counterparty_count": len(win_cps),
                    "total_inflow": win_vol if is_in else 0.0,
                    "total_outflow": 0.0 if is_in else win_vol,
                    "supporting_ids": tid_arr[i:j],
                    "score_rank": len(win_cps) * 1000 + cnt,
                    "metadata": {"direction": "INFLOW" if is_in else "OUTFLOW", "excluded_system_cps": True},
                }
            )
        return _select_non_overlapping(candidates)

    def _detect_rapid_inflow_outflow(
        self,
        df: pd.DataFrame,
        rule: MotifRuleDefinition,
    ) -> List[Dict[str, Any]]:
        pos = df[
            df["flow_class"].isin(
                [NegativePostingClass.POSITIVE_INFLOW.value, NegativePostingClass.POSITIVE_OUTFLOW.value]
            )
        ].reset_index(drop=True)
        if len(pos) < rule.min_event_count:
            return []

        win_ns = int(rule.time_window_hours) * 3600 * 1_000_000_000
        min_inflow = float(rule.amount_conditions.get("min_inflow_amount_inr", 10000.0))
        min_ratio = float(rule.amount_conditions.get("min_outflow_to_inflow_ratio", 0.75))
        max_ratio = float(rule.amount_conditions.get("max_outflow_to_inflow_ratio", 1.50))

        ns_arr = pos["ts_utc"].astype("int64").tolist()
        cls_arr = pos["flow_class"].tolist()
        amt_arr = pos["amount_num"].tolist()
        cp_arr = pos["cp_clean"].tolist()
        tid_arr = pos["transaction_id"].tolist()

        candidates: List[Dict[str, Any]] = []
        n = len(pos)
        for i in range(n):
            if cls_arr[i] != NegativePostingClass.POSITIVE_INFLOW.value:
                continue
            in_amt = amt_arr[i]
            if in_amt < min_inflow:
                continue

            j = i + 1
            sub_out_idx: List[int] = []
            while j < n and (ns_arr[j] - ns_arr[i]) <= win_ns:
                if cls_arr[j] == NegativePostingClass.POSITIVE_OUTFLOW.value:
                    sub_out_idx.append(j)
                j += 1

            if not sub_out_idx:
                continue

            # Accumulate outflows chronologically until ratio enters [min_ratio, max_ratio] or window ends
            cum_out = 0.0
            matched_out_idx: List[int] = []
            for idx in sub_out_idx:
                cum_out += amt_arr[idx]
                matched_out_idx.append(idx)
                ratio = cum_out / max(in_amt, 1e-9)
                if min_ratio <= ratio <= max_ratio:
                    break
                if ratio > max_ratio:
                    break

            final_ratio = cum_out / max(in_amt, 1e-9)
            if not (min_ratio <= final_ratio <= max_ratio):
                continue

            end_idx = matched_out_idx[-1]
            span_in_idx = [k for k in range(i, end_idx + 1) if cls_arr[k] == NegativePostingClass.POSITIVE_INFLOW.value]
            tot_in = round(float(sum(amt_arr[k] for k in span_in_idx)), 2)
            tot_out = round(float(cum_out), 2)
            span_ratio = tot_out / max(tot_in, 1e-9)
            if span_ratio < min_ratio:
                continue

            all_idx = span_in_idx + matched_out_idx
            cps = {cp_arr[k] for k in all_idx if cp_arr[k] is not None}
            supp_ids = [tid_arr[k] for k in sorted(all_idx)]
            candidates.append(
                {
                    "start_ns": ns_arr[i],
                    "end_ns": ns_arr[end_idx],
                    "window_start": _to_iso_utc(pos["ts_utc"].iloc[i]),
                    "window_end": _to_iso_utc(pos["ts_utc"].iloc[end_idx]),
                    "transaction_count": len(supp_ids),
                    "counterparty_count": len(cps),
                    "total_inflow": tot_in,
                    "total_outflow": tot_out,
                    "supporting_ids": supp_ids,
                    "score_rank": int(round(tot_out)),
                    "metadata": {
                        "outflow_to_inflow_ratio": round(span_ratio, 4),
                        "funds_tracing_verified": False,
                        "note": "Temporal proximity only; no end-to-end remittance link exists.",
                    },
                }
            )
        return _select_non_overlapping(candidates)

    def _detect_burst_activity(
        self,
        df: pd.DataFrame,
        rule: MotifRuleDefinition,
        coverage: HistoryCoverageReport,
    ) -> Tuple[DetectionStatus, str, List[Dict[str, Any]]]:
        pos = df[
            df["flow_class"].isin(
                [NegativePostingClass.POSITIVE_INFLOW.value, NegativePostingClass.POSITIVE_OUTFLOW.value]
            )
        ].reset_index(drop=True)

        if coverage.observed_span_days < rule.required_history_days or len(pos) < rule.min_baseline_events:
            return (
                DetectionStatus.INSUFFICIENT_HISTORY,
                f"Requires >= {rule.required_history_days} days span and >= {rule.min_baseline_events} positive events "
                f"(observed {coverage.observed_span_days} days, {len(pos)} events).",
                [],
            )

        baseline_daily_rate = len(pos) / max(float(coverage.observed_span_days), 1.0)
        mult = float(rule.amount_conditions.get("min_velocity_multiplier", 3.0))
        req_count = max(int(rule.min_event_count), int(round(baseline_daily_rate * mult)))

        win_ns = int(rule.time_window_hours) * 3600 * 1_000_000_000
        ns_arr = pos["ts_utc"].astype("int64").tolist()
        cls_arr = pos["flow_class"].tolist()
        amt_arr = pos["amount_num"].tolist()
        cp_arr = pos["cp_clean"].tolist()
        tid_arr = pos["transaction_id"].tolist()

        candidates: List[Dict[str, Any]] = []
        n = len(pos)
        j = 0
        for i in range(n):
            if j < i:
                j = i
            while j < n and (ns_arr[j] - ns_arr[i]) <= win_ns:
                j += 1
            cnt = j - i
            if cnt < req_count:
                continue
            in_sum = round(
                float(sum(amt_arr[k] for k in range(i, j) if cls_arr[k] == NegativePostingClass.POSITIVE_INFLOW.value)),
                2,
            )
            out_sum = round(
                float(sum(amt_arr[k] for k in range(i, j) if cls_arr[k] == NegativePostingClass.POSITIVE_OUTFLOW.value)),
                2,
            )
            cps = {cp_arr[k] for k in range(i, j) if cp_arr[k] is not None and cp_arr[k] not in self.meta["system_counterparty_ids"]}
            candidates.append(
                {
                    "start_ns": ns_arr[i],
                    "end_ns": ns_arr[j - 1],
                    "window_start": _to_iso_utc(pos["ts_utc"].iloc[i]),
                    "window_end": _to_iso_utc(pos["ts_utc"].iloc[j - 1]),
                    "transaction_count": cnt,
                    "counterparty_count": len(cps),
                    "total_inflow": in_sum,
                    "total_outflow": out_sum,
                    "supporting_ids": tid_arr[i:j],
                    "score_rank": cnt,
                    "metadata": {
                        "baseline_daily_rate": round(baseline_daily_rate, 3),
                        "velocity_multiplier": round(cnt / max(baseline_daily_rate, 1e-6), 2),
                    },
                }
            )
        selected = _select_non_overlapping(candidates)
        if not selected:
            return DetectionStatus.NOT_DETECTED, "No window exceeded baseline velocity threshold.", []
        return DetectionStatus.DETECTED, f"Detected {len(selected)} burst activity window(s).", selected

    def _detect_dormant_to_active(
        self,
        df: pd.DataFrame,
        rule: MotifRuleDefinition,
        coverage: HistoryCoverageReport,
    ) -> Tuple[DetectionStatus, str, List[Dict[str, Any]]]:
        pos = df[
            df["flow_class"].isin(
                [NegativePostingClass.POSITIVE_INFLOW.value, NegativePostingClass.POSITIVE_OUTFLOW.value]
            )
        ].reset_index(drop=True)

        if coverage.observed_span_days < rule.required_history_days or len(pos) < rule.min_baseline_events:
            return (
                DetectionStatus.INSUFFICIENT_HISTORY,
                f"Requires >= {rule.required_history_days} days span and >= {rule.min_baseline_events} events "
                f"(observed {coverage.observed_span_days} days, {len(pos)} events).",
                [],
            )

        min_gap_days = float(rule.amount_conditions.get("min_inactivity_gap_days", 90))
        min_gap_ns = int(min_gap_days * 86400 * 1_000_000_000)
        act_win_ns = int(rule.time_window_hours) * 3600 * 1_000_000_000

        ns_arr = pos["ts_utc"].astype("int64").tolist()
        cls_arr = pos["flow_class"].tolist()
        amt_arr = pos["amount_num"].tolist()
        cp_arr = pos["cp_clean"].tolist()
        tid_arr = pos["transaction_id"].tolist()

        candidates: List[Dict[str, Any]] = []
        n = len(pos)
        for idx in range(1, n):
            gap_ns = ns_arr[idx] - ns_arr[idx - 1]
            if gap_ns < min_gap_ns:
                continue
            j = idx
            while j < n and (ns_arr[j] - ns_arr[idx]) <= act_win_ns:
                j += 1
            cnt = j - idx
            if cnt < rule.min_event_count:
                continue
            in_sum = round(
                float(sum(amt_arr[k] for k in range(idx, j) if cls_arr[k] == NegativePostingClass.POSITIVE_INFLOW.value)),
                2,
            )
            out_sum = round(
                float(sum(amt_arr[k] for k in range(idx, j) if cls_arr[k] == NegativePostingClass.POSITIVE_OUTFLOW.value)),
                2,
            )
            cps = {cp_arr[k] for k in range(idx, j) if cp_arr[k] is not None and cp_arr[k] not in self.meta["system_counterparty_ids"]}
            gap_days = round(gap_ns / (86400.0 * 1e9), 2)
            candidates.append(
                {
                    "start_ns": ns_arr[idx],
                    "end_ns": ns_arr[j - 1],
                    "window_start": _to_iso_utc(pos["ts_utc"].iloc[idx]),
                    "window_end": _to_iso_utc(pos["ts_utc"].iloc[j - 1]),
                    "transaction_count": cnt,
                    "counterparty_count": len(cps),
                    "total_inflow": in_sum,
                    "total_outflow": out_sum,
                    "supporting_ids": tid_arr[idx:j],
                    "score_rank": int(round(gap_days)) * 100 + cnt,
                    "metadata": {
                        "preceding_inactivity_gap_days": gap_days,
                        "prior_observed_tx_id": tid_arr[idx - 1],
                        "left_censored_account": coverage.left_censored,
                    },
                }
            )
        selected = _select_non_overlapping(candidates)
        if not selected:
            return DetectionStatus.NOT_DETECTED, "No inactivity gap >= 90 days followed by reactivation burst observed.", []
        return DetectionStatus.DETECTED, f"Detected {len(selected)} post-dormancy reactivation window(s).", selected

    def _detect_repeated_amount(
        self,
        df: pd.DataFrame,
        rule: MotifRuleDefinition,
    ) -> List[Dict[str, Any]]:
        pos = df[
            df["flow_class"].isin(
                [NegativePostingClass.POSITIVE_INFLOW.value, NegativePostingClass.POSITIVE_OUTFLOW.value]
            )
        ].copy()
        decimals = int(rule.amount_conditions.get("exact_round_decimals", 2))
        min_amt = float(rule.amount_conditions.get("min_transaction_amount_inr", 500.0))
        pos = pos[pos["amount_num"] >= min_amt]
        if len(pos) < rule.min_event_count:
            return []

        pos["amt_key"] = pos["amount_num"].round(decimals)
        win_ns = int(rule.time_window_hours) * 3600 * 1_000_000_000

        candidates: List[Dict[str, Any]] = []
        for amt_key, grp in pos.groupby("amt_key", sort=True):
            if len(grp) < rule.min_event_count:
                continue
            grp = grp.sort_values(by=["ts_utc", "transaction_id"]).reset_index(drop=True)
            ns_arr = grp["ts_utc"].astype("int64").tolist()
            cls_arr = grp["flow_class"].tolist()
            amt_arr = grp["amount_num"].tolist()
            cp_arr = grp["cp_clean"].tolist()
            tid_arr = grp["transaction_id"].tolist()

            n = len(grp)
            j = 0
            for i in range(n):
                if j < i:
                    j = i
                while j < n and (ns_arr[j] - ns_arr[i]) <= win_ns:
                    j += 1
                cnt = j - i
                if cnt < rule.min_event_count:
                    continue
                in_sum = round(
                    float(sum(amt_arr[k] for k in range(i, j) if cls_arr[k] == NegativePostingClass.POSITIVE_INFLOW.value)),
                    2,
                )
                out_sum = round(
                    float(sum(amt_arr[k] for k in range(i, j) if cls_arr[k] == NegativePostingClass.POSITIVE_OUTFLOW.value)),
                    2,
                )
                cps = {cp_arr[k] for k in range(i, j) if cp_arr[k] is not None}
                candidates.append(
                    {
                        "start_ns": ns_arr[i],
                        "end_ns": ns_arr[j - 1],
                        "window_start": _to_iso_utc(grp["ts_utc"].iloc[i]),
                        "window_end": _to_iso_utc(grp["ts_utc"].iloc[j - 1]),
                        "transaction_count": cnt,
                        "counterparty_count": len(cps),
                        "total_inflow": in_sum,
                        "total_outflow": out_sum,
                        "supporting_ids": tid_arr[i:j],
                        "score_rank": cnt * 100 + int(float(amt_key)),
                        "metadata": {
                            "repeated_amount_inr": float(amt_key),
                            "exploratory_only": True,
                        },
                    }
                )
        return _select_non_overlapping(candidates)

    def detect_from_dataframe(
        self,
        account_id: str,
        raw_df: pd.DataFrame,
        account_opening_date: Optional[str] = None,
        generated_at: Optional[str] = None,
        raw_events_scanned: Optional[int] = None,
        history_truncated: bool = False,
        truncation_limit: Optional[int] = None,
        rules_override: Optional[List[MotifRuleDefinition]] = None,
        load_metadata: Optional[PartitionLoadMetadata] = None,
    ) -> AccountMotifAnalysisResult:
        """Execute all configured temporal motif rules on an account transaction slice."""
        cutoff = self.meta["observation_cutoff_utc"]
        hist_start = self.meta["dataset_history_start_utc"]
        max_support = int(self.meta["max_supporting_transaction_ids"])
        ts_now = generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        clean_df, coverage, direction_verified = normalize_and_classify_transactions(
            raw_df=raw_df,
            account_id=account_id,
            observation_cutoff=cutoff,
            dataset_history_start=hist_start,
            account_opening_date=account_opening_date,
            system_counterparties=self.meta["system_counterparty_ids"],
            raw_events_scanned=raw_events_scanned,
            history_truncated=history_truncated,
            truncation_limit=truncation_limit,
            load_metadata=load_metadata,
        )

        active_rules = rules_override if rules_override is not None else self.rules
        evaluations: List[MotifRuleEvaluation] = []
        motifs: List[MotifInstance] = []
        full_ids_by_motif_id: Dict[str, List[str]] = {}

        direction_dependent = {
            MotifType.FAN_IN,
            MotifType.FAN_OUT,
            MotifType.RAPID_INFLOW_OUTFLOW,
        }

        for rule in active_rules:
            if rule.status == RuleStatus.DISABLED:
                evaluations.append(
                    MotifRuleEvaluation(
                        rule_id=rule.rule_id,
                        rule_version=rule.rule_version,
                        motif_type=rule.motif_type,
                        rule_status=rule.status,
                        detection_status=DetectionStatus.DISABLED,
                        candidate_count=0,
                        reason="Rule disabled in motif catalogue configuration.",
                        limitations=rule.limitations.strip(),
                    )
                )
                continue

            if rule.motif_type in direction_dependent and not direction_verified:
                evaluations.append(
                    MotifRuleEvaluation(
                        rule_id=rule.rule_id,
                        rule_version=rule.rule_version,
                        motif_type=rule.motif_type,
                        rule_status=rule.status,
                        detection_status=DetectionStatus.UNSUPPORTED,
                        candidate_count=0,
                        reason="Direction semantics unverified due to unrecognized txn_type values.",
                        limitations=rule.limitations.strip(),
                    )
                )
                continue

            if coverage.valid_events_retained < rule.min_baseline_events or coverage.observed_span_days < rule.required_history_days:
                if rule.motif_type in {MotifType.BURST_ACTIVITY, MotifType.DORMANT_TO_ACTIVE} or coverage.valid_events_retained == 0:
                    evaluations.append(
                        MotifRuleEvaluation(
                            rule_id=rule.rule_id,
                            rule_version=rule.rule_version,
                            motif_type=rule.motif_type,
                            rule_status=rule.status,
                            detection_status=DetectionStatus.INSUFFICIENT_HISTORY,
                            candidate_count=0,
                            reason=(
                                f"Observed coverage ({coverage.observed_span_days} days, "
                                f"{coverage.valid_events_retained} events) below required minimum "
                                f"({rule.required_history_days} days, {rule.min_baseline_events} events)."
                            ),
                            limitations=rule.limitations.strip(),
                        )
                    )
                    continue

            cands: List[Dict[str, Any]] = []
            if rule.motif_type == MotifType.FAN_IN:
                cands = self._detect_fan(clean_df, rule, NegativePostingClass.POSITIVE_INFLOW)
                status = DetectionStatus.DETECTED if cands else DetectionStatus.NOT_DETECTED
                reason = f"Detected {len(cands)} incoming fan-in window(s)." if cands else "No fan-in window met thresholds."
            elif rule.motif_type == MotifType.FAN_OUT:
                cands = self._detect_fan(clean_df, rule, NegativePostingClass.POSITIVE_OUTFLOW)
                status = DetectionStatus.DETECTED if cands else DetectionStatus.NOT_DETECTED
                reason = f"Detected {len(cands)} outgoing fan-out window(s)." if cands else "No fan-out window met thresholds."
            elif rule.motif_type == MotifType.RAPID_INFLOW_OUTFLOW:
                cands = self._detect_rapid_inflow_outflow(clean_df, rule)
                status = DetectionStatus.DETECTED if cands else DetectionStatus.NOT_DETECTED
                reason = (
                    f"Detected {len(cands)} temporal inflow-outflow proximity sequence(s)."
                    if cands
                    else "No rapid inflow-outflow proximity sequence met thresholds."
                )
            elif rule.motif_type == MotifType.BURST_ACTIVITY:
                status, reason, cands = self._detect_burst_activity(clean_df, rule, coverage)
            elif rule.motif_type == MotifType.DORMANT_TO_ACTIVE:
                status, reason, cands = self._detect_dormant_to_active(clean_df, rule, coverage)
            elif rule.motif_type == MotifType.REPEATED_AMOUNT_PATTERN:
                cands = self._detect_repeated_amount(clean_df, rule)
                status = DetectionStatus.DETECTED if cands else DetectionStatus.NOT_DETECTED
                reason = f"Detected {len(cands)} repeated-amount cluster(s)." if cands else "No repeated-amount cluster met thresholds."
            else:
                status = DetectionStatus.UNSUPPORTED
                reason = f"Unsupported motif_type: {rule.motif_type}"

            for c in cands:
                inst, all_ids = self._build_instance(
                    account_id=account_id,
                    rule=rule,
                    cand=c,
                    coverage=coverage,
                    generated_at=ts_now,
                    max_support_ids=max_support,
                )
                motifs.append(inst)
                full_ids_by_motif_id[inst.motif_id] = all_ids

            evaluations.append(
                MotifRuleEvaluation(
                    rule_id=rule.rule_id,
                    rule_version=rule.rule_version,
                    motif_type=rule.motif_type,
                    rule_status=rule.status,
                    detection_status=status,
                    candidate_count=len(cands),
                    reason=reason,
                    limitations=rule.limitations.strip(),
                )
            )

        motifs.sort(key=lambda m: (m.window_start, m.rule_id, m.motif_id))
        ep_ver = str(self.meta.get("episode_grouping_rule_version", "episode_v1.0"))
        episodes = group_motifs_into_episodes(
            account_id=account_id,
            motifs=motifs,
            max_gap_hours_by_motif=self.meta.get("episode_max_gap_hours_by_motif"),
            default_max_gap_hours=int(self.meta.get("episode_default_max_gap_hours", 72)),
            episode_grouping_rule_version=ep_ver,
            max_supporting_transaction_ids=int(self.meta.get("episode_max_supporting_transaction_ids", 50)),
            full_ids_by_motif_id=full_ids_by_motif_id,
        )

        return AccountMotifAnalysisResult(
            account_id=account_id,
            catalogue_version=str(self.meta["version"]),
            episode_grouping_rule_version=ep_ver,
            observation_cutoff=cutoff,
            direction_semantics_verified=direction_verified,
            coverage_status=coverage.coverage_status,
            partitions_examined=list(coverage.partitions_examined),
            history_coverage=coverage,
            rule_evaluations=evaluations,
            motifs=motifs,
            episodes=episodes,
            generated_at=ts_now,
        )

    def detect_for_account(
        self,
        account_id: str,
        txn_files: Optional[List[str]] = None,
        max_events: Optional[int] = None,
        account_opening_date: Optional[str] = None,
        generated_at: Optional[str] = None,
    ) -> AccountMotifAnalysisResult:
        """Load complete (or explicitly capped) account history via footer-pruned DuckDB query and run motif detection."""
        opening_date = account_opening_date
        if opening_date is None and account_store.is_loaded and account_store.has_account(account_id):
            rec = account_store.get_account_record(account_id)
            opening_date = rec.get("account_opening_date")

        raw_df, load_meta = load_account_transactions_with_coverage(
            account_id=account_id,
            txn_files=txn_files,
            max_events=max_events,
        )
        return self.detect_from_dataframe(
            account_id=account_id,
            raw_df=raw_df,
            account_opening_date=str(opening_date) if opening_date else None,
            generated_at=generated_at,
            raw_events_scanned=load_meta.total_raw_rows,
            history_truncated=load_meta.history_truncated,
            truncation_limit=max_events if load_meta.history_truncated else None,
            load_metadata=load_meta,
        )


motif_detector = TemporalMotifDetector()
