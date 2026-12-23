"""
src/ml/temporal/full_corpus_builder.py
Fast partition-oriented Stage B streaming corpus builder, Stage C 13-point store
validator, and single-pass Stage E five-fold preprocessor fitter for all 96,091
labelled accounts under `data/temporal_sequences_v1/`.

Reuses Phase 2A `build_event_frame_from_dataframe` semantics identically while
eliminating redundant `part_0396.parquet` and 311-partition enrichment scans.
"""
from __future__ import annotations

import gc
from glob import glob
import json
import math
from pathlib import Path
import time
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple
import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.core.config import settings
from src.ml.motifs.transaction_semantics import (
    DEFAULT_CUTOFF_UTC,
    DEFAULT_HISTORY_START_UTC,
    REQUIRED_TXN_COLUMNS,
    PartitionLoadMetadata,
    _check_additional_enrichment,
    _normalize_partition_label,
    _read_account_id_row_group_bounds,
)
from src.ml.temporal.event_encoder import FoldLocalEventPreprocessor, FoldScalerStats
from src.ml.temporal.event_schema import (
    CORE_CATEGORICAL_COLS,
    CORE_NUMERIC_COLS,
    CORE_SCALABLE_NUMERIC_COLS,
    COUNTERPARTY_TYPE_VOCAB,
    ENRICHMENT_CATEGORICAL_COLS,
    ENRICHMENT_NUMERIC_COLS,
    ENRICHMENT_SCALABLE_NUMERIC_COLS,
    FLOW_CLASS_VOCAB,
    FORBIDDEN_EVENT_MODEL_FIELDS,
    MISSING_ID,
    MISSING_TOKEN,
    PAD_ID,
    PAD_TOKEN,
    TXN_TYPE_VOCAB,
    UNK_ID,
    UNK_TOKEN,
)
from src.ml.temporal.fold_manifest import FoldManifest
from src.ml.temporal.sequence_builder import (
    _load_enrichment_for_transactions,
    build_event_frame_from_dataframe,
    load_account_event_frame,
)
from src.ml.temporal.sequence_dataset import AccountEventSequence
from src.ml.temporal.sequence_shards import (
    STORE_FORMAT_VERSION,
    ResourcePreflightError,
    ShardBuildConfig,
    _atomic_write_json,
    _atomic_write_parquet,
    _verify_existing_shard_integrity,
    assert_safe_shard_store_dir,
    build_shard_tables_from_sequences,
    check_resource_preflight,
    load_account_event_frame_from_store,
    measure_process_rss_mb,
    open_and_verify_sequence_store,
)
from src.ml.temporal.time_encoding import DEFAULT_FOURIER_PERIODS_SEC


def build_partition_oriented_sequence_store(
    store_dir: Path,
    account_ids: Sequence[str],
    manifest: FoldManifest,
    cfg: ShardBuildConfig = ShardBuildConfig(shard_size_accounts=256),
    opening_dates: Optional[Dict[str, Optional[str]]] = None,
    resume: bool = True,
    progress_every_shards: int = 20,
) -> Dict[str, object]:
    """
    Build `data/temporal_sequences_v1/` across all 96,091 labelled accounts in bounded
    sorted shards (`shard_size_accounts=256`). Pre-slices `part_0396` & its enrichment
    once, then reads only the 1-3 overlapping `part_0001..0395` files per shard.
    """
    safe_dir = assert_safe_shard_store_dir(store_dir)
    sorted_accts = sorted(dict.fromkeys(str(a) for a in account_ids))

    ckpt_path = safe_dir / "checkpoint_state.json"
    completed_by_id: Dict[int, Dict[str, object]] = {}
    if resume and ckpt_path.exists():
        raw_ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        for sh in raw_ckpt.get("completed_shards", []):
            sid = int(sh["shard_id"])
            if _verify_existing_shard_integrity(safe_dir, sh):
                completed_by_id[sid] = sh

    n_shards = max(1, math.ceil(len(sorted_accts) / max(1, cfg.shard_size_accounts))) if sorted_accts else 0
    shard_batches: List[Tuple[int, List[str]]] = [
        (sid, sorted_accts[sid * cfg.shard_size_accounts : (sid + 1) * cfg.shard_size_accounts])
        for sid in range(n_shards)
    ]

    pending_batches = [
        (sid, accts)
        for sid, accts in shard_batches
        if not (sid in completed_by_id and completed_by_id[sid].get("account_ids") == accts)
    ]
    resumed_count = len(shard_batches) - len(pending_batches)

    # Estimate ONLY the remaining bytes needed on resume while checking total store cap safely
    existing_gb = sum(
        sh.get("event_bytes", 0) + sh.get("chunk_bytes", 0) + sh.get("acct_bytes", 0)
        for sh in completed_by_id.values()
    ) / (1024.0 ** 3)
    pending_accts_cnt = sum(len(accts) for _, accts in pending_batches)
    est_remaining_gb = max(0.05, (pending_accts_cnt / 1000.0) * 0.115) if pending_accts_cnt > 0 else 0.05
    if (existing_gb + est_remaining_gb) > cfg.max_store_gb:
        raise ResourcePreflightError(
            f"Projected total store ({existing_gb + est_remaining_gb:.2f} GB) exceeds max_store_gb={cfg.max_store_gb:.2f}."
        )
    preflight = check_resource_preflight(safe_dir, cfg, estimated_store_gb=est_remaining_gb)

    safe_dir.mkdir(parents=True, exist_ok=True)
    (safe_dir / "events").mkdir(exist_ok=True)
    (safe_dir / "chunks").mkdir(exist_ok=True)
    (safe_dir / "index").mkdir(exist_ok=True)
    (safe_dir / "fold_preprocessors").mkdir(exist_ok=True)

    # Index primary partitions once
    all_txn_files = sorted(glob(str(settings.data_dir / "transactions" / "batch-*" / "*.parquet")))
    regular_bounds: List[Tuple[str, str, str, str]] = []  # (raw_path, posix_path, lo_acct, hi_acct)
    part_396_files: List[str] = []
    for fp in all_txn_files:
        if "part_0396" in Path(fp).name:
            part_396_files.append(fp)
            continue
        ok, bnds = _read_account_id_row_group_bounds(fp)
        if ok and bnds:
            lo = min(b[0] for b in bnds)
            hi = max(b[1] for b in bnds)
        else:
            lo, hi = "", "~"
        regular_bounds.append((fp, Path(fp).as_posix(), lo, hi))

    t_build0 = time.perf_counter()
    peak_rss_mb = measure_process_rss_mb()
    built_count = 0

    if pending_batches:
        # Pre-load part_0396 ONLY for pending accounts
        pending_acct_set = sorted({a for _, accts in pending_batches for a in accts})
        p396_grouped: Dict[str, pd.DataFrame] = {}
        p396_enr_grouped: Dict[str, pd.DataFrame] = {}
        t_cols_sql = ", ".join(f"t.{c}" for c in REQUIRED_TXN_COLUMNS)

        if part_396_files:
                con = duckdb.connect()
                try:
                    con.execute("SET TimeZone = 'UTC'")
                    con.execute("SET memory_limit='256MB'")
                    con.register("_pending_accts", pd.DataFrame({"account_id": pending_acct_set}))
                    p396_df = con.execute(
                        f"SELECT {t_cols_sql}, t.filename AS _source_file "
                        "FROM read_parquet(?, filename=true) t "
                        "INNER JOIN _pending_accts a ON t.account_id = a.account_id",
                        [[Path(p).as_posix() for p in part_396_files]],
                    ).df()
                finally:
                    con.close()

                if not p396_df.empty:
                    for aid_k, grp in p396_df.groupby("account_id", sort=False):
                        p396_grouped[str(aid_k)] = grp.reset_index(drop=True)
                    if cfg.include_enrichment:
                        tids_396 = p396_df["transaction_id"].dropna().astype(str).tolist()
                        enr_396 = _load_enrichment_for_transactions(
                            transaction_ids=tids_396,
                            partition_labels=[_normalize_partition_label(p) for p in part_396_files],
                        )
                        if not enr_396.empty:
                            tid_to_acct_396 = dict(
                                zip(p396_df["transaction_id"].astype(str).tolist(), p396_df["account_id"].astype(str).tolist())
                            )
                            mapped_396 = enr_396["transaction_id"].map(tid_to_acct_396)
                            for aid_k, grp in enr_396.groupby(mapped_396, sort=False):
                                if pd.notna(aid_k):
                                    p396_enr_grouped[str(aid_k)] = grp.reset_index(drop=True)
                        del enr_396
                    del p396_df
                    pa.default_memory_pool().release_unused()
                    gc.collect()

        open_map = opening_dates or {}
        total_src_parts = len(all_txn_files)
        p396_labels = [_normalize_partition_label(p) for p in part_396_files]

        for sid, shard_accts in pending_batches:
            t_sh0 = time.perf_counter()
            s_lo, s_hi = shard_accts[0], shard_accts[-1]

            matched_reg = [
                (raw_p, pos_p)
                for raw_p, pos_p, f_lo, f_hi in regular_bounds
                if not (f_hi < s_lo or f_lo > s_hi)
            ]

            reg_grouped: Dict[str, pd.DataFrame] = {}
            reg_enr_grouped: Dict[str, pd.DataFrame] = {}
            empty_enr_df = None

            if matched_reg:
                con = duckdb.connect()
                try:
                    con.execute("SET TimeZone = 'UTC'")
                    con.execute("SET memory_limit='256MB'")
                    con.register("_shard_accts", pd.DataFrame({"account_id": shard_accts}))
                    raw_reg = con.execute(
                        f"SELECT {t_cols_sql}, t.filename AS _source_file "
                        "FROM read_parquet(?, filename=true) t "
                        "INNER JOIN _shard_accts a ON t.account_id = a.account_id",
                        [[p[1] for p in matched_reg]],
                    ).df()
                finally:
                    con.close()

                if not raw_reg.empty:
                    for aid_k, grp in raw_reg.groupby("account_id", sort=False):
                        reg_grouped[str(aid_k)] = grp.reset_index(drop=True)
                    if cfg.include_enrichment:
                        tids_reg = raw_reg["transaction_id"].dropna().astype(str).tolist()
                        reg_labels = [_normalize_partition_label(p[0]) for p in matched_reg]
                        enr_reg = _load_enrichment_for_transactions(
                            transaction_ids=tids_reg,
                            partition_labels=reg_labels,
                        )
                        empty_enr_df = enr_reg.iloc[0:0].copy()
                        if not enr_reg.empty:
                            tid_map = dict(
                                zip(raw_reg["transaction_id"].astype(str).tolist(), raw_reg["account_id"].astype(str).tolist())
                            )
                            m_a = enr_reg["transaction_id"].map(tid_map)
                            for aid_k, grp in enr_reg.groupby(m_a, sort=False):
                                if pd.notna(aid_k):
                                    reg_enr_grouped[str(aid_k)] = grp.reset_index(drop=True)
                        del enr_reg
                del raw_reg
                pa.default_memory_pool().release_unused()

            examined_labels = [_normalize_partition_label(p[0]) for p in matched_reg] + p396_labels
            seqs: Dict[str, AccountEventSequence] = {}
            for aid in shard_accts:
                parts_dfs: List[pd.DataFrame] = []
                g_reg = reg_grouped.pop(aid, None)
                if g_reg is not None:
                    parts_dfs.append(g_reg)
                g_396 = p396_grouped.pop(aid, None)
                if g_396 is not None:
                    parts_dfs.append(g_396)

                if parts_dfs:
                    acct_raw = pd.concat(parts_dfs, ignore_index=True) if len(parts_dfs) > 1 else parts_dfs[0]
                    with_rows = sorted(
                        {_normalize_partition_label(str(p)) for p in acct_raw["_source_file"].dropna().unique().tolist()}
                    )
                    clean_acct = acct_raw.drop(columns=["_source_file"]).reset_index(drop=True)
                else:
                    with_rows = []
                    clean_acct = pd.DataFrame(columns=REQUIRED_TXN_COLUMNS)

                enr_parts: List[pd.DataFrame] = []
                e_reg = reg_enr_grouped.pop(aid, None)
                if e_reg is not None:
                    enr_parts.append(e_reg)
                e_396 = p396_enr_grouped.pop(aid, None)
                if e_396 is not None:
                    enr_parts.append(e_396)
                if cfg.include_enrichment:
                    acct_enr = (
                        pd.concat(enr_parts, ignore_index=True)
                        if len(enr_parts) > 1
                        else (enr_parts[0] if enr_parts else empty_enr_df)
                    )
                else:
                    acct_enr = None

                enr_target = with_rows if with_rows else examined_labels
                add_avail, add_note = _check_additional_enrichment(enr_target)
                meta = PartitionLoadMetadata(
                    total_source_partitions=total_src_parts,
                    candidate_partitions_matched=len(examined_labels),
                    partitions_examined=examined_labels,
                    partitions_with_rows=with_rows,
                    failed_partitions=[],
                    fallback_unindexed_partitions=0,
                    files_scanned=len(examined_labels),
                    total_raw_rows=len(clean_acct),
                    history_truncated=False,
                    additional_enrichment_available=add_avail,
                    additional_enrichment_note=add_note,
                )
                ev_df, cov = build_event_frame_from_dataframe(
                    raw_df=clean_acct,
                    account_id=aid,
                    observation_cutoff=cfg.observation_cutoff,
                    dataset_history_start=cfg.dataset_history_start,
                    account_opening_date=open_map.get(aid),
                    raw_events_scanned=len(clean_acct),
                    history_truncated=False,
                    load_metadata=meta,
                    include_enrichment=cfg.include_enrichment,
                    enrichment_df=acct_enr,
                )
                seqs[aid] = AccountEventSequence(account_id=aid, event_df=ev_df, coverage=cov)

            events_df, chunks_df, acct_df = build_shard_tables_from_sequences(
                shard_id=sid,
                account_ids=shard_accts,
                sequences=seqs,
                manifest=manifest,
                cfg=cfg,
                opening_dates=opening_dates,
            )
            ev_rel = f"events/shard_{sid:04d}.parquet"
            ch_rel = f"chunks/chunk_shard_{sid:04d}.parquet"
            ac_rel = f"index/acct_shard_{sid:04d}.parquet"
            ev_sha, ev_bytes = _atomic_write_parquet(events_df, safe_dir / ev_rel, cfg.compression, cfg.compression_level)
            ch_sha, ch_bytes = _atomic_write_parquet(chunks_df, safe_dir / ch_rel, cfg.compression, cfg.compression_level)
            ac_sha, ac_bytes = _atomic_write_parquet(acct_df, safe_dir / ac_rel, cfg.compression, cfg.compression_level)

            completed_by_id[sid] = {
                "shard_id": sid,
                "account_ids": list(shard_accts),
                "event_file": ev_rel,
                "chunk_file": ch_rel,
                "acct_file": ac_rel,
                "event_sha256": ev_sha,
                "chunk_sha256": ch_sha,
                "acct_sha256": ac_sha,
                "event_bytes": ev_bytes,
                "chunk_bytes": ch_bytes,
                "acct_bytes": ac_bytes,
                "n_accounts": len(shard_accts),
                "n_events": int(len(events_df)),
                "n_chunks": int(len(chunks_df)),
                "original_events_scanned": int(acct_df["original_event_count"].sum()),
                "post_cutoff_excluded": int(acct_df["post_cutoff_excluded"].sum()),
                "duplicate_ids_removed": int(acct_df["duplicate_ids_removed"].sum()),
                "build_sec": round(time.perf_counter() - t_sh0, 3),
            }
            built_count += 1
            del seqs, events_df, chunks_df, acct_df, reg_grouped, reg_enr_grouped
            pa.default_memory_pool().release_unused()
            gc.collect()

            ordered_shards = [completed_by_id[k] for k in sorted(completed_by_id)]
            _atomic_write_json(ckpt_path, {"store_format": STORE_FORMAT_VERSION, "completed_shards": ordered_shards})

            rss_now = measure_process_rss_mb()
            peak_rss_mb = max(peak_rss_mb, rss_now)
            if rss_now > cfg.max_ram_mb:
                raise ResourcePreflightError(
                    f"Shard {sid} RSS ({rss_now:.1f} MiB) exceeded max_ram_mb ({cfg.max_ram_mb:.1f} MiB)."
                )

            if (built_count % max(1, progress_every_shards) == 0) or (built_count == len(pending_batches)):
                elapsed = time.perf_counter() - t_build0
                rate = built_count / max(elapsed, 1e-6)
                rem = (len(pending_batches) - built_count) / max(rate, 1e-6)
                print(
                    f"[Stage B] {built_count}/{len(pending_batches)} new shards "
                    f"(total {len(completed_by_id)}/{n_shards}) | "
                    f"elapsed={elapsed/60:.1f}m | eta={rem/60:.1f}m | rss={rss_now:.1f}MB",
                    flush=True,
                )

    ordered_shards = [completed_by_id[k] for k in sorted(completed_by_id)]
    idx_frames = [pd.read_parquet(safe_dir / sh["acct_file"]) for sh in ordered_shards]
    master_acct_df = pd.concat(idx_frames, ignore_index=True).sort_values("account_id").reset_index(drop=True)
    master_idx_rel = "index/account_index.parquet"
    master_idx_sha, master_idx_bytes = _atomic_write_parquet(
        master_acct_df, safe_dir / master_idx_rel, cfg.compression, cfg.compression_level
    )

    total_bytes = sum(sh["event_bytes"] + sh["chunk_bytes"] + sh["acct_bytes"] for sh in ordered_shards) + master_idx_bytes
    manifest_payload = {
        "store_format": STORE_FORMAT_VERSION,
        "event_schema_version": "event_v1.0",
        "enrichment_schema_version": "enrichment_v1.0",
        "split_config_version": manifest.split_config_version,
        "fold_manifest_sha256": manifest.manifest_sha256,
        "windowing": {
            "strategy": cfg.windowing_strategy.value,
            "max_seq_len": cfg.max_seq_len,
            "stride": cfg.stride,
        },
        "include_enrichment": cfg.include_enrichment,
        "observation_cutoff": cfg.observation_cutoff,
        "dataset_history_start": cfg.dataset_history_start,
        "compression": cfg.compression,
        "total_accounts": len(sorted_accts),
        "total_shards": len(ordered_shards),
        "resumed_shards": resumed_count,
        "newly_built_shards": built_count,
        "total_events_retained": sum(sh["n_events"] for sh in ordered_shards),
        "total_original_events": sum(sh["original_events_scanned"] for sh in ordered_shards),
        "total_post_cutoff_excluded": sum(sh["post_cutoff_excluded"] for sh in ordered_shards),
        "total_duplicate_ids_removed": sum(sh["duplicate_ids_removed"] for sh in ordered_shards),
        "total_chunks": sum(sh["n_chunks"] for sh in ordered_shards),
        "total_storage_bytes": int(total_bytes),
        "build_wall_sec": round(time.perf_counter() - t_build0, 3),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "preflight": preflight,
        "account_index_file": master_idx_rel,
        "account_index_sha256": master_idx_sha,
        "account_index_bytes": master_idx_bytes,
        "shards": ordered_shards,
    }
    _atomic_write_json(safe_dir / "manifest.json", manifest_payload)
    return manifest_payload


def fit_all_five_fold_preprocessors_single_pass(
    store_dir: Path,
    include_fourier_time: bool = True,
    clip_z: Optional[float] = 10.0,
) -> Dict[int, Dict[str, object]]:
    """
    Single-pass streaming fit of all 5 outer-fold preprocessors (`eval_fold=1..5`).
    For fold k, scalers & vocabularies use ONLY outer-training accounts (fold_id != k,
    split == 'train'), producing mathematically identical stats to 5 separate passes.
    """
    store = Path(store_dir)
    meta = open_and_verify_sequence_store(store, verify_hashes=False)
    inc_enr = bool(meta["include_enrichment"])
    scalable_cols = list(CORE_SCALABLE_NUMERIC_COLS) + (list(ENRICHMENT_SCALABLE_NUMERIC_COLS) if inc_enr else [])
    dynamic_cats = ["channel", "mcc_code"] + (list(ENRICHMENT_CATEGORICAL_COLS) if inc_enr else [])

    # Accumulate per individual fold f in 1..5, then combine folds != k for eval_fold k
    per_fold_sums = {f: {c: 0.0 for c in scalable_cols} for f in range(1, 6)}
    per_fold_sq = {f: {c: 0.0 for c in scalable_cols} for f in range(1, 6)}
    per_fold_cnt = {f: {c: 0 for c in scalable_cols} for f in range(1, 6)}
    per_fold_cats = {f: {c: set() for c in dynamic_cats} for f in range(1, 6)}
    per_fold_accts = {f: 0 for f in range(1, 6)}
    per_fold_events = {f: 0 for f in range(1, 6)}

    for sh in meta["shards"]:
        ac_df = pd.read_parquet(store / sh["acct_file"])
        tr_ac = ac_df[ac_df["split"] == "train"]
        if tr_ac.empty:
            continue
        ev_df = pd.read_parquet(store / sh["event_file"])
        for f_id, grp_ac in tr_ac.groupby("fold_id", sort=False):
            fi = int(f_id)
            if fi not in per_fold_sums:
                continue
            per_fold_accts[fi] += len(grp_ac)
            slices = [
                ev_df.iloc[int(r.row_start) : int(r.row_end)]
                for r in grp_ac.itertuples(index=False)
                if int(r.row_end) > int(r.row_start)
            ]
            if not slices:
                continue
            sub_ev = pd.concat(slices, ignore_index=True)
            per_fold_events[fi] += len(sub_ev)

            for c in scalable_cols:
                vals = pd.to_numeric(sub_ev[c], errors="coerce").to_numpy(dtype=np.float64)
                if c == "signed_log1p_balance_after" and "balance_available" in sub_ev.columns:
                    mask = (sub_ev["balance_available"].to_numpy(dtype=np.float64) > 0.5) & np.isfinite(vals)
                else:
                    mask = np.isfinite(vals)
                if np.any(mask):
                    v = vals[mask]
                    per_fold_sums[fi][c] += float(np.sum(v))
                    per_fold_sq[fi][c] += float(np.sum(v * v))
                    per_fold_cnt[fi][c] += int(len(v))

            for c in dynamic_cats:
                for tok in sub_ev[c].astype(str).unique().tolist():
                    if tok not in (PAD_TOKEN, UNK_TOKEN, MISSING_TOKEN, ""):
                        per_fold_cats[fi][c].add(tok)

    out_summary: Dict[int, Dict[str, object]] = {}
    for eval_fold in range(1, 6):
        train_folds = [f for f in range(1, 6) if f != eval_fold]
        means: Dict[str, float] = {}
        stds: Dict[str, float] = {}
        for c in scalable_cols:
            cnt = sum(per_fold_cnt[f][c] for f in train_folds)
            if cnt == 0:
                means[c] = 0.0
                stds[c] = 1.0
            else:
                mu = sum(per_fold_sums[f][c] for f in train_folds) / cnt
                var = max(0.0, (sum(per_fold_sq[f][c] for f in train_folds) / cnt) - (mu * mu))
                sd = float(np.sqrt(var))
                means[c] = float(mu)
                stds[c] = sd if sd > 1e-6 else 1.0

        vocabs: Dict[str, Dict[str, int]] = {
            "flow_class": dict(FLOW_CLASS_VOCAB),
            "txn_type": dict(TXN_TYPE_VOCAB),
            "counterparty_type": dict(COUNTERPARTY_TYPE_VOCAB),
        }
        for c in dynamic_cats:
            tok_union = set().union(*(per_fold_cats[f][c] for f in train_folds))
            vocab = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID, MISSING_TOKEN: MISSING_ID}
            for idx, tok in enumerate(sorted(tok_union), start=3):
                vocab[tok] = idx
            vocabs[c] = vocab

        prep = FoldLocalEventPreprocessor(
            fold_id=eval_fold,
            include_enrichment=inc_enr,
            include_fourier_time=include_fourier_time,
            fourier_periods_sec=DEFAULT_FOURIER_PERIODS_SEC,
            clip_z=clip_z,
        )
        prep.scaler_stats = FoldScalerStats(means=means, stds=stds, clip_z=clip_z)
        prep.vocabs = vocabs
        prep.n_train_accounts = sum(per_fold_accts[f] for f in train_folds)
        prep.n_train_events = sum(per_fold_events[f] for f in train_folds)
        prep.fitted = True
        prep.artifact_sha256 = prep._compute_sha256()

        out_path = store / "fold_preprocessors" / f"preprocessor_fold_{eval_fold}.json"
        prep.save_json(out_path)
        out_summary[eval_fold] = {
            "n_train_accounts": prep.n_train_accounts,
            "n_train_events": prep.n_train_events,
            "channel_vocab_size": len(vocabs["channel"]),
            "mcc_vocab_size": len(vocabs["mcc_code"]),
            "preprocessor_sha256": prep.artifact_sha256,
            "path": str(out_path),
        }
    return out_summary


def run_stage_c_full_store_validation(
    store_dir: Path,
    manifest: FoldManifest,
    phase2a_sample_accounts: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """
    Execute all 13 Stage C validation gate checks over `data/temporal_sequences_v1/`
    including SHA-256 verification, full accounting conservation, zero test leakage,
    zero PII/label presence, overlap checks, and Phase 2A source-builder equivalence.
    """
    store = Path(store_dir)
    meta = open_and_verify_sequence_store(store, verify_hashes=True)
    idx_df = pd.read_parquet(store / meta["account_index_file"])

    expected_train = set(manifest.train_accounts_for_eval_fold(0))
    actual_accts = set(idx_df["account_id"].astype(str).tolist())
    test_accts = set(manifest.test_accounts())

    assert len(idx_df) == len(expected_train) == 96091, f"Expected 96091, got {len(idx_df)}"
    assert actual_accts == expected_train
    assert not (actual_accts & test_accts)
    assert not idx_df["account_id"].duplicated().any()

    # Verify fold & customer mappings match FoldManifest identically
    fold_mismatch = 0
    cust_mismatch = 0
    for r in idx_df.itertuples(index=False):
        m_rec = manifest.get_account(str(r.account_id))
        if m_rec is None or int(r.fold_id) != int(m_rec.fold_id):
            fold_mismatch += 1
        if m_rec is None or str(r.customer_id) != str(m_rec.customer_id):
            cust_mismatch += 1
    assert fold_mismatch == 0 and cust_mismatch == 0

    # Conservation, truncation, cutoff, negative postings, censoring, enrichment
    conserved = bool(
        ((idx_df["events_retained"] + idx_df["events_excluded"]) == idx_df["original_event_count"]).all()
    )
    assert conserved
    assert int(idx_df["failed_partitions_count"].sum()) == 0
    assert not bool(idx_df["history_truncated"].any())

    cutoff_ns = int(pd.Timestamp(meta["observation_cutoff"]).tz_convert("UTC").value)
    pii_leak_cols = []
    label_leak_cols = []
    bad_chunk_bounds = 0
    overlap_verified_accts = 0

    for sh in meta["shards"]:
        ev_schema = set(pq.read_schema(store / sh["event_file"]).names)
        ch_schema = set(pq.read_schema(store / sh["chunk_file"]).names)
        ac_schema = set(pq.read_schema(store / sh["acct_file"]).names)
        if ev_schema & FORBIDDEN_EVENT_MODEL_FIELDS:
            pii_leak_cols.extend(sorted(ev_schema & FORBIDDEN_EVENT_MODEL_FIELDS))
        for sch in (ev_schema, ch_schema, ac_schema):
            if "is_mule" in sch:
                label_leak_cols.append("is_mule")

        ev_ts = pq.read_table(store / sh["event_file"], columns=["ts_ns"]).column("ts_ns").to_numpy()
        if len(ev_ts) > 0 and int(ev_ts.max()) > cutoff_ns:
            raise AssertionError(f"Post-cutoff timestamp in {sh['event_file']}")

        ch_df = pd.read_parquet(store / sh["chunk_file"])
        if not ch_df.empty:
            if ((ch_df["valid_length"] <= 0) | (ch_df["valid_length"] > 256)).any():
                bad_chunk_bounds += 1
            multi = ch_df[ch_df["total_chunks_for_account"] >= 2]
            if not multi.empty:
                for _, grp in multi.groupby("account_id", sort=False):
                    grp_s = grp.sort_values("chunk_index")
                    diffs = grp_s["start_event_index"].diff().dropna()
                    if not (diffs == 192).all():
                        bad_chunk_bounds += 1
                    overlap_verified_accts += 1

    assert not pii_leak_cols, f"Forbidden event columns: {pii_leak_cols}"
    assert not label_leak_cols
    assert bad_chunk_bounds == 0

    # Phase 2A source-builder equivalence spot check
    if phase2a_sample_accounts is None:
        phase2a_sample_accounts = [
            "ACCT_000002",  # multi-chunk, left-censored, negs
            "ACCT_000410",  # part_0396, small
            "ACCT_108407",  # post-cutoff excluded
            "ACCT_156301",  # positive, part_0396
            "ACCT_184488",  # >15k events
        ]

    dim_df = pd.read_parquet(
        settings.data_dir / "serving" / "account_dimension.parquet",
        columns=["account_id", "account_opening_date"],
    )
    dim_map = dict(zip(dim_df["account_id"].astype(str), dim_df["account_opening_date"].astype(str)))
    ev_cols_compare = list(CORE_NUMERIC_COLS) + list(ENRICHMENT_NUMERIC_COLS)
    cat_cols_compare = list(CORE_CATEGORICAL_COLS) + list(ENRICHMENT_CATEGORICAL_COLS)

    max_num_diff = 0.0
    for aid in phase2a_sample_accounts:
        ref_ev, ref_cov = load_account_event_frame(
            account_id=aid,
            account_opening_date=dim_map.get(aid),
            include_enrichment=True,
        )
        st_ev, st_row, _ = load_account_event_frame_from_store(store, aid, verify_shard_hash=True)
        assert int(st_row["events_retained"]) == ref_cov.events_retained
        assert int(st_row["post_cutoff_excluded"]) == ref_cov.post_cutoff_excluded
        assert np.array_equal(st_ev["ts_ns"].to_numpy(), ref_ev["ts_ns"].to_numpy())
        for nc in ev_cols_compare:
            diff = float(np.max(np.abs(st_ev[nc].to_numpy(dtype=np.float32) - ref_ev[nc].to_numpy(dtype=np.float32))))
            max_num_diff = max(max_num_diff, diff)
        for cc in cat_cols_compare:
            assert st_ev[cc].astype(str).tolist() == ref_ev[cc].astype(str).tolist()

    return {
        "stage_c_passed": True,
        "total_accounts": int(len(idx_df)),
        "total_shards": int(meta["total_shards"]),
        "total_events_retained": int(idx_df["events_retained"].sum()),
        "total_original_events_scanned": int(idx_df["original_event_count"].sum()),
        "total_post_cutoff_excluded": int(idx_df["post_cutoff_excluded"].sum()),
        "total_duplicate_ids_removed": int(idx_df["duplicate_ids_removed"].sum()),
        "total_chunks": int(idx_df["num_chunks"].sum()),
        "total_storage_bytes": int(meta["total_storage_bytes"]),
        "total_storage_gb": round(float(meta["total_storage_bytes"]) / (1024.0 ** 3), 3),
        "accounts_left_censored": int(idx_df["left_censored"].sum()),
        "accounts_with_negative_postings": int((idx_df["negative_postings_count"] > 0).sum()),
        "accounts_missing_enrichment_flag": int((idx_df["additional_enrichment_available"] == 0).sum()),
        "accounts_with_enrichment_rows": int((idx_df["enrichment_rows_matched"] > 0).sum()),
        "multi_chunk_overlap_verified_accounts": int(overlap_verified_accts),
        "phase2a_spot_checked_accounts": list(phase2a_sample_accounts),
        "phase2a_max_numeric_diff": max_num_diff,
        "fold_manifest_sha256": meta["fold_manifest_sha256"],
        "fold_distribution": {int(k): int(v) for k, v in idx_df["fold_id"].value_counts().sort_index().items()},
    }
