"""
src/services/enrichment_masking.py
Stage 3J — Safe masked reader for optional `transactions_additional` enrichment columns
(mask_ip, mask_coordinates, preserving missing-partition honesty).
"""
from __future__ import annotations

from typing import Any, Dict, List
import duckdb

from src.core.config import settings
from src.core.security import mask_coordinates, mask_ip


def read_masked_enrichment_for_transactions(transaction_ids: List[str], limit: int = 25) -> Dict[str, Any]:
    if not transaction_ids:
        return {"enrichment_available": False, "records": []}
    add_glob = (settings.data_dir / "transactions_additional" / "batch-*" / "*.parquet").as_posix()
    picked = [str(t) for t in transaction_ids[:limit]]
    con = duckdb.connect(database=":memory:")
    try:
        con.execute("SET memory_limit='512MB';")
        ph = ",".join("?" for _ in picked)
        rows = con.execute(
            f"""
            SELECT transaction_id, mnemonic_code, latitude, longitude, ip_address, balance_after_transaction
            FROM read_parquet('{add_glob}', union_by_name=true)
            WHERE transaction_id IN ({ph})
            LIMIT ?
            """,
            picked + [limit],
        ).fetchall()
    except Exception:
        return {"enrichment_available": False, "records": []}
    finally:
        con.close()

    masked_rows = []
    for r in rows:
        lat, lon = mask_coordinates(r[2], r[3])
        masked_rows.append(
            {
                "transaction_id": str(r[0]),
                "mnemonic_code": str(r[1]) if r[1] is not None else None,
                "coarsened_lat": lat,
                "coarsened_lon": lon,
                "masked_ip": mask_ip(str(r[4]) if r[4] is not None else None),
                "balance_after_transaction": float(r[5]) if r[5] is not None else None,
            }
        )
    return {"enrichment_available": len(masked_rows) > 0, "records": masked_rows}
