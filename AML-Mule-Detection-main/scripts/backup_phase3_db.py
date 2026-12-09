"""
scripts/backup_phase3_db.py
Stage 3J — Atomic database backup & integrity verification script (SQLite WAL & PostgreSQL).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.config import settings


def run_backup(backup_dir: Path) -> dict:
    backup_dir.mkdir(parents=True, exist_ok=True)
    db_url = settings.effective_database_url()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    if db_url.startswith("sqlite:///"):
        src_path = Path(db_url.replace("sqlite:///", "", 1))
        if not src_path.exists():
            raise FileNotFoundError(f"SQLite database not found at {src_path}")
        dst_path = backup_dir / f"mulex_backup_{ts}.db"
        src_conn = sqlite3.connect(str(src_path))
        dst_conn = sqlite3.connect(str(dst_path))
        try:
            src_conn.backup(dst_conn)
            check = dst_conn.execute("PRAGMA integrity_check;").fetchone()
        finally:
            dst_conn.close()
            src_conn.close()
        return {
            "engine": "sqlite",
            "source": str(src_path),
            "backup_file": str(dst_path),
            "size_bytes": dst_path.stat().st_size,
            "integrity_check": check[0] if check else "unknown",
        }

    # PostgreSQL pg_dump backup
    dst_sql = backup_dir / f"mulex_pg_backup_{ts}.sql"
    pg_url = db_url.replace("postgresql+psycopg://", "postgresql://")
    res = subprocess.run(["pg_dump", pg_url, "-f", str(dst_sql)], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"pg_dump failed: {res.stderr.strip()}")
    return {
        "engine": "postgresql",
        "backup_file": str(dst_sql),
        "size_bytes": dst_sql.stat().st_size,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Create atomic backup of MULE-X Phase 3 case/audit database")
    parser.add_argument("--backup-dir", default=str(ROOT_DIR / "backups" / "db"))
    args = parser.parse_args()
    out = run_backup(Path(args.backup_dir))
    print(json.dumps(out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
