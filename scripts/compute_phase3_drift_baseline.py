"""scripts/compute_phase3_drift_baseline.py — Generate output/monitoring_v1/drift_report.json and sync alerts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.db.session import db_session_scope, init_db
from src.services.monitoring import compute_drift_baseline


def main() -> int:
    init_db()
    with db_session_scope() as db:
        report = compute_drift_baseline(db=db)
    print(json.dumps({"overall_status": report["overall_status"], "metrics_count": len(report["metrics"])}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
