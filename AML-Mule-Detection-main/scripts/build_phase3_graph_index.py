"""
scripts/build_phase3_graph_index.py
Build the out-of-core Phase 3 graph edge index (`data/graph_v1/`) from raw transaction partitions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.graph.edge_index_builder import build_graph_index


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 3 DuckDB graph edge index")
    parser.add_argument("--memory-limit", default="3GB")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    manifest = build_graph_index(
        output_dir=Path(args.output_dir) if args.output_dir else None,
        duckdb_memory_limit=args.memory_limit,
        duckdb_threads=args.threads,
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
