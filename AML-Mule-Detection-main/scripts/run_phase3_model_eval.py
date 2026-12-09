"""
scripts/run_phase3_model_eval.py
Execute Stage 3G full 96,091-account model evaluation & meta-fusion benchmark.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.evaluation.benchmark_suite import run_benchmark_evaluation


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 3G 96,091-account OOF benchmark evaluation")
    parser.add_argument("--bootstrap-resamples", type=int, default=250)
    args = parser.parse_args()
    summary = run_benchmark_evaluation(bootstrap_resamples=args.bootstrap_resamples)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
