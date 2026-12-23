"""
src/research_engine/run_expansion.py
Master Orchestrator CLI for MULE-X Backend Intelligence Expansion (Gates 0-8).
Supports strict Gate 4 Pilot Hard-Stop before full-corpus execution.
"""
from __future__ import annotations

import argparse
import json
import sys

from src.research_engine.audit.baseline_and_forensics import (
    run_gate0_protection,
    run_gate1_forensics,
    run_gate2_baseline_and_folds,
    write_baseline_audit_report,
)
from src.research_engine.audit.leakage_and_red_herring import run_gate3_leakage_and_red_herring
from src.research_engine.config import RESEARCH_OUTPUT_DIR
from src.research_engine.explainability.account_explainer import generate_structured_explanations
from src.research_engine.feature_engineering.pipeline_runner import run_feature_pipeline
from src.research_engine.temporal.adaptive_detector import run_temporal_localization_eval
from src.research_engine.training.experiment_runner import run_experiments, run_full_e0_gate


def main() -> int:
    parser = argparse.ArgumentParser(description="MULE-X Research Expansion Runner")
    parser.add_argument("--gates-0-3", action="store_true", help="Run Gates 0, 1, 2, 3 (audit + canonical folds + Protocol A/B).")
    parser.add_argument("--pilot", action="store_true", help="Run Gate 4 5,000-account pilot (features + models + temporal + explainability).")
    parser.add_argument("--full-features", action="store_true", help="Stage B: Run ONLY full-corpus feature generation & validation gate (Protocol A/B).")
    parser.add_argument("--full-e0", action="store_true", help="Stage C: Validate full matrix and reproduce ONLY full-corpus E0 baseline.")
    parser.add_argument("--full-experiments", action="store_true", help="Stage D: Run E1-E12 experimental evaluation on validated full matrix (zero test predictions).")
    parser.add_argument("--full", action="store_true", help="Run Gates 5-8 full-corpus pipeline (after explicit authorization).")
    parser.add_argument("--protocol", default="A", choices=["A", "B"], help="Evaluation protocol (A=full pre-cutoff, B=pre-alert).")
    parser.add_argument("--optuna", action="store_true", help="Enable Optuna inner-CV hyperparameter optimization.")
    parser.add_argument("--no-resume", action="store_true", help="Disable module/cohort checkpoint resume.")
    args = parser.parse_args()

    if args.gates_0_3:
        g0 = run_gate0_protection()
        g1 = run_gate1_forensics()
        g2 = run_gate2_baseline_and_folds()
        write_baseline_audit_report(g0, g1, g2)
        g3 = run_gate3_leakage_and_red_herring()
        print(json.dumps({"gate1_1to1_ok": g1["full_corpus_join_verification"], "e0": g2["e0_baseline"], "gate3": g3["pilot_cohort_spec"]}, indent=2))

    if args.pilot:
        feats_telem = run_feature_pipeline(pilot=True, protocol=args.protocol, resume=not args.no_resume)
        exp_summary = run_experiments(pilot=True, protocol=args.protocol, run_optuna=args.optuna)
        temp_summary = run_temporal_localization_eval(pilot=True, max_accounts=500)
        expl_path = generate_structured_explanations(pilot=True, protocol=args.protocol, top_n=25)
        out = {
            "gate4_feature_telemetry": feats_telem,
            "pilot_experiments": exp_summary["experiments"],
            "pilot_temporal": temp_summary,
            "pilot_explanations_file": str(expl_path),
        }
        (RESEARCH_OUTPUT_DIR / f"gate4_pilot_full_summary_p{args.protocol.lower()}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("GATE 4 PILOT COMPLETE. Telemetry saved.")

    if args.full_features:
        feats_telem = run_feature_pipeline(pilot=False, protocol=args.protocol, resume=not args.no_resume)
        print(json.dumps({"stage": "full_features", "telemetry": feats_telem}, indent=2))

    if args.full_e0:
        e0_gate = run_full_e0_gate(protocol=args.protocol)
        print(json.dumps({"stage": "full_e0", "e0_gate": e0_gate}, indent=2))

    if args.full_experiments:
        if args.optuna:
            raise RuntimeError("Optuna is explicitly disabled under current TDR-12 authorization.")
        exp_summary = run_experiments(pilot=False, protocol=args.protocol, run_optuna=False)
        temp_summary = run_temporal_localization_eval(pilot=False, max_accounts=2000)
        expl_path = generate_structured_explanations(pilot=False, protocol=args.protocol, top_n=100)
        print(json.dumps({"stage": "full_experiments", "experiments": exp_summary["experiments"], "temporal": temp_summary, "expl": str(expl_path)}, indent=2))

    if args.full:
        feats_telem = run_feature_pipeline(pilot=False, protocol=args.protocol, resume=not args.no_resume)
        exp_summary = run_experiments(pilot=False, protocol=args.protocol, run_optuna=args.optuna)
        temp_summary = run_temporal_localization_eval(pilot=False, max_accounts=2000)
        expl_path = generate_structured_explanations(pilot=False, protocol=args.protocol, top_n=100)
        print(json.dumps({"full_features": feats_telem, "full_experiments": exp_summary["experiments"], "temporal": temp_summary, "expl": str(expl_path)}, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
