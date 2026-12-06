import React, { useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Info,
  ShieldCheck,
  TrendingDown,
  Filter,
  CheckCircle,
  HelpCircle,
} from 'lucide-react';
import { SensitivityRunResponse, SensitivityScenarioResult } from '../../types';

interface SensitivityLabViewProps {
  sensitivity: SensitivityRunResponse;
}

export const SensitivityLabView: React.FC<SensitivityLabViewProps> = ({ sensitivity }) => {
  const [filterStrategy, setFilterStrategy] = useState<string>('ALL');

  const {
    run_id,
    account_id,
    baseline_risk_score,
    scenarios,
    overall_robustness,
    ml_model_rescored,
    stability_scope_note,
    spearman_rank_correlation_est,
    top_k_stability_score,
    limitations_disclaimer,
  } = sensitivity;

  const filteredScenarios = scenarios.filter((s) => {
    if (filterStrategy === 'ALL') return true;
    return s.strategy === filterStrategy;
  });

  const getRobustnessColor = (robustness: string) => {
    switch (robustness) {
      case 'STRUCTURAL_STABILITY_ONLY':
      case 'HIGHLY_ROBUST':
        return 'text-sky-300 bg-sky-500/10 border-sky-500/30';
      case 'MODERATE_STRUCTURAL_SENSITIVITY':
      case 'MODERATELY_SENSITIVE':
        return 'text-amber-400 bg-amber-500/10 border-amber-500/30';
      case 'HIGH_STRUCTURAL_FRAGILITY':
      case 'HIGHLY_FRAGILE':
        return 'text-rose-400 bg-rose-500/10 border-rose-500/30';
      default:
        return 'text-slate-400 bg-slate-500/10 border-slate-500/30';
    }
  };

  const formatVerdictLabel = (verdict: string) => {
    if (verdict === 'HIGHLY_ROBUST') return 'STRUCTURAL STABILITY ONLY (NO ML RE-SCORING)';
    return verdict.replace(/_/g, ' ');
  };

  const getRankStabilityBadge = (status: string) => {
    switch (status) {
      case 'STABLE':
        return 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30';
      case 'MODERATE_SHIFT':
        return 'bg-amber-500/10 text-amber-300 border-amber-500/30';
      case 'FRAGILE':
        return 'bg-rose-500/10 text-rose-300 border-rose-500/30';
      default:
        return 'bg-slate-500/10 text-slate-400 border-slate-500/30';
    }
  };

  return (
    <div className="space-y-6 font-mono">
      {/* 1. Header & Summary Banner */}
      <div className="glass-panel p-6 rounded-xl border border-border">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <div className="flex items-center space-x-2">
              <Activity className="w-5 h-5 text-sky-400" />
              <h3 className="text-base font-bold text-white">Visibility Sensitivity Lab</h3>
              <span className="px-2 py-0.5 text-[10px] rounded bg-sky-500/20 text-sky-300 border border-sky-500/30">
                Pillar 3 Stress Test
              </span>
            </div>
            <p className="text-xs text-slate-400 mt-1 max-w-2xl">
              Evaluates graph-derived finding stability under controlled edge and identity masking scenarios
              (5%, 10%, 20%, 40% masking at fixed seeds).
            </p>
          </div>

          <div className="flex items-center space-x-6 shrink-0">
            <div className="text-right">
              <span className="text-[10px] text-slate-500 block uppercase">
                Structural Network Stability (No ML Re-Scoring)
              </span>
              <span
                className={`px-2 py-0.5 rounded text-xs font-bold border inline-block mt-0.5 ${getRobustnessColor(
                  overall_robustness
                )}`}
              >
                {formatVerdictLabel(overall_robustness)}
              </span>
            </div>
            <div className="w-px h-8 bg-border" />
            <div className="text-right">
              <span className="text-[10px] text-slate-500 block uppercase">Rank Correlation</span>
              <span className="text-base font-bold text-white">{spearman_rank_correlation_est.toFixed(2)}</span>
            </div>
            <div className="w-px h-8 bg-border" />
            <div className="text-right">
              <span className="text-[10px] text-slate-500 block uppercase">Top-K Stability</span>
              <span className="text-base font-bold text-emerald-400">
                {(top_k_stability_score * 100).toFixed(0)}%
              </span>
            </div>
          </div>
        </div>

        {/* Mandatory Epistemic Limitation Disclaimer */}
        <div className="mt-4 p-3 bg-amber-500/10 border border-amber-500/20 rounded-lg flex items-start space-x-3 text-xs text-amber-300">
          <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <div>
              <strong className="text-amber-200">Structural-Only Claim Boundary (ML Inference Not Re-Scored): </strong>
              {stability_scope_note ||
                'Evaluates graph topology and deterministic verification rules under simulated masking only. GBDT model inference was NOT re-executed and risk_score_delta=0.0 is fixed by construction.'}
            </div>
            <div>
              <strong className="text-amber-200">Statutory Limitation Notice: </strong>
              {limitations_disclaimer}
            </div>
          </div>
        </div>
      </div>

      {/* 2. Strategy Filter Bar */}
      <div className="flex items-center justify-between">
        <div className="flex items-center space-x-2">
          <Filter className="w-3.5 h-3.5 text-slate-500" />
          <span className="text-xs text-slate-400">Strategy:</span>
          {['ALL', 'RANDOM_EDGE_MASKING', 'DEGREE_BIASED_MASKING'].map((strat) => (
            <button
              key={strat}
              onClick={() => setFilterStrategy(strat)}
              className={`px-3 py-1 rounded text-xs transition-colors border ${
                filterStrategy === strat
                  ? 'bg-sky-500/20 border-sky-400 text-sky-300 font-bold'
                  : 'bg-surface border-border text-slate-400 hover:text-slate-200'
              }`}
            >
              {strat === 'ALL' ? 'All Strategies' : strat.replace(/_/g, ' ')}
            </button>
          ))}
        </div>
        <div className="text-[11px] text-slate-500">
          {filteredScenarios.length} controlled scenarios evaluated
        </div>
      </div>

      {/* 3. Scenarios Matrix Table */}
      <div className="glass-panel rounded-xl border border-border overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-surface/80 border-b border-border/80 text-slate-400">
              <tr>
                <th className="px-4 py-3 font-semibold">Scenario</th>
                <th className="px-4 py-3 font-semibold text-center">Mask Rate</th>
                <th className="px-4 py-3 font-semibold text-center">Seed</th>
                <th className="px-4 py-3 font-semibold text-right">Degree (Base &rarr; Mask)</th>
                <th className="px-4 py-3 font-semibold text-right">Volume Retained</th>
                <th className="px-4 py-3 font-semibold text-right">Risk Score & Delta</th>
                <th className="px-4 py-3 font-semibold text-center">Rank Stability</th>
                <th className="px-4 py-3 font-semibold text-center">Action Stability</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/40">
              {filteredScenarios.map((sc) => {
                const maskedVol = (sc.masked_counterparty_volume ?? sc.masked_volume ?? 0);
                const baseVol = (sc.baseline_counterparty_volume ?? sc.baseline_volume ?? 0);
                const volPct =
                  sc.volume_retention_pct !== undefined
                    ? Number(sc.volume_retention_pct).toFixed(1)
                    : baseVol > 0
                    ? ((maskedVol / baseVol) * 100).toFixed(1)
                    : '100.0';
                const simScore =
                  typeof sc.simulated_risk_score === 'number'
                    ? sc.simulated_risk_score
                    : baseline_risk_score ?? 0;
                const scoreDelta =
                  typeof sc.risk_score_delta === 'number' ? sc.risk_score_delta : 0;
                return (
                  <tr key={sc.scenario_id} className="hover:bg-surface-raised/30 transition-colors">
                    <td className="px-4 py-3 font-medium text-slate-200">
                      <div>{sc.scenario_name}</div>
                      <div className="text-[10px] text-slate-500">{sc.strategy}</div>
                    </td>
                    <td className="px-4 py-3 text-center text-slate-300">
                      <span className="px-2 py-0.5 rounded bg-slate-800 text-sky-300 border border-slate-700 text-[11px]">
                        {(sc.masking_rate * 100).toFixed(0)}%
                      </span>
                    </td>
                    <td className="px-4 py-3 text-center text-slate-400 text-[11px]">{sc.seed}</td>
                    <td className="px-4 py-3 text-right">
                      <span className="text-slate-400">{sc.baseline_degree}</span>
                      <span className="text-slate-600 mx-1">&rarr;</span>
                      <span className="font-bold text-white">{sc.masked_degree}</span>
                      <span className="text-[10px] text-rose-400 ml-1.5">
                        ({sc.degree_delta_pct > 0 ? `+${sc.degree_delta_pct}` : sc.degree_delta_pct}%)
                      </span>
                    </td>
                    <td className="px-4 py-3 text-right">
                      <div className="font-bold text-slate-200">
                        ₹{maskedVol.toLocaleString()}
                      </div>
                      <div className="text-[10px] text-slate-500">{volPct}% retained</div>
                    </td>
                    <td className="px-4 py-3 text-right">
                      <div className="font-bold text-white">{simScore.toFixed(3)}</div>
                      <div
                        className={`text-[10px] ${
                          scoreDelta < 0
                            ? 'text-rose-400'
                            : scoreDelta > 0
                            ? 'text-emerald-400'
                            : 'text-slate-400'
                        }`}
                      >
                        {sc.model_score_invariant
                          ? 'Not Re-Scored (0.0)'
                          : scoreDelta > 0
                          ? `+${scoreDelta}`
                          : `${scoreDelta}`}
                      </div>
                    </td>
                    <td className="px-4 py-3 text-center">
                      <span
                        className={`px-2 py-0.5 rounded text-[10px] font-bold border ${getRankStabilityBadge(
                          sc.rank_stability
                        )}`}
                      >
                        {sc.rank_stability}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-center">
                      <span className="text-[10px] text-slate-300">
                        {sc.recommendation_stability
                          ? sc.recommendation_stability.replace(/_/g, ' ')
                          : 'UNCHANGED'}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Footer Run Context */}
      <div className="flex justify-between items-center text-[10px] text-slate-500">
        <div>Controlled Scenario Run ID: <span className="text-slate-400">{run_id}</span></div>
        <div>Baseline Account Risk Score: <span className="text-sky-300">{baseline_risk_score.toFixed(4)}</span></div>
      </div>
    </div>
  );
};
