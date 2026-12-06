import React from 'react';
import {
  Layers,
  AlertTriangle,
  Info,
  CheckCircle,
  HelpCircle,
  Clock,
  FileSearch,
  Sparkles,
} from 'lucide-react';
import type { EvidenceReport } from '../../types';

interface Props {
  evidence: EvidenceReport;
}

export const EvidenceExplorer: React.FC<Props> = ({ evidence }) => {
  const indicators = evidence.indicators || [];

  const formatValue = (val: any): string => {
    if (val === null || val === undefined) return 'N/A';
    if (typeof val === 'object') {
      return Object.entries(val)
        .map(([k, v]) => `${k.replace(/_/g, ' ')}: ${typeof v === 'number' ? (Number.isInteger(v) ? v : v.toFixed(3)) : v}`)
        .join(' | ');
    }
    return String(val);
  };

  const getSeverityBadge = (severity: string) => {
    const s = (severity || 'MEDIUM').toUpperCase();
    if (s.includes('CRIT') || s.includes('HIGH')) {
      return 'bg-red-500/15 text-red-400 border-red-500/30';
    }
    if (s.includes('MED')) {
      return 'bg-amber-500/15 text-amber-400 border-amber-500/30';
    }
    return 'bg-blue-500/15 text-blue-400 border-blue-500/30';
  };

  return (
    <div className="space-y-6">
      {/* Overview Banner */}
      <div className="glass-panel p-6 rounded-xl border border-border flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h3 className="text-sm font-mono font-bold uppercase tracking-wider text-white flex items-center gap-2">
            <Layers className="w-4 h-4 text-sky-400" />
            Empirical AML Indicators & Rule Findings
          </h3>
          <p className="text-xs text-slate-400 mt-1">
            Observed behavioral clustering, structuring, and dormancy deviations detected prior to cutoff.
          </p>
        </div>

        <div className="flex items-center gap-2 text-xs font-mono">
          <span className="px-3 py-1 rounded-lg bg-[#080C14] border border-border text-slate-300">
            Primary: <strong className="text-amber-400">{evidence.primary_typology || 'None Flagged'}</strong>
          </span>
          <span className="px-3 py-1 rounded-lg bg-[#080C14] border border-border text-slate-300">
            Total Flagged: <strong className="text-white">{evidence.total_indicators_flagged}</strong>
          </span>
        </div>
      </div>

      {/* Empty State */}
      {indicators.length === 0 ? (
        <div className="glass-panel p-12 rounded-xl border border-border text-center space-y-3 font-mono">
          <CheckCircle className="w-8 h-8 text-emerald-400 mx-auto" />
          <h4 className="text-base font-bold text-white">No Suspicious Behavioral Indicators Flagged</h4>
          <p className="text-xs text-slate-400 max-w-md mx-auto leading-relaxed">
            This account did not trigger any point-in-time rule-based AML typologies (e.g. structuring, dormancy reactivation, or counterparty velocity spikes) within historical observation limits.
          </p>
        </div>
      ) : (
        /* Indicator Cards */
        <div className="grid grid-cols-1 gap-4">
          {indicators.map((ind, idx) => (
            <div
              key={ind.indicator_id || idx}
              className="glass-panel p-5 rounded-xl border border-border hover:border-slate-700 transition-colors space-y-4"
            >
              {/* Header */}
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-border/60 pb-3">
                <div className="flex items-center gap-3">
                  <span className="px-2.5 py-1 rounded bg-[#080C14] border border-border font-mono text-xs font-bold text-sky-400">
                    {ind.indicator_id}
                  </span>
                  <div>
                    <h4 className="text-sm font-bold text-white tracking-wide">
                      {ind.name.replace(/_/g, ' ').toUpperCase()}
                    </h4>
                    <span className="text-[11px] font-mono text-slate-400">
                      Typology: <strong className="text-slate-200">{ind.typology}</strong> • Rule v{ind.rule_version || '1.0.0'}
                    </span>
                  </div>
                </div>

                <div className="flex items-center gap-2">
                  <span
                    className={`px-2.5 py-0.5 rounded text-xs font-mono font-bold border ${getSeverityBadge(
                      ind.severity
                    )}`}
                  >
                    {ind.severity} SEVERITY
                  </span>
                </div>
              </div>

              {/* Observed Value vs Threshold Grid */}
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 text-xs font-mono">
                {/* Observed Account Value */}
                <div className="p-3 rounded-lg bg-[#080C14] border border-border space-y-1">
                  <span className="text-slate-400 block text-[10px] uppercase">
                    Observed Account Deviation
                  </span>
                  <span className="text-amber-300 font-bold block text-xs">
                    {formatValue(ind.observed_value)}
                  </span>
                </div>

                {/* Benchmark Threshold */}
                <div className="p-3 rounded-lg bg-[#080C14] border border-border space-y-1">
                  <span className="text-slate-400 block text-[10px] uppercase">
                    Configured Rule Threshold
                  </span>
                  <span className="text-slate-300 font-medium block text-xs">
                    {formatValue(ind.threshold_value)}
                  </span>
                </div>

                {/* Aggregation Window */}
                <div className="p-3 rounded-lg bg-[#080C14] border border-border space-y-1 sm:col-span-2 lg:col-span-1">
                  <span className="text-slate-400 block text-[10px] uppercase">
                    Observation Aggregation Window
                  </span>
                  <span className="text-slate-300 font-medium block text-xs flex items-center gap-1.5">
                    <Clock className="w-3.5 h-3.5 text-sky-400 flex-shrink-0" />
                    {ind.aggregation_window || 'Full Transaction History'}
                  </span>
                </div>
              </div>

              {/* Provenance and Limitations */}
              <div className="space-y-2 text-xs font-mono pt-1">
                {ind.provenance && (
                  <div className="text-slate-400 flex items-start gap-1.5">
                    <span className="text-slate-500 font-semibold uppercase text-[10px] block w-20 flex-shrink-0">
                      Provenance:
                    </span>
                    <span className="text-slate-300 text-[11px]">{ind.provenance}</span>
                  </div>
                )}
                {ind.limitations && (
                  <div className="text-slate-400 flex items-start gap-1.5">
                    <span className="text-amber-500/80 font-semibold uppercase text-[10px] block w-20 flex-shrink-0">
                      Limitations:
                    </span>
                    <span className="text-amber-200/80 text-[11px] leading-relaxed">
                      {ind.limitations}
                    </span>
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Evidentiary Notice */}
      <div className="p-3.5 rounded-xl bg-slate-800/40 border border-slate-700/60 text-xs font-mono text-slate-300 flex items-start gap-2.5">
        <Info className="w-4 h-4 text-sky-400 flex-shrink-0 mt-0.5" />
        <p className="leading-relaxed">
          Rule-based indicators capture empirical patterns (e.g. cash structuring beneath ₹50,000 threshold or abrupt post-dormancy velocity) calculated deterministically from transaction ledgers. They provide corroborated evidentiary context to accompany statistical model scores.
        </p>
      </div>
    </div>
  );
};
