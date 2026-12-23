import React from 'react';
import type { EvidenceReport, RiskAssessment, RiskTier } from '../../types';
import { formatRiskScore, getRiskTierBadge } from '../../utils/formatters';
import {
  AlertTriangle,
  Layers,
  Info,
  Scale,
  ShieldCheck,
} from 'lucide-react';

interface Props {
  evidence: EvidenceReport;
  risk: RiskAssessment;
}

export const EvidencePanel: React.FC<Props> = ({ evidence, risk }) => {
  const badge = getRiskTierBadge(risk.risk_tier as RiskTier);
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
      return 'bg-red-500/20 text-red-400 border-red-500/30';
    }
    if (s.includes('MED')) {
      return 'bg-amber-500/20 text-amber-400 border-amber-500/30';
    }
    return 'bg-blue-500/20 text-blue-400 border-blue-500/30';
  };

  const policyAction =
    risk.model_score >= 0.85
      ? 'IMMEDIATE_DEBIT_FREEZE_REVIEW'
      : risk.model_score >= 0.65
      ? 'ENHANCED_DUE_DILIGENCE'
      : risk.model_score >= 0.40
      ? 'PERIODIC_MONITORING'
      : 'STANDARD_MONITORING';

  return (
    <div className="space-y-6">
      {/* 1. Risk Tier & Policy Action Overview */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        {/* Risk Score Card */}
        <div className="glass-panel p-5 rounded-xl border border-border flex items-center justify-between">
          <div>
            <span className="text-xs font-mono text-slate-400 uppercase tracking-wider block">
              Model Risk Score
            </span>
            <div className="flex items-baseline space-x-2 mt-1">
              <span className="text-3xl font-mono font-bold text-white">
                {formatRiskScore(risk.model_score)}
              </span>
              <span className="text-xs text-slate-400 font-mono">/ 1.0000</span>
            </div>
            <p className="text-[11px] text-slate-400 mt-1">
              {risk.is_calibrated ? 'Calibrated probability' : 'Empirical ranking metric'}
            </p>
          </div>
          <div className={`px-3 py-1.5 rounded-lg border font-mono font-bold text-sm ${badge.bg} ${badge.text} ${badge.border} ${badge.glow}`}>
            {risk.risk_tier}
          </div>
        </div>

        {/* Policy Action Card */}
        <div className="glass-panel p-5 rounded-xl border border-border flex flex-col justify-between">
          <div>
            <span className="text-xs font-mono text-slate-400 uppercase tracking-wider block">
              Policy Action Recommendation
            </span>
            <span className="text-base font-bold text-white mt-1 block font-mono">
              {policyAction}
            </span>
          </div>
          <div className="text-xs text-slate-400 mt-2 flex items-center gap-1 font-mono">
            <span>Model: {risk.model_version}</span>
          </div>
        </div>

        {/* Primary Typology Card */}
        <div className="glass-panel p-5 rounded-xl border border-border flex flex-col justify-between">
          <div>
            <span className="text-xs font-mono text-slate-400 uppercase tracking-wider block">
              Primary Behavioral Typology
            </span>
            <span className="text-sm font-bold text-amber-300 mt-1 flex items-center gap-1.5">
              <AlertTriangle className="w-4 h-4 text-amber-400 flex-shrink-0" />
              {evidence.primary_typology || 'Elevated Risk Activity'}
            </span>
          </div>
          <div className="text-xs text-slate-400 mt-2 font-mono">
            {evidence.total_indicators_flagged} behavioral indicators flagged
          </div>
        </div>
      </div>

      {/* 2. Observed AML Indicators Table */}
      <div className="glass-panel rounded-xl overflow-hidden border border-border">
        <div className="px-5 py-4 border-b border-border flex items-center justify-between bg-[#0B1120]">
          <h3 className="text-sm font-bold uppercase tracking-wider text-slate-200 flex items-center gap-2">
            <Layers className="w-4 h-4 text-sky-400" />
            Observed Behavioral & Profile Indicators
          </h3>
          <span className="text-xs font-mono text-slate-400">
            {indicators.length} Active Findings
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm text-slate-300">
            <thead className="bg-[#080C14] text-xs uppercase font-mono text-slate-400 border-b border-border">
              <tr>
                <th className="py-3 px-4 font-semibold">Rule Code</th>
                <th className="py-3 px-4 font-semibold">Typology / Indicator</th>
                <th className="py-3 px-4 font-semibold">Observed Account Value</th>
                <th className="py-3 px-4 font-semibold">Threshold Baseline</th>
                <th className="py-3 px-4 font-semibold">Severity</th>
                <th className="py-3 px-4 font-semibold">Window / Provenance</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/60">
              {indicators.map((ind, idx) => (
                <tr key={ind.indicator_id || idx} className="hover:bg-surface-raised/40 transition-colors">
                  <td className="py-3 px-4 font-mono text-xs font-bold text-sky-400">
                    {ind.indicator_id}
                  </td>
                  <td className="py-3 px-4 font-medium text-white">
                    <span className="block">{ind.name.replace(/_/g, ' ')}</span>
                    {ind.typology && (
                      <span className="text-[11px] text-slate-400 font-mono block">Typology: {ind.typology}</span>
                    )}
                  </td>
                  <td className="py-3 px-4 font-mono font-semibold text-amber-300 text-xs">
                    {formatValue(ind.observed_value)}
                  </td>
                  <td className="py-3 px-4 font-mono text-xs text-slate-400">
                    {formatValue(ind.threshold_value)}
                  </td>
                  <td className="py-3 px-4 font-mono text-xs">
                    <span className={`px-2 py-0.5 rounded border font-bold ${getSeverityBadge(ind.severity)}`}>
                      {ind.severity}
                    </span>
                  </td>
                  <td className="py-3 px-4 text-xs font-mono text-slate-400">
                    <span className="block text-slate-300">{ind.aggregation_window || 'Transaction History'}</span>
                    {ind.provenance && (
                      <span className="text-[10px] text-slate-500 block truncate max-w-[200px]" title={ind.provenance}>
                        {ind.provenance}
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* 3. Top Model Risk Factors */}
      {risk.top_factors && risk.top_factors.length > 0 && (
        <div className="glass-panel p-5 rounded-xl border border-border space-y-3">
          <h4 className="text-xs font-mono uppercase font-bold text-slate-300 flex items-center gap-2">
            <Scale className="w-4 h-4 text-indigo-400" />
            Top Model Explainability Factors ({risk.model_version})
          </h4>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            {risk.top_factors.map((factor, idx) => (
              <div
                key={idx}
                className="p-3 rounded-lg bg-[#080C14] border border-border flex flex-col justify-between space-y-2 text-xs font-mono"
              >
                <div className="flex items-start justify-between">
                  <span className="text-sky-300 font-bold">{factor.factor_name}</span>
                  <span className={`text-[10px] px-1.5 py-0.5 rounded font-bold ${factor.impact_direction === 'HIGH_RISK' ? 'bg-red-500/20 text-red-400' : 'bg-amber-500/20 text-amber-400'}`}>
                    {factor.impact_direction}
                  </span>
                </div>
                <p className="text-slate-300 text-[11px] leading-relaxed">
                  {factor.summary}
                </p>
                <div className="text-[10px] text-slate-500">
                  Category: {factor.category}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* 4. Mandatory Associative Evidence Disclaimer */}
      <div className="p-4 rounded-xl bg-amber-500/10 border border-amber-500/20 text-xs text-amber-200/90 flex items-start space-x-3">
        <Info className="w-5 h-5 text-amber-400 flex-shrink-0 mt-0.5" />
        <div className="space-y-1">
          <span className="font-bold text-amber-300 block">Compliance & Evidentiary Disclaimer</span>
          <p>
            {risk.score_disclaimer ||
              'Model score and indicators are empirical triage aids derived strictly prior to the observation cutoff. Under banking regulation and evidentiary guidelines, these metrics do not constitute verified legal determinations of guilt or criminal mule activity.'}
          </p>
        </div>
      </div>
    </div>
  );
};
