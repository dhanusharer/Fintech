import React from 'react';
import {
  Cpu,
  TrendingUp,
  AlertTriangle,
  Info,
  Layers,
  Sparkles,
} from 'lucide-react';
import type { RiskAssessment } from '../../types';

interface Props {
  risk: RiskAssessment;
}

export const FeatureAttributionPanel: React.FC<Props> = ({ risk }) => {
  const factors = risk.top_factors || [];

  return (
    <div className="space-y-6">
      {/* Overview Banner */}
      <div className="glass-panel p-6 rounded-xl border border-border flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h3 className="text-sm font-mono font-bold uppercase tracking-wider text-white flex items-center gap-2">
            <Cpu className="w-4 h-4 text-indigo-400" />
            Model Feature Attribution ({risk.model_version})
          </h3>
          <p className="text-xs text-slate-400 mt-1">
            Algorithmic feature importance and directional risk attributions calculated by the GBDT ensemble.
          </p>
        </div>

        <div className="text-xs font-mono px-3 py-1 rounded-lg bg-[#080C14] border border-border text-slate-300">
          Features Engine: <strong className="text-sky-400">{risk.feature_version}</strong>
        </div>
      </div>

      {/* Critical Separation & Caution Notice */}
      <div className="p-4 rounded-xl bg-indigo-500/10 border border-indigo-500/20 text-xs font-mono text-indigo-200/90 flex items-start gap-3">
        <Info className="w-4 h-4 text-indigo-400 flex-shrink-0 mt-0.5" />
        <div className="space-y-1">
          <strong className="text-indigo-300 block">
            Algorithmic Attribution Notice (Not Independent Proof of Crime)
          </strong>
          <p className="leading-relaxed text-[11px]">
            Feature attributions reflect statistical model correlations and decision-tree split weights. They indicate why the machine learning ensemble assigned an elevated ranking, but <strong>must never be presented in court or statutory filings as independent factual proof of money laundering</strong>. Independent proof requires ledger-corroborated evidence from the Evidence Explorer.
          </p>
        </div>
      </div>

      {/* Factors Grid */}
      {factors.length === 0 ? (
        <div className="glass-panel p-8 rounded-xl border border-border text-center text-slate-400 font-mono text-xs">
          No top feature attribution records returned for this account scoring pass.
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {factors.map((factor, idx) => {
            const isHighRisk = factor.impact_direction === 'HIGH_RISK';
            return (
              <div
                key={idx}
                className="glass-panel p-4 rounded-xl border border-border hover:border-slate-700 transition-colors flex flex-col justify-between space-y-3 font-mono text-xs"
              >
                <div className="space-y-2">
                  <div className="flex items-start justify-between gap-2">
                    <span className="font-bold text-sky-300 tracking-wide">
                      {factor.factor_name}
                    </span>
                    <span
                      className={`px-2 py-0.5 rounded text-[10px] font-bold border ${
                        isHighRisk
                          ? 'bg-red-500/15 text-red-400 border-red-500/30'
                          : 'bg-amber-500/15 text-amber-400 border-amber-500/30'
                      }`}
                    >
                      {factor.impact_direction}
                    </span>
                  </div>

                  <p className="text-slate-300 text-[11px] leading-relaxed">
                    {factor.summary}
                  </p>
                </div>

                <div className="pt-2 border-t border-border/60 flex items-center justify-between text-[10px] text-slate-500">
                  <span>Category: {factor.category}</span>
                  <span className="text-slate-400">Obs: {factor.observed_value}</span>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
