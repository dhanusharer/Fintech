import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  ArrowLeft,
  Copy,
  Check,
  Cpu,
  Clock,
  Layers,
  Info,
  Scale,
  ShieldAlert,
} from 'lucide-react';
import type { AccountDossier, RiskAssessment, RiskTier } from '../../types';
import { formatRiskScore, getRiskTierBadge } from '../../utils/formatters';

interface Props {
  dossier: AccountDossier;
  risk: RiskAssessment;
}

export const AccountHeader: React.FC<Props> = ({ dossier, risk }) => {
  const navigate = useNavigate();
  const [copied, setCopied] = useState(false);

  const badge = getRiskTierBadge(risk.risk_tier as RiskTier);

  const handleCopyId = () => {
    navigator.clipboard.writeText(dossier.account_id);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="space-y-4">
      {/* Back button */}
      <div>
        <button
          onClick={() => navigate('/triage')}
          className="inline-flex items-center space-x-2 text-xs font-mono text-slate-400 hover:text-white transition-colors"
          aria-label="Back to Triage Queue"
        >
          <ArrowLeft className="w-4 h-4" />
          <span>Back to Triage Queue</span>
        </button>
      </div>

      {/* Main Header Banner */}
      <div className="glass-panel p-6 rounded-2xl border border-border shadow-2xl relative overflow-hidden space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-6">
          {/* Left: Account ID & Key Metadata */}
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-3">
              <h1 className="text-2xl sm:text-3xl font-bold font-mono text-white tracking-wide">
                {dossier.account_id}
              </h1>

              <button
                onClick={handleCopyId}
                className="p-1.5 rounded-lg bg-surface border border-border text-slate-400 hover:text-white hover:bg-surface-raised transition-colors"
                title="Copy Account ID"
                aria-label="Copy Account Identifier"
              >
                {copied ? <Check className="w-4 h-4 text-emerald-400" /> : <Copy className="w-4 h-4" />}
              </button>

              <span
                className={`px-3 py-1 rounded-md text-xs font-mono font-bold border ${badge.bg} ${badge.text} ${badge.border} ${badge.glow}`}
              >
                {risk.risk_tier} RISK
              </span>

              <span
                className={`px-2.5 py-0.5 rounded text-xs font-mono font-semibold uppercase ${
                  dossier.account_status === 'frozen'
                    ? 'bg-red-500/10 text-red-400 border border-red-500/30'
                    : 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/30'
                }`}
              >
                {dossier.account_status}
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-400 font-mono">
              <span className="flex items-center gap-1.5">
                <Clock className="w-3.5 h-3.5 text-sky-400" />
                Scored: {new Date(risk.scored_at).toLocaleString()}
              </span>
              <span>•</span>
              <span className="flex items-center gap-1.5">
                <Cpu className="w-3.5 h-3.5 text-indigo-400" />
                Model: {risk.model_version}
              </span>
              <span>•</span>
              <span className="flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5 text-emerald-400" />
                Features: {risk.feature_version}
              </span>
              <span>•</span>
              <span className="text-amber-400">
                Calibration: {risk.is_calibrated ? 'Calibrated Probability' : 'Empirical Score'} ({risk.calibration_version})
              </span>
            </div>
          </div>

          {/* Right: Score Metrics Pill */}
          <div className="flex items-center gap-3">
            <div className="px-5 py-3 rounded-xl bg-[#080C14] border border-border flex items-baseline gap-2">
              <div>
                <span className="text-[10px] font-mono text-slate-400 block uppercase">
                  Backend Risk Score
                </span>
                <span className="text-2xl font-mono font-bold text-white">
                  {formatRiskScore(risk.model_score)}
                </span>
              </div>
              <span className="text-xs text-slate-500 font-mono">/ 1.0000</span>
            </div>
          </div>
        </div>

        {/* Prominent Statutory Disclaimer */}
        <div className="p-3 rounded-lg bg-amber-500/10 border border-amber-500/20 text-xs text-amber-200/90 flex items-start gap-2.5">
          <Info className="w-4 h-4 text-amber-400 flex-shrink-0 mt-0.5" />
          <p className="font-mono text-[11px] leading-relaxed">
            <strong className="text-amber-300">Evidentiary Governance Principle:</strong> Risk scores are investigative ranking signals and do not establish that an account is fraudulent. Formal regulatory actions require verified transaction and identity corroboration.
          </p>
        </div>
      </div>
    </div>
  );
};
