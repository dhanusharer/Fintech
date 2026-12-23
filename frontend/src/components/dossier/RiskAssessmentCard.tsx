import React from 'react';
import {
  Scale,
  ShieldCheck,
  AlertTriangle,
  AlertOctagon,
  CheckCircle,
  TrendingUp,
  Cpu,
} from 'lucide-react';
import type { RiskAssessment, RiskTier } from '../../types';
import { formatRiskScore, getRiskTierBadge } from '../../utils/formatters';

interface Props {
  risk: RiskAssessment;
}

export const RiskAssessmentCard: React.FC<Props> = ({ risk }) => {
  const badge = getRiskTierBadge(risk.risk_tier as RiskTier);

  // Policy action mapped from backend risk tier without inventing legal determinations
  const getPolicyAction = () => {
    switch (risk.risk_tier) {
      case 'CRITICAL':
        return {
          title: 'Immediate Debit Freeze Review',
          subtitle: 'Corroborate multi-burst transaction velocity and escalate to Senior Compliance Officer.',
          color: 'text-red-400',
        };
      case 'HIGH':
        return {
          title: 'Enhanced Due Diligence (EDD)',
          subtitle: 'Verify counterparty KYC, contact information vintage, and dormant activation patterns.',
          color: 'text-orange-400',
        };
      case 'MEDIUM':
        return {
          title: 'Periodic Transaction Review',
          subtitle: 'Monitor against rolling 30-day velocity ceilings and alert thresholds.',
          color: 'text-amber-400',
        };
      case 'LOW':
      default:
        return {
          title: 'Standard Transaction Monitoring',
          subtitle: 'No immediate investigative intervention required under current risk policy.',
          color: 'text-emerald-400',
        };
    }
  };

  const action = getPolicyAction();

  return (
    <div className="glass-panel p-6 rounded-xl border border-border space-y-6">
      <div className="flex items-center justify-between border-b border-border/80 pb-4">
        <h3 className="text-sm font-mono font-bold uppercase tracking-wider text-white flex items-center gap-2">
          <Scale className="w-4 h-4 text-sky-400" />
          Risk Policy Assessment
        </h3>
        <span className="text-xs font-mono text-slate-400">
          Policy Version: {risk.policy_version}
        </span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        {/* Model Score & Calibration */}
        <div className="p-4 rounded-xl bg-[#080C14] border border-border space-y-2">
          <span className="text-xs font-mono text-slate-400 block uppercase">
            Model Prediction Score
          </span>
          <div className="flex items-baseline gap-2">
            <span className="text-3xl font-mono font-bold text-white">
              {formatRiskScore(risk.model_score)}
            </span>
            <span className="text-xs text-slate-500 font-mono">/ 1.0000</span>
          </div>
          <div className="pt-2 border-t border-border/60 text-xs font-mono">
            <span className="text-slate-400 block">Calibration State:</span>
            <span className={risk.is_calibrated ? 'text-emerald-400 font-bold' : 'text-amber-400 font-bold'}>
              {risk.is_calibrated ? 'Calibrated Probability' : 'Empirical Ranking Score'}
            </span>
            <span className="text-[10px] text-slate-500 block mt-0.5">
              Transform: {risk.calibration_version}
            </span>
          </div>
        </div>

        {/* Assigned Risk Tier */}
        <div className="p-4 rounded-xl bg-[#080C14] border border-border space-y-2">
          <span className="text-xs font-mono text-slate-400 block uppercase">
            Backend Assigned Tier
          </span>
          <div className="flex items-center gap-2 mt-1">
            <span
              className={`px-3 py-1.5 rounded-lg border font-mono font-bold text-base ${badge.bg} ${badge.text} ${badge.border} ${badge.glow}`}
            >
              {risk.risk_tier}
            </span>
          </div>
          <p className="text-xs text-slate-400 font-mono pt-2 border-t border-border/60">
            Assigned strictly via backend risk policy rules without client threshold overrides.
          </p>
        </div>

        {/* Policy Action Recommendation */}
        <div className="p-4 rounded-xl bg-[#080C14] border border-border space-y-2">
          <span className="text-xs font-mono text-slate-400 block uppercase">
            Recommended Action
          </span>
          <span className={`text-sm font-bold font-mono block ${action.color}`}>
            {action.title}
          </span>
          <p className="text-[11px] text-slate-400 leading-relaxed pt-2 border-t border-border/60">
            {action.subtitle}
          </p>
        </div>
      </div>
    </div>
  );
};
