import React from 'react';
import {
  Cpu,
  Clock,
  Layers,
  ShieldCheck,
  Scale,
  CheckCircle,
  FileCheck2,
} from 'lucide-react';
import type { RiskAssessment } from '../../types';

interface Props {
  risk: RiskAssessment;
}

export const ModelProvenancePanel: React.FC<Props> = ({ risk }) => {
  return (
    <div className="glass-panel p-6 rounded-xl border border-border space-y-6">
      <div className="flex items-center justify-between border-b border-border/80 pb-4">
        <h3 className="text-sm font-mono font-bold uppercase tracking-wider text-white flex items-center gap-2">
          <FileCheck2 className="w-4 h-4 text-emerald-400" />
          Model Scoring Provenance & Traceability
        </h3>
        <span className="text-xs font-mono text-emerald-400 flex items-center gap-1.5">
          <CheckCircle className="w-3.5 h-3.5" />
          Audit Traceable
        </span>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4 text-xs font-mono">
        {/* Model Version */}
        <div className="p-3.5 rounded-lg bg-[#080C14] border border-border space-y-1">
          <span className="text-slate-400 block text-[10px] uppercase">Ensemble Version</span>
          <span className="text-white font-bold text-sm block">
            {risk.model_version}
          </span>
          <span className="text-slate-500 text-[11px] block">
            LightGBM (60%) + XGBoost (35%) + CatBoost (5%)
          </span>
        </div>

        {/* Feature Engine */}
        <div className="p-3.5 rounded-lg bg-[#080C14] border border-border space-y-1">
          <span className="text-slate-400 block text-[10px] uppercase">Feature Set Artifact</span>
          <span className="text-white font-bold text-sm block">
            {risk.feature_version}
          </span>
          <span className="text-slate-500 text-[11px] block">
            128 leakage-free behavioral, temporal &amp; relational features
          </span>
        </div>

        {/* Calibration Protocol */}
        <div className="p-3.5 rounded-lg bg-[#080C14] border border-border space-y-1">
          <span className="text-slate-400 block text-[10px] uppercase">Calibration Scope</span>
          <span className="text-amber-400 font-bold text-sm block">
            {risk.calibration_version}
          </span>
          <span className="text-slate-500 text-[11px] block">
            Fitted strictly on 5-fold Out-of-Fold training set
          </span>
        </div>

        {/* Scoring Timestamp */}
        <div className="p-3.5 rounded-lg bg-[#080C14] border border-border space-y-1">
          <span className="text-slate-400 block text-[10px] uppercase">Batch Scoring Timestamp</span>
          <span className="text-white font-bold text-xs block">
            {new Date(risk.scored_at).toISOString()}
          </span>
          <span className="text-slate-500 text-[10px] block">
            Point-in-time snapshot before observation cutoff
          </span>
        </div>

        {/* Policy Engine */}
        <div className="p-3.5 rounded-lg bg-[#080C14] border border-border space-y-1">
          <span className="text-slate-400 block text-[10px] uppercase">Risk Policy Specification</span>
          <span className="text-white font-bold text-sm block">
            v{risk.policy_version}
          </span>
          <span className="text-slate-500 text-[11px] block">
            configs/risk_policy.yaml
          </span>
        </div>

        {/* Target Dataset Snapshot */}
        <div className="p-3.5 rounded-lg bg-[#080C14] border border-border space-y-1">
          <span className="text-slate-400 block text-[10px] uppercase">Dataset Cutoff Snapshot</span>
          <span className="text-sky-400 font-bold text-sm block">
            June 30, 2025
          </span>
          <span className="text-slate-500 text-[11px] block">
            RBIH NFPC Phase 2 Frozen Records
          </span>
        </div>
      </div>
    </div>
  );
};
