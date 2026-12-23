import React, { useState } from 'react';
import {
  ShieldAlert,
  CheckCircle2,
  AlertTriangle,
  Database,
  UserCheck,
  Filter,
  Info,
} from 'lucide-react';
import type { VerificationRecommendationResponse } from '../../types';

interface VerificationActionsViewProps {
  recommendations: VerificationRecommendationResponse;
}

export const VerificationActionsView: React.FC<VerificationActionsViewProps> = ({ recommendations }) => {
  const [filterPriority, setFilterPriority] = useState<'ALL' | 'HIGH' | 'MEDIUM' | 'LOW'>('ALL');

  const {
    actions,
    total_recommended_actions,
    disclaimer,
  } = recommendations;

  const high_priority_count = actions.filter((a) => a.priority === 'HIGH').length;

  const filteredActions = actions.filter((act) => {
    if (filterPriority === 'ALL') return true;
    return act.priority === filterPriority;
  });

  const getPriorityColor = (priority: string) => {
    switch (priority) {
      case 'HIGH':
        return 'bg-rose-500/10 text-rose-400 border-rose-500/30';
      case 'MEDIUM':
        return 'bg-amber-500/10 text-amber-400 border-amber-500/30';
      case 'LOW':
        return 'bg-sky-500/10 text-sky-400 border-sky-500/30';
      default:
        return 'bg-slate-500/10 text-slate-400 border-slate-500/30';
    }
  };

  const getActionTypeLabel = (type: string) => {
    switch (type) {
      case 'CORE_BANKING_LOOKUP':
        return 'Core Banking (CBS) Lookup';
      case 'INTER_BANK_COORDINATION':
        return 'Inter-Bank Settlement Inquiry';
      case 'KYC_RE_VERIFICATION':
        return 'Customer Due Diligence / KYC';
      case 'CLEARING_OPERATIONS_REQUEST':
        return 'Clearing Operations Request';
      case 'TRANSACTION_JOURNAL_REVIEW':
        return 'Transaction Journal Review';
      case 'CHANNEL_LOG_AUDIT':
        return 'Channel Access Log Audit';
      default:
        return type.replace(/_/g, ' ');
    }
  };

  return (
    <div className="space-y-6">
      {/* 1. Header Banner */}
      <div className="glass-panel p-6 rounded-xl border border-border">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <div className="flex items-center space-x-2">
              <ShieldAlert className="w-5 h-5 text-sky-400" />
              <h3 className="text-base font-bold text-white font-mono">
                Deterministic Next Verification Engine
              </h3>
              <span className="px-2 py-0.5 text-[10px] font-mono rounded bg-sky-500/20 text-sky-300 border border-sky-500/30">
                Pillar 4 Action Catalogue
              </span>
            </div>
            <p className="text-xs text-slate-400 mt-1 max-w-2xl font-mono">
              Maps documented relationship and field data gaps to concrete, deterministic verification steps.
              Actions eliminate investigative guesswork without fabricating unobservable records.
            </p>
          </div>

          <div className="flex items-center space-x-4 shrink-0 font-mono">
            <div className="text-right">
              <span className="text-[10px] text-slate-500 block uppercase tracking-wider">Total Actions</span>
              <span className="text-lg font-bold text-white">{total_recommended_actions}</span>
            </div>
            <div className="w-px h-8 bg-border" />
            <div className="text-right">
              <span className="text-[10px] text-rose-400 block uppercase tracking-wider">High Priority</span>
              <span className="text-lg font-bold text-rose-400">{high_priority_count}</span>
            </div>
          </div>
        </div>

        {/* Operational Guardrail Notice */}
        <div className="mt-4 p-3 bg-amber-500/10 border border-amber-500/20 rounded-lg flex items-start space-x-3 text-xs text-amber-300 font-mono">
          <Info className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
          <div>
            <span className="font-bold">Investigative Safeguard: </span>
            {disclaimer || 'Recommendations are gap-resolution checks, NOT coercive commands. They do not constitute an instruction to freeze, flag, or accuse an account.'}
          </div>
        </div>
      </div>

      {/* 2. Priority Filter Bar */}
      <div className="flex items-center justify-between">
        <div className="flex items-center space-x-2">
          <Filter className="w-3.5 h-3.5 text-slate-500" />
          <span className="text-xs font-mono text-slate-400">Filter Priority:</span>
          {(['ALL', 'HIGH', 'MEDIUM', 'LOW'] as const).map((p) => (
            <button
              key={p}
              onClick={() => setFilterPriority(p)}
              className={`px-3 py-1 rounded text-xs font-mono transition-colors border ${
                filterPriority === p
                  ? 'bg-sky-500/20 border-sky-400 text-sky-300 font-bold'
                  : 'bg-surface border-border text-slate-400 hover:text-slate-200'
              }`}
            >
              {p}
            </button>
          ))}
        </div>
        <div className="text-[11px] font-mono text-slate-500">
          Showing {filteredActions.length} of {actions.length} recommendations
        </div>
      </div>

      {/* 3. Action Cards Grid */}
      {filteredActions.length === 0 ? (
        <div className="glass-panel p-12 rounded-xl border border-border text-center font-mono">
          <CheckCircle2 className="w-8 h-8 text-emerald-400 mx-auto mb-2" />
          <p className="text-slate-300 text-sm font-semibold">No Pending Verification Actions</p>
          <p className="text-slate-500 text-xs mt-1 max-w-md mx-auto">
            No actionable relationship or profile gaps were detected under the current filter criteria.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4">
          {filteredActions.map((action) => (
            <div
              key={action.action_id}
              className="glass-panel p-5 rounded-xl border border-border hover:border-slate-600 transition-all space-y-4"
            >
              {/* Card Header */}
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-3 border-b border-border/60">
                <div className="flex items-center space-x-2.5">
                  <span
                    className={`px-2.5 py-0.5 rounded text-[11px] font-mono font-bold border ${getPriorityColor(
                      action.priority
                    )}`}
                  >
                    {action.priority} PRIORITY
                  </span>
                  <span className="font-mono text-xs font-bold text-white">
                    {action.recommendation_title}
                  </span>
                  <span className="font-mono text-[10px] text-slate-500">
                    ({action.action_id})
                  </span>
                  <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-surface-raised text-slate-400 border border-border">
                    {getActionTypeLabel(action.action_type)}
                  </span>
                </div>
                <div className="flex items-center space-x-2 text-[11px] font-mono text-slate-400">
                  <UserCheck className="w-3.5 h-3.5 text-sky-400" />
                  <span>Owner: <strong className="text-slate-300">{action.owner_role}</strong></span>
                </div>
              </div>

              {/* Trigger Gap & Rationale */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs font-mono">
                <div className="space-y-1">
                  <span className="text-[10px] uppercase text-slate-500 font-bold tracking-wider">
                    Identified Trigger Gap
                  </span>
                  <p className="text-slate-300 leading-relaxed bg-surface/40 p-2.5 rounded border border-border/40">
                    {action.trigger_gap}
                  </p>
                </div>

                <div className="space-y-1">
                  <span className="text-[10px] uppercase text-slate-500 font-bold tracking-wider">
                    Investigative Rationale
                  </span>
                  <p className="text-slate-300 leading-relaxed bg-surface/40 p-2.5 rounded border border-border/40">
                    {action.rationale}
                  </p>
                </div>
              </div>

              {/* Supporting Identifiers & Required Source */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs font-mono pt-1">
                <div>
                  <span className="text-[10px] uppercase text-slate-500 font-bold tracking-wider block mb-1">
                    Supporting Identifiers ({action.supporting_ids?.length || 0})
                  </span>
                  <div className="flex flex-wrap gap-1.5">
                    {action.supporting_ids && action.supporting_ids.length > 0 ? (
                      <>
                        {action.supporting_ids.slice(0, 6).map((id, idx) => (
                          <span
                            key={idx}
                            className="px-2 py-0.5 bg-slate-800/80 text-sky-300 rounded border border-slate-700/80 text-[10px]"
                          >
                            {id}
                          </span>
                        ))}
                        {action.supporting_ids.length > 6 && (
                          <span className="px-2 py-0.5 bg-slate-800/40 text-slate-400 rounded text-[10px]">
                            +{action.supporting_ids.length - 6} more
                          </span>
                        )}
                      </>
                    ) : (
                      <span className="text-slate-500 text-[11px]">N/A (General Data Gap)</span>
                    )}
                  </div>
                </div>

                <div>
                  <span className="text-[10px] uppercase text-slate-500 font-bold tracking-wider block mb-1">
                    Required Data Source
                  </span>
                  <div className="flex items-center space-x-2 text-slate-300">
                    <Database className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                    <span className="truncate">{action.required_source}</span>
                  </div>
                </div>
              </div>

              {/* Limitations Notice */}
              <div className="p-2.5 bg-slate-900/60 rounded border border-border/40 text-[11px] font-mono text-slate-400 flex items-start space-x-2">
                <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
                <div>
                  <strong className="text-slate-300">Limitation: </strong>
                  {action.limitations}
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
