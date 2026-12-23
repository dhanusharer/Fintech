import React from 'react';
import {
  Compass,
  AlertTriangle,
  Info,
  CheckCircle,
  Clock,
  ShieldCheck,
  TrendingUp,
  Layers,
  Database,
  Eye,
} from 'lucide-react';
import type { AccountObservabilityProfile } from '../../types';
import { formatINR } from '../../utils/formatters';

interface Props {
  observability: AccountObservabilityProfile;
}

export const ObservabilityProfileView: React.FC<Props> = ({ observability }) => {
  const cr = observability.counterparty_resolution;
  const tw = observability.transaction_weighted_mix;
  const fc = observability.field_coverage;
  const tc = observability.temporal_coverage;

  return (
    <div className="space-y-6">
      {/* 1. Header Banner */}
      <div className="glass-panel p-6 rounded-xl border border-border flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h3 className="text-sm font-mono font-bold uppercase tracking-wider text-white flex items-center gap-2">
            <Compass className="w-4 h-4 text-sky-400" />
            Relationship Observability Profile & Visibility Limits
          </h3>
          <p className="text-xs text-slate-400 mt-1">
            Quantifies dataset-observed counterparty resolution and transaction-weighted coverage with explicit denominators.
          </p>
        </div>

        <div className="flex items-center gap-2 text-xs font-mono">
          <span className="px-3 py-1 rounded-lg bg-[#080C14] border border-border text-slate-300">
            Observed Counterparties: <strong className="text-white">{cr.total_distinct_counterparties}</strong>
          </span>
          <span className="px-3 py-1 rounded-lg bg-[#080C14] border border-border text-slate-300">
            Observed Volume: <strong className="text-emerald-400">{formatINR(tw.total_volume_with_counterparty)}</strong>
          </span>
        </div>
      </div>

      {/* 2. Counterparty Resolution Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 text-xs font-mono">
        {/* Verified Internal Accounts */}
        <div className="p-4 rounded-xl bg-[#080C14] border border-border space-y-1">
          <span className="text-slate-400 block text-[10px] uppercase">Verified Internal Accounts</span>
          <div className="flex items-baseline gap-2">
            <span className="text-2xl font-bold text-sky-400">
              {cr.verified_internal_count}
            </span>
            <span className="text-xs text-slate-500">
              / {cr.total_distinct_counterparties} ({cr.verified_internal_share.toFixed(1)}%)
            </span>
          </div>
          <span className="text-slate-500 text-[10px] block mt-1">
            Matched against accounts dimension
          </span>
        </div>

        {/* Unresolved Account Endpoints */}
        <div className="p-4 rounded-xl bg-[#080C14] border border-border space-y-1">
          <span className="text-slate-400 block text-[10px] uppercase">Unresolved Account-Like IDs</span>
          <div className="flex items-baseline gap-2">
            <span className={`text-2xl font-bold ${cr.unresolved_account_count > 0 ? 'text-amber-400' : 'text-slate-300'}`}>
              {cr.unresolved_account_count}
            </span>
            <span className="text-xs text-slate-500">
              / {cr.total_distinct_counterparties} ({cr.unresolved_account_share.toFixed(1)}%)
            </span>
          </div>
          <span className="text-slate-500 text-[10px] block mt-1">
            ACCT_* format; absent from dimension
          </span>
        </div>

        {/* Domestic External Endpoints */}
        <div className="p-4 rounded-xl bg-[#080C14] border border-border space-y-1">
          <span className="text-slate-400 block text-[10px] uppercase">Domestic External Endpoints</span>
          <div className="flex items-baseline gap-2">
            <span className="text-2xl font-bold text-white">
              {cr.domestic_external_count}
            </span>
            <span className="text-xs text-slate-500">
              / {cr.total_distinct_counterparties} ({cr.domestic_external_share.toFixed(1)}%)
            </span>
          </div>
          <span className="text-slate-500 text-[10px] block mt-1">
            CP_* domestic merchants & parties
          </span>
        </div>

        {/* Account-Formatted Match Rate */}
        <div className="p-4 rounded-xl bg-[#080C14] border border-border space-y-1">
          <span className="text-slate-400 block text-[10px] uppercase">Account ID Resolution Rate</span>
          <div className="flex items-baseline gap-2">
            <span className="text-2xl font-bold text-emerald-400">
              {cr.account_formatted_match_rate != null
                ? `${cr.account_formatted_match_rate.toFixed(1)}%`
                : 'N/A'}
            </span>
          </div>
          <span className="text-slate-500 text-[10px] block mt-1">
            {cr.verified_internal_count + cr.unresolved_account_count > 0
              ? 'Of ACCT-formatted counterparties resolved'
              : 'No ACCT-formatted counterparties observed (denominator 0)'}
          </span>
        </div>
      </div>

      {/* 3. Transaction-Weighted Flow Mix */}
      <div className="glass-panel p-6 rounded-xl border border-border space-y-4">
        <div className="flex items-center justify-between border-b border-border/80 pb-3">
          <h4 className="text-sm font-mono font-bold uppercase tracking-wider text-white flex items-center gap-2">
            <Layers className="w-4 h-4 text-indigo-400" />
            Transaction-Weighted Flow Mix (Count vs Turnover)
          </h4>
          <span className="text-xs font-mono text-slate-400">
            Denominator: {tw.total_transactions_with_counterparty} Txns • {formatINR(tw.total_volume_with_counterparty)}
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-6 font-mono text-xs">
          {/* Verified Internal Flow */}
          <div className="p-4 rounded-xl bg-[#080C14] border border-border space-y-3">
            <div className="flex justify-between">
              <span className="text-sky-300 font-bold">Verified Internal Flow</span>
              <span className="text-slate-400">{tw.internal_txn_count_share}% Count</span>
            </div>
            <div className="w-full bg-slate-800 rounded-full h-2 overflow-hidden">
              <div
                className="bg-sky-400 h-2 rounded-full"
                style={{ width: `${Math.min(100, tw.internal_txn_amount_share)}%` }}
              />
            </div>
            <div className="text-[11px] text-slate-400 flex justify-between">
              <span>Turnover Share:</span>
              <span className="text-white font-bold">{tw.internal_txn_amount_share.toFixed(1)}%</span>
            </div>
          </div>

          {/* Unresolved Flow */}
          <div className="p-4 rounded-xl bg-[#080C14] border border-border space-y-3">
            <div className="flex justify-between">
              <span className="text-amber-300 font-bold">Unresolved Endpoint Flow</span>
              <span className="text-slate-400">{tw.unresolved_txn_count_share}% Count</span>
            </div>
            <div className="w-full bg-slate-800 rounded-full h-2 overflow-hidden">
              <div
                className="bg-amber-400 h-2 rounded-full"
                style={{ width: `${Math.min(100, tw.unresolved_txn_amount_share)}%` }}
              />
            </div>
            <div className="text-[11px] text-slate-400 flex justify-between">
              <span>Turnover Share:</span>
              <span className="text-white font-bold">{tw.unresolved_txn_amount_share.toFixed(1)}%</span>
            </div>
          </div>

          {/* External Endpoint Flow */}
          <div className="p-4 rounded-xl bg-[#080C14] border border-border space-y-3">
            <div className="flex justify-between">
              <span className="text-purple-300 font-bold">Domestic External Flow</span>
              <span className="text-slate-400">{tw.external_txn_count_share}% Count</span>
            </div>
            <div className="w-full bg-slate-800 rounded-full h-2 overflow-hidden">
              <div
                className="bg-purple-400 h-2 rounded-full"
                style={{ width: `${Math.min(100, tw.external_txn_amount_share)}%` }}
              />
            </div>
            <div className="text-[11px] text-slate-400 flex justify-between">
              <span>Turnover Share:</span>
              <span className="text-white font-bold">{tw.external_txn_amount_share.toFixed(1)}%</span>
            </div>
          </div>
        </div>
      </div>

      {/* 4. Field & Temporal Coverage */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Field Coverage */}
        <div className="glass-panel p-5 rounded-xl border border-border space-y-3 font-mono text-xs">
          <h4 className="font-bold text-white uppercase tracking-wider text-xs flex items-center gap-2 border-b border-border/60 pb-2">
            <Database className="w-4 h-4 text-emerald-400" />
            Investigative Field Coverage
          </h4>
          <div className="grid grid-cols-2 gap-2 text-[11px]">
            <div className="flex items-center justify-between p-2 rounded bg-[#080C14] border border-border">
              <span className="text-slate-400">PAN Record:</span>
              <span
                className={
                  fc.pan_available === true
                    ? 'text-emerald-400 font-bold'
                    : fc.pan_available === false
                    ? 'text-amber-400 font-bold'
                    : 'text-slate-400 font-bold'
                }
              >
                {fc.pan_available === true
                  ? 'PRESENT'
                  : fc.pan_available === false
                  ? 'FORM 60 / MISSING'
                  : 'UNRECORDED'}
              </span>
            </div>
            <div className="flex items-center justify-between p-2 rounded bg-[#080C14] border border-border">
              <span className="text-slate-400">Aadhaar Record:</span>
              <span
                className={
                  fc.aadhaar_available === true
                    ? 'text-emerald-400 font-bold'
                    : fc.aadhaar_available === false
                    ? 'text-slate-300'
                    : 'text-slate-400'
                }
              >
                {fc.aadhaar_available === true
                  ? 'VERIFIED'
                  : fc.aadhaar_available === false
                  ? 'NOT DOCUMENTED'
                  : 'UNRECORDED'}
              </span>
            </div>
            <div className="flex items-center justify-between p-2 rounded bg-[#080C14] border border-border">
              <span className="text-slate-400">Mobile Modification:</span>
              <span className={fc.mobile_update_date_available ? 'text-emerald-400 font-bold' : 'text-slate-400'}>
                {fc.mobile_update_date_available ? 'TRACKED' : 'NO RECORD'}
              </span>
            </div>
            <div className="flex items-center justify-between p-2 rounded bg-[#080C14] border border-border">
              <span className="text-slate-400">Counterparty Null Rate:</span>
              <span className="text-emerald-400 font-bold">
                {fc.counterparty_id_null_rate.toFixed(1)}% (0 Nulls)
              </span>
            </div>
          </div>
        </div>

        {/* Temporal Coverage */}
        <div className="glass-panel p-5 rounded-xl border border-border space-y-3 font-mono text-xs">
          <h4 className="font-bold text-white uppercase tracking-wider text-xs flex items-center gap-2 border-b border-border/60 pb-2">
            <Clock className="w-4 h-4 text-sky-400" />
            Dataset Temporal Coverage
          </h4>
          <div className="space-y-2 text-[11px]">
            <div className="flex items-center justify-between p-2 rounded bg-[#080C14] border border-border">
              <span className="text-slate-400">Earliest Observed Posting:</span>
              <span className="text-white font-bold">{tc.earliest_observed_txn || 'None'}</span>
            </div>
            <div className="flex items-center justify-between p-2 rounded bg-[#080C14] border border-border">
              <span className="text-slate-400">Latest Observed Posting:</span>
              <span className="text-white font-bold">{tc.latest_observed_txn || 'None'}</span>
            </div>
            <div className="flex items-center justify-between p-2 rounded bg-[#080C14] border border-border">
              <span className="text-slate-400">Total Observation Span:</span>
              <span className="text-sky-400 font-bold">{tc.observation_span_days} Calendar Days</span>
            </div>
          </div>
        </div>
      </div>

      {/* 5. Statutory Observability Limitation Notice */}
      <div className="p-4 rounded-xl bg-amber-500/10 border border-amber-500/20 text-xs font-mono text-amber-200/90 flex items-start gap-3">
        <AlertTriangle className="w-4 h-4 text-amber-400 flex-shrink-0 mt-0.5" />
        <div className="space-y-1">
          <strong className="text-amber-300 block">Dataset Observability Limitation Policy</strong>
          <p className="leading-relaxed text-[11px]">
            {observability.observability_caveat}
          </p>
        </div>
      </div>
    </div>
  );
};
