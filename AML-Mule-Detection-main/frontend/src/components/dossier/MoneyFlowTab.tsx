import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { GitMerge, AlertTriangle, ShieldAlert, ArrowRight, Network, RefreshCw } from 'lucide-react';
import { apiClient } from '../../api/client';
import { formatINR } from '../../utils/formatters';

interface MoneyFlowTabProps {
  accountId: string;
}

export const MoneyFlowTab: React.FC<MoneyFlowTabProps> = ({ accountId }) => {
  const [hops, setHops] = useState<number>(2);
  const [windowHours, setWindowHours] = useState<number>(72);
  const [minAmount, setMinAmount] = useState<number>(1000);

  const { data: graphData, isLoading: graphLoading } = useQuery({
    queryKey: ['account-graph-intelligence', accountId, hops],
    queryFn: ({ signal }) => apiClient.getAccountGraphIntelligence(accountId, { hops, max_nodes: 80 }, signal),
    enabled: !!accountId,
  });

  const { data: entityData, isLoading: entityLoading } = useQuery({
    queryKey: ['account-entity-resolution', accountId],
    queryFn: ({ signal }) => apiClient.getAccountEntityResolution(accountId, 40, signal),
    enabled: !!accountId,
  });

  const { data: flowData, isLoading: flowLoading, refetch: refetchFlows } = useQuery({
    queryKey: ['account-money-flows', accountId, hops, windowHours, minAmount],
    queryFn: ({ signal }) =>
      apiClient.getAccountMoneyFlows(accountId, { direction: 'both', max_hops: hops, window_hours: windowHours, min_amount: minAmount }, signal),
    enabled: !!accountId,
  });

  const attrBadge = (status: string) => {
    switch (status) {
      case 'OBSERVED_PATH':
        return 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30';
      case 'AMOUNT_COMPATIBLE_PATH':
        return 'bg-sky-500/15 text-sky-300 border-sky-500/30';
      case 'ESTIMATED_FLOW':
        return 'bg-purple-500/15 text-purple-300 border-purple-500/30';
      default:
        return 'bg-amber-500/15 text-amber-300 border-amber-500/30';
    }
  };

  return (
    <div className="space-y-6">
      {/* Controls Bar */}
      <div className="glass-panel p-4 rounded-xl border border-border flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center space-x-2">
          <GitMerge className="w-5 h-5 text-sky-400" />
          <div>
            <h3 className="text-sm font-bold text-white font-mono">Multi-Hop Graph Intelligence & Money Flow Tracing</h3>
            <p className="text-xs text-slate-400">
              DuckDB pre-aggregated edge index (`data/graph_v1/`) + chronological causal flow verification
            </p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-3 text-xs font-mono">
          <label className="flex items-center space-x-1.5 text-slate-300">
            <span>Hops:</span>
            <select
              value={hops}
              onChange={(e) => setHops(Number(e.target.value))}
              className="bg-[#080C14] border border-border rounded px-2 py-1 text-white"
            >
              <option value={1}>1-Hop</option>
              <option value={2}>2-Hop</option>
              <option value={3}>3-Hop</option>
            </select>
          </label>
          <label className="flex items-center space-x-1.5 text-slate-300">
            <span>Window (h):</span>
            <select
              value={windowHours}
              onChange={(e) => setWindowHours(Number(e.target.value))}
              className="bg-[#080C14] border border-border rounded px-2 py-1 text-white"
            >
              <option value={24}>24h</option>
              <option value={72}>72h</option>
              <option value={168}>168h</option>
            </select>
          </label>
          <label className="flex items-center space-x-1.5 text-slate-300">
            <span>Min INR:</span>
            <select
              value={minAmount}
              onChange={(e) => setMinAmount(Number(e.target.value))}
              className="bg-[#080C14] border border-border rounded px-2 py-1 text-white"
            >
              <option value={0}>All (&gt;0)</option>
              <option value={1000}>1,000+</option>
              <option value={10000}>10,000+</option>
              <option value={50000}>50,000+</option>
            </select>
          </label>
          <button
            onClick={() => refetchFlows()}
            className="px-2.5 py-1 rounded bg-surface border border-sky-500/30 text-sky-400 hover:bg-sky-500/10 flex items-center space-x-1"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>Trace</span>
          </button>
        </div>
      </div>

      {/* Graph Metrics Row */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-3 font-mono">
        <div className="glass-panel p-3.5 rounded-xl border border-border">
          <div className="text-[11px] text-slate-400">Subgraph Nodes / Edges</div>
          <div className="text-lg font-bold text-white mt-1">
            {graphLoading ? '...' : `${graphData?.node_count ?? 0} / ${graphData?.edge_count ?? 0}`}
          </div>
        </div>
        <div className="glass-panel p-3.5 rounded-xl border border-border">
          <div className="text-[11px] text-slate-400">PageRank / Communities</div>
          <div className="text-lg font-bold text-sky-400 mt-1">
            {graphLoading ? '...' : `${graphData?.analytics.seed_pagerank.toFixed(4) ?? '0'} / ${graphData?.analytics.community_count ?? 0}`}
          </div>
        </div>
        <div className="glass-panel p-3.5 rounded-xl border border-border">
          <div className="text-[11px] text-slate-400">Detected Cycles (2..5)</div>
          <div className="text-lg font-bold text-amber-400 mt-1">
            {graphLoading ? '...' : graphData?.analytics.detected_cycles.length ?? 0}
          </div>
        </div>
        <div className="glass-panel p-3.5 rounded-xl border border-border">
          <div className="text-[11px] text-slate-400">Shared CPs</div>
          <div className="text-lg font-bold text-purple-400 mt-1">
            {graphLoading ? '...' : graphData?.analytics.shared_counterparties.length ?? 0}
          </div>
        </div>
        <div className="glass-panel p-3.5 rounded-xl border border-border">
          <div className="text-[11px] text-slate-400">Entity Mean Conf / Unres%</div>
          <div className="text-lg font-bold text-emerald-400 mt-1">
            {entityLoading
              ? '...'
              : `${((entityData?.mean_confidence ?? 0) * 100).toFixed(0)}% / ${((entityData?.unresolved_ratio ?? 0) * 100).toFixed(0)}%`}
          </div>
        </div>
      </div>

      {/* Money Flow Reconciliation & Traced Paths */}
      <div className="glass-panel p-5 rounded-xl border border-border space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h4 className="text-sm font-mono font-bold text-white uppercase tracking-wider flex items-center gap-2">
            <Network className="w-4 h-4 text-emerald-400" />
            <span>Traced Chronological Money Flows</span>
          </h4>
          {flowData && (
            <div className="flex flex-wrap gap-3 text-xs font-mono text-slate-300">
              <span>Gross In: <strong className="text-emerald-400">{formatINR(flowData.reconciliation.total_gross_inflow)}</strong></span>
              <span>Gross Out: <strong className="text-rose-400">{formatINR(flowData.reconciliation.total_gross_outflow)}</strong></span>
              <span>Neg Isolated: <strong className="text-amber-300">{flowData.reconciliation.negative_postings_isolated_count}</strong></span>
            </div>
          )}
        </div>

        {flowData && (
          <div className="p-3 rounded-lg bg-amber-500/5 border border-amber-500/20 text-xs text-amber-200/90 flex items-start gap-2">
            <AlertTriangle className="w-4 h-4 text-amber-400 flex-shrink-0 mt-0.5" />
            <span>{flowData.fungibility_disclaimer}</span>
          </div>
        )}

        {flowLoading ? (
          <div className="text-xs font-mono text-slate-400 py-8 text-center">Tracing multi-hop transaction chains...</div>
        ) : !flowData || flowData.paths.length === 0 ? (
          <div className="text-xs font-mono text-slate-400 py-8 text-center">
            No flow paths matched current filters (`index_available={String(flowData?.index_available ?? false)}`).
          </div>
        ) : (
          <div className="space-y-3">
            {flowData.paths.slice(0, 15).map((p) => (
              <div key={p.path_id} className="p-3.5 rounded-lg bg-[#080C14] border border-border/80 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 font-mono text-xs">
                    <span className={`px-2 py-0.5 rounded border text-[11px] font-semibold ${attrBadge(p.attribution_status)}`}>
                      {p.attribution_status}
                    </span>
                    <span className="text-slate-400 uppercase">{p.direction} • {p.hop_count} hop(s) • {p.time_span_hours}h span</span>
                  </div>
                  <div className="font-mono text-xs text-white font-bold">
                    Min Leg: {formatINR(p.path_min_amount)}
                    {p.estimated_flow_share_pct != null && (
                      <span className="text-slate-400 font-normal ml-2">({p.estimated_flow_share_pct}% share)</span>
                    )}
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-1.5 font-mono text-xs text-sky-300">
                  {p.path_nodes.map((node, i) => (
                    <React.Fragment key={`${p.path_id}-${i}`}>
                      <span className="px-2 py-0.5 rounded bg-surface border border-border">{node}</span>
                      {i < p.path_nodes.length - 1 && <ArrowRight className="w-3.5 h-3.5 text-slate-500" />}
                    </React.Fragment>
                  ))}
                </div>
                <div className="text-[11px] text-slate-400 flex flex-wrap justify-between gap-2">
                  <span>{p.fungibility_note}</span>
                  <span className="font-mono text-slate-500">
                    Refs: {p.hops.flatMap((h) => h.supporting_txn_ids).slice(0, 4).join(', ')}
                  </span>
                </div>
                {p.terminal_visibility_gap && (
                  <div className="text-[11px] font-mono text-amber-300 flex items-center gap-1">
                    <ShieldAlert className="w-3.5 h-3.5" />
                    <span>{p.terminal_visibility_gap}</span>
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Counterparty Identity Resolution Table */}
      {entityData && entityData.entities.length > 0 && (
        <div className="glass-panel p-5 rounded-xl border border-border space-y-3">
          <h4 className="text-sm font-mono font-bold text-white uppercase tracking-wider">
            Counterparty Identity Resolution & Shared Signals ({entityData.total_counterparties} counterparties)
          </h4>
          <p className="text-xs text-slate-400">{entityData.entity_merging_policy}</p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="bg-[#080C14] text-slate-400 border-b border-border uppercase">
                <tr>
                  <th className="py-2 px-3">Counterparty</th>
                  <th className="py-2 px-3">Classification</th>
                  <th className="py-2 px-3">Confidence</th>
                  <th className="py-2 px-3">Shared Accounts</th>
                  <th className="py-2 px-3">Gross Volume</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border/60">
                {entityData.entities.slice(0, 12).map((ent) => (
                  <tr key={ent.counterparty_id} className="hover:bg-surface-raised/40">
                    <td className="py-2 px-3 text-white font-semibold">{ent.counterparty_id}</td>
                    <td className="py-2 px-3 text-sky-300">{ent.classification}</td>
                    <td className="py-2 px-3 text-emerald-400">{(ent.confidence * 100).toFixed(0)}%</td>
                    <td className="py-2 px-3 text-slate-300">{ent.shared_internal_accounts_count}</td>
                    <td className="py-2 px-3 text-white">{formatINR(ent.gross_amount)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
