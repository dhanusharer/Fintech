import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  Activity,
  ArrowRight,
  ArrowUpRight,
  Briefcase,
  Cpu,
  FileSearch,
  GitBranch,
  Layers,
  Network,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Users,
} from 'lucide-react';
import { operationsApi } from '../services/operationsApi';
import { useWorkspaceStore } from '../stores/workspace-store';
import {
  formatCompactNumber,
  formatINR,
  formatObservedTimestamp,
  getStatusBadgeClasses,
} from '../utils/confidentiality';
import { PanelSkeleton } from '../components/common/ErrorBoundary';

export const OverviewPage: React.FC = () => {
  const navigate = useNavigate();
  const { activeAccountId, setActiveAccountId, selectedStateFilter, setSelectedStateFilter } = useWorkspaceStore();
  const [statusFilter, setStatusFilter] = useState<string>('ALL');

  const { data, isLoading, isFetching, refetch } = useQuery({
    queryKey: ['operations-overview', selectedStateFilter, statusFilter],
    queryFn: ({ signal }) =>
      operationsApi.getOverview(
        {
          ...(selectedStateFilter !== 'ALL' ? { state_filter: selectedStateFilter } : {}),
          ...(statusFilter !== 'ALL' ? { status_filter: statusFilter } : {}),
        },
        signal
      ),
    staleTime: 45000,
  });

  const handleOpenAccount = (acctId: string, dest: 'dossier' | 'graph' | 'flow') => {
    setActiveAccountId(acctId);
    if (dest === 'graph') navigate(`/graph/${acctId}`);
    else if (dest === 'flow') navigate(`/money-flow/${acctId}`);
    else navigate(`/accounts/${acctId}`);
  };

  if (isLoading || !data) {
    return (
      <div className="w-full space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3.5">
          {Array.from({ length: 4 }).map((_, i) => (
            <PanelSkeleton key={i} rows={2} />
          ))}
        </div>
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          <PanelSkeleton rows={5} />
          <PanelSkeleton rows={5} />
        </div>
      </div>
    );
  }

  const kpis = data.kpis;
  const flagSummary = data.flagging_summary;
  const modelArch = data.model_architecture;
  const topFocusId = data.priority_review_accounts[0]?.account_id || activeAccountId;

  return (
    <div className="w-full space-y-5">
      {/* Compact Operational Header Bar */}
      <div className="mulex-card p-5 bg-white flex flex-col xl:flex-row xl:items-center xl:justify-between gap-4">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <span className="font-mono text-[11px] uppercase tracking-[0.06em] text-[#ff3d00]">
              Financial Crime Operations
            </span>
            <span className="text-[#e3e6ed]">•</span>
            <span className="font-mono text-[11px] text-[#60646c]">
              Cutoff {data.dataset_provenance.observation_cutoff_utc?.slice(0, 10)} • Index{' '}
              {data.dataset_provenance.graph_index_version}
            </span>
          </div>
          <h1 className="text-[28px] leading-[1.1] heading-tight">
            Investigation Command Overview
          </h1>
          <p className="text-[13.5px] text-[#60646c] max-w-3xl">
            Live account relationships, directional payment flows, and human-in-the-loop review workflows across{' '}
            <span className="font-medium text-[#15191e]">
              {data.dataset_provenance.connected_branches.toLocaleString()} branches
            </span>{' '}
            and{' '}
            <span className="font-medium text-[#15191e]">
              {data.dataset_provenance.connected_states} regions
            </span>
            . Accounts surfaced below represent model-generated suspicion requiring human investigator verification.
          </p>
        </div>

        {/* Operational Filters & Primary Actions */}
        <div className="flex flex-wrap items-center gap-2">
          <select
            value={selectedStateFilter}
            onChange={(e) => setSelectedStateFilter(e.target.value)}
            aria-label="Filter by branch state"
            className="h-[38px] px-3 rounded-[10px] bg-white border border-[#e3e6ed] text-[13px] text-[#15191e] focus:outline-none focus:border-[#ff3d00]"
          >
            <option value="ALL">All Regions</option>
            {data.branch_states.map((st) => (
              <option key={st} value={st}>
                {st}
              </option>
            ))}
          </select>

          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            aria-label="Filter by review status"
            className="h-[38px] px-3 rounded-[10px] bg-white border border-[#e3e6ed] text-[13px] text-[#15191e] focus:outline-none focus:border-[#ff3d00]"
          >
            <option value="ALL">All Review Statuses</option>
            <option value="Investigation required">Investigation required</option>
            <option value="Flagged for review">Flagged for review</option>
            <option value="Evidence identified">Evidence identified</option>
            <option value="Routine monitoring">Routine monitoring</option>
          </select>

          <button
            type="button"
            onClick={() => refetch()}
            className="mulex-btn-secondary h-[38px] px-3 text-[13px]"
            title="Refresh operational overview"
          >
            <RefreshCw className={`w-4 h-4 ${isFetching ? 'animate-spin text-[#ff3d00]' : ''}`} />
            <span>Refresh</span>
          </button>

          <Link
            to={`/graph/${topFocusId}`}
            onClick={() => setActiveAccountId(topFocusId)}
            className="mulex-btn-primary h-[38px] px-4 text-[13px]"
          >
            <Network className="w-4 h-4" />
            <span>Open Graph Workspace</span>
          </Link>
        </div>
      </div>

      {/* Data-Backed KPI Proof Row (6 Crisp Cards — Exact Combined Scale, ZERO ML Scores) */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6 gap-3.5">
        <div className="mulex-card p-4 space-y-1.5">
          <div className="flex items-center justify-between text-[#60646c]">
            <span className="text-[12.5px] font-medium">Accounts Analysed</span>
            <Users className="w-4 h-4 text-[#6f737b]" />
          </div>
          <div className="text-[28px] leading-none font-medium tracking-[-0.03em] text-[#15191e]">
            {formatCompactNumber(kpis.combined_accounts_analysed ?? kpis.accounts_analysed)}
          </div>
          <div className="text-[11px] text-[#60646c] leading-snug">
            <span className="font-mono text-[#15191e]">{(kpis.combined_accounts_analysed ?? kpis.accounts_analysed).toLocaleString()}</span> total •{' '}
            {formatCompactNumber(kpis.fih26_d1_accounts)} FIH26 + {kpis.nfpc_workbench_accounts?.toLocaleString()} live
          </div>
        </div>

        <div className="mulex-card p-4 space-y-1.5">
          <div className="flex items-center justify-between text-[#60646c]">
            <span className="text-[12.5px] font-medium">Transactions Processed</span>
            <Activity className="w-4 h-4 text-[#6f737b]" />
          </div>
          <div className="text-[28px] leading-none font-medium tracking-[-0.03em] text-[#15191e]">
            {formatCompactNumber(kpis.combined_transactions_processed ?? kpis.transactions_processed)}
          </div>
          <div className="text-[11px] text-[#60646c] leading-snug">
            {formatCompactNumber(kpis.fih26_d1_transactions)} FIH26 (5 banks) + {formatCompactNumber(kpis.nfpc_transactions_scanned)} NFPC
          </div>
        </div>

        <div className="mulex-card p-4 space-y-1.5 border-[#ff3d00]/25">
          <div className="flex items-center justify-between text-[#60646c]">
            <span className="text-[12.5px] font-medium">Flagged for Review</span>
            <ShieldAlert className="w-4 h-4 text-[#ff3d00]" />
          </div>
          <div className="text-[28px] leading-none font-medium tracking-[-0.03em] text-[#ff3d00]">
            {(kpis.combined_flagged_for_review ?? kpis.accounts_flagged_for_review).toLocaleString()}
          </div>
          <div className="text-[11px] text-[#60646c] leading-snug">
            {(kpis.fih26_d1_priority_flagged ?? 0).toLocaleString()} FIH26 priority + {kpis.accounts_flagged_for_review.toLocaleString()} workbench
          </div>
        </div>

        <div className="mulex-card p-4 space-y-1.5">
          <div className="flex items-center justify-between text-[#60646c]">
            <span className="text-[12.5px] font-medium">Active Investigations</span>
            <Briefcase className="w-4 h-4 text-[#6f737b]" />
          </div>
          <div className="text-[28px] leading-none font-medium tracking-[-0.03em] text-[#15191e]">
            {kpis.active_investigations.toLocaleString()}
          </div>
          <div className="text-[11px] text-[#60646c] leading-snug">
            {kpis.total_cases} persisted case(s) • {flagSummary?.human_confirmed_count ?? 0} confirmed
          </div>
        </div>

        <div className="mulex-card p-4 space-y-1.5">
          <div className="flex items-center justify-between text-[#60646c]">
            <span className="text-[12.5px] font-medium">Network Relationships</span>
            <Network className="w-4 h-4 text-[#6f737b]" />
          </div>
          <div className="text-[28px] leading-none font-medium tracking-[-0.03em] text-[#15191e]">
            {formatCompactNumber(kpis.connected_relationships)}
          </div>
          <div className="text-[11px] text-[#60646c] leading-snug">
            {kpis.distinct_counterparties.toLocaleString()} counterparties • {data.dataset_provenance.connected_branches.toLocaleString()} branches
          </div>
        </div>

        <div className="mulex-card p-4 space-y-1.5">
          <div className="flex items-center justify-between text-[#60646c]">
            <span className="text-[12.5px] font-medium">Models & Patterns</span>
            <Cpu className="w-4 h-4 text-[#ff3d00]" />
          </div>
          <div className="text-[28px] leading-none font-medium tracking-[-0.03em] text-[#15191e]">
            {modelArch?.total_models_in_stack ?? 11} / {modelArch?.total_patterns_count ?? 15}
          </div>
          <div className="text-[11px] text-[#60646c] leading-snug">
            11 stacked models • 15 behavioral & graph patterns
          </div>
        </div>
      </div>

      {/* Flagging & Operational Triage Breakdown Banner */}
      {flagSummary && (
        <section className="mulex-card p-5 bg-white space-y-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="font-mono text-[10.5px] uppercase tracking-[0.06em] text-[#ff3d00]">
                Operational Flagging & Triage Governance
              </div>
              <h2 className="text-[17px] heading-tight mt-0.5">
                How Accounts Are Flagged for Human Investigation
              </h2>
            </div>
            <div className="flex flex-wrap items-center gap-2 font-mono text-[10.5px]">
              <span className="px-2.5 py-1 rounded-[7px] bg-[#fff3ef] border border-[#ff3d00]/20 text-[#d93400]">
                Model-generated suspicion ≠ Confirmed mule
              </span>
              <span className="px-2.5 py-1 rounded-[7px] bg-emerald-50 border border-emerald-200 text-emerald-800">
                D5 Lite ({flagSummary.d5_lite_verified_subset_accounts.toLocaleString()} accts) 100% deduplicated
              </span>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
            {[
              {
                label: 'FIH26 Priority Queue',
                val: flagSummary.fih26_multibank_priority_tier,
                sub: '5-bank multi-modal tier',
                accent: true,
              },
              {
                label: 'Investigation Required',
                val: flagSummary.workbench_investigation_required,
                sub: 'Interactive workbench urgent',
                accent: true,
              },
              {
                label: 'Flagged for Review',
                val: flagSummary.workbench_flagged_for_review,
                sub: 'Secondary review queue',
                accent: false,
              },
              {
                label: 'Evidence Identified',
                val: flagSummary.workbench_evidence_identified,
                sub: 'Behavioral signal detected',
                accent: false,
              },
              {
                label: 'Supervisor Review',
                val: flagSummary.supervisor_review_count,
                sub: 'Escalated human cases',
                accent: false,
              },
              {
                label: 'Confirmed / Cleared',
                val: `${flagSummary.human_confirmed_count} / ${flagSummary.human_cleared_count}`,
                sub: 'Human-verified outcomes',
                accent: false,
              },
            ].map((item) => (
              <div
                key={item.label}
                className={`p-3 rounded-[10px] border ${
                  item.accent ? 'bg-[#fff3ef]/60 border-[#ff3d00]/25' : 'bg-[#f3f3f7] border-[#e3e6ed]'
                }`}
              >
                <div className="text-[11px] text-[#60646c] font-medium truncate">{item.label}</div>
                <div
                  className={`font-mono text-[18px] font-bold mt-0.5 ${
                    item.accent ? 'text-[#ff3d00]' : 'text-[#15191e]'
                  }`}
                >
                  {typeof item.val === 'number' ? item.val.toLocaleString() : item.val}
                </div>
                <div className="text-[10.5px] text-[#6f737b] truncate">{item.sub}</div>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Detection Architecture Showcase: Models, Features & Patterns Separately (ZERO Scores) */}
      {modelArch && (
        <section className="mulex-card p-5 bg-white space-y-4">
          <div className="flex flex-wrap items-start justify-between gap-3 pb-3 border-b border-[#e3e6ed]">
            <div>
              <div className="font-mono text-[10.5px] uppercase tracking-[0.06em] text-[#ff3d00]">
                MULE-X Detection Architecture Overview
              </div>
              <h2 className="text-[19px] heading-tight mt-0.5">
                Integrated Models, Engineered Feature Suites & Detection Patterns
              </h2>
              <p className="text-[12.5px] text-[#60646c] mt-0.5">
                {modelArch.validation_scheme} • {modelArch.d5_deduplication_guard}
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="px-2.5 py-1 rounded-[8px] bg-[#15191e] text-[#fcfcfd] font-mono text-[11px]">
                {modelArch.total_models_in_stack} Models ({modelArch.model_families_count} Families)
              </span>
              <span className="px-2.5 py-1 rounded-[8px] bg-[#f3f3f7] border border-[#e3e6ed] text-[#15191e] font-mono text-[11px]">
                128 / 293 / 331 / 693 Features
              </span>
              <span className="px-2.5 py-1 rounded-[8px] bg-[#fff3ef] border border-[#ff3d00]/25 text-[#d93400] font-mono text-[11px]">
                {modelArch.total_patterns_count} Verifiable Patterns
              </span>
              <Link
                to="/model-intelligence"
                className="inline-flex items-center gap-1.5 px-3 py-1 rounded-[8px] bg-[#ff3d00] text-white font-medium text-[11.5px] hover:bg-[#e63700] transition-colors"
              >
                <span>Model Intelligence & Graphs</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </Link>
            </div>
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
            {/* Column 1: Models Used Separately */}
            <div className="p-4 rounded-[12px] bg-[#fcfcfd] border border-[#e3e6ed] space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-[14.5px] font-medium text-[#15191e] flex items-center gap-2">
                  <Cpu className="w-4 h-4 text-[#ff3d00]" />
                  <span>Models Used ({modelArch.total_models_in_stack} Stacked)</span>
                </h3>
                <span className="font-mono text-[10px] uppercase text-[#6f737b]">Zero-Leakage Ensemble</span>
              </div>
              <div className="space-y-2">
                {modelArch.models.map((m) => (
                  <div key={m.family} className="p-3 rounded-[9px] bg-white border border-[#e3e6ed] space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[13px] font-medium text-[#15191e]">{m.family}</span>
                      <span className="font-mono text-[10.5px] px-2 py-0.5 rounded bg-[#f3f3f7] border border-[#e3e6ed] text-[#ff3d00]">
                        ×{m.count}
                      </span>
                    </div>
                    <p className="text-[11.5px] text-[#60646c] leading-snug">{m.role}</p>
                    <div className="flex flex-wrap items-center justify-between gap-1 pt-0.5 font-mono text-[10px] text-[#6f737b]">
                      <span className="truncate">{m.members.join(', ')}</span>
                      <span className="text-[#15191e] flex-shrink-0">{m.feature_scope}</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Column 2: Engineered Features Integrated Separately */}
            <div className="p-4 rounded-[12px] bg-[#fcfcfd] border border-[#e3e6ed] space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-[14.5px] font-medium text-[#15191e] flex items-center gap-2">
                  <Layers className="w-4 h-4 text-[#ff3d00]" />
                  <span>Features Integrated (4 Suites)</span>
                </h3>
                <span className="font-mono text-[10px] uppercase text-[#6f737b]">Multi-Resolution</span>
              </div>
              <div className="space-y-2.5">
                {modelArch.feature_tiers.map((ft) => (
                  <div key={ft.tier} className="p-3 rounded-[9px] bg-white border border-[#e3e6ed] space-y-1">
                    <div className="flex items-baseline justify-between gap-2">
                      <span className="text-[13px] font-medium text-[#15191e]">{ft.tier}</span>
                      <span className="font-mono text-[16px] font-bold text-[#ff3d00] flex-shrink-0">
                        {ft.count}
                      </span>
                    </div>
                    <div className="font-mono text-[10.5px] text-[#6f737b]">{ft.scope}</div>
                    <p className="text-[11.5px] text-[#60646c] leading-snug">{ft.highlights}</p>
                  </div>
                ))}
              </div>
            </div>

            {/* Column 3: Verifiable Patterns Integrated Separately */}
            <div className="p-4 rounded-[12px] bg-[#fcfcfd] border border-[#e3e6ed] space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-[14.5px] font-medium text-[#15191e] flex items-center gap-2">
                  <Sparkles className="w-4 h-4 text-[#ff3d00]" />
                  <span>Patterns Integrated ({modelArch.total_patterns_count} Total)</span>
                </h3>
                <span className="font-mono text-[10px] uppercase text-[#6f737b]">3 Explainable Engines</span>
              </div>
              <div className="space-y-2.5">
                {modelArch.pattern_groups.map((pg) => (
                  <div key={pg.engine} className="p-3 rounded-[9px] bg-white border border-[#e3e6ed] space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[12.5px] font-medium text-[#15191e] flex items-center gap-1.5">
                        <ShieldCheck className="w-3.5 h-3.5 text-[#ff3d00]" />
                        {pg.engine}
                      </span>
                      <span className="font-mono text-[11px] font-bold px-2 py-0.5 rounded bg-[#fff3ef] text-[#d93400]">
                        {pg.count} patterns
                      </span>
                    </div>
                    <ul className="space-y-1 text-[11.5px] text-[#60646c]">
                      {pg.patterns.map((pt) => (
                        <li key={pt} className="flex items-start gap-1.5 leading-snug">
                          <span className="text-[#ff3d00] mt-0.5">•</span>
                          <span>{pt}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Main 2x2 Operational Intelligence Grid */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {/* C. TRANSACTION ACTIVITY: Temporal & Channel Distribution (7 cols) */}
        <section className="xl:col-span-7 mulex-card p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-[17px] heading-tight">Transaction Activity & Payment Channels</h2>
              <p className="text-[12.5px] text-[#60646c]">
                Observed debit ({formatCompactNumber(data.debit_credit_summary.debit_txns)}) vs credit (
                {formatCompactNumber(data.debit_credit_summary.credit_txns)}) volume across payment rails
              </p>
            </div>
            <Link
              to="/transactions"
              className="text-[13px] text-[#ff3d00] hover:text-[#ff5900] inline-flex items-center gap-1 font-medium"
            >
              <span>Explore transactions</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {/* Monthly Temporal Trend */}
            <div className="p-3.5 rounded-[10px] bg-[#fcfcfd] border border-[#e3e6ed]">
              <div className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#6f737b] mb-2">
                Temporal Credit / Debit Activity
              </div>
              <div className="h-[210px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={data.monthly_activity} margin={{ top: 8, right: 12, left: 6, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e3e6ed" />
                    <XAxis dataKey="period" tick={{ fontSize: 10, fill: '#60646c' }} />
                    <YAxis width={54} tick={{ fontSize: 10, fill: '#60646c' }} tickFormatter={(v) => formatCompactNumber(v)} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#ffffff',
                        borderColor: '#e3e6ed',
                        borderRadius: '10px',
                        fontSize: '12px',
                      }}
                    />
                    <Area
                      type="monotone"
                      dataKey="credit_txns"
                      name="Credit Txns"
                      stroke="#15191e"
                      fill="#15191e"
                      fillOpacity={0.08}
                      strokeWidth={1.8}
                    />
                    <Area
                      type="monotone"
                      dataKey="debit_txns"
                      name="Debit Txns"
                      stroke="#ff3d00"
                      fill="#ff3d00"
                      fillOpacity={0.12}
                      strokeWidth={1.8}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Channel Volume Bar Chart */}
            <div className="p-3.5 rounded-[10px] bg-[#fcfcfd] border border-[#e3e6ed]">
              <div className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#6f737b] mb-2">
                Top Payment Channels by Recorded Volume
              </div>
              <div className="h-[210px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={data.channel_distribution.slice(0, 7)}
                    layout="vertical"
                    margin={{ top: 4, right: 12, left: 4, bottom: 0 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e3e6ed" horizontal={false} />
                    <XAxis type="number" tick={{ fontSize: 10, fill: '#60646c' }} tickFormatter={(v) => formatCompactNumber(v)} />
                    <YAxis type="category" dataKey="channel" width={54} tick={{ fontSize: 10.5, fill: '#15191e', fontFamily: 'Space Mono' }} />
                    <Tooltip
                      formatter={(val: any) => formatINR(Number(val))}
                      contentStyle={{
                        backgroundColor: '#ffffff',
                        borderColor: '#e3e6ed',
                        borderRadius: '10px',
                        fontSize: '12px',
                      }}
                    />
                    <Bar dataKey="total_volume" name="Volume (INR)" fill="#15191e" radius={[0, 6, 6, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </section>

        {/* B & D. ACCOUNT RELATIONSHIP SUMMARY + INVESTIGATION WORKFLOW (5 cols) */}
        <section className="xl:col-span-5 mulex-card p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-[17px] heading-tight">Network Relationships & Workflow</h2>
              <p className="text-[12.5px] text-[#60646c]">Connected counterparty topology and human review stages</p>
            </div>
            <Link
              to="/cases"
              className="text-[13px] text-[#ff3d00] hover:text-[#ff5900] inline-flex items-center gap-1 font-medium"
            >
              <span>Case queue</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>

          {/* Connected Entity Breakdown */}
          <div className="space-y-2">
            <div className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#6f737b]">
              Account Relationship Distribution (Graph Index)
            </div>
            <div className="grid grid-cols-2 gap-2">
              {data.relationship_summary.map((rel) => (
                <div key={rel.category} className="p-3 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed]">
                  <div className="text-[11.5px] text-[#60646c] truncate">{rel.category}</div>
                  <div className="flex items-baseline justify-between mt-1">
                    <span className="font-mono text-[15px] font-bold text-[#15191e]">
                      {rel.entities.toLocaleString()}
                    </span>
                    <span className="font-mono text-[10.5px] text-[#6f737b]">
                      {formatCompactNumber(rel.relationships)} edges
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Investigation Workflow Stages */}
          <div className="space-y-2 pt-2 border-t border-[#e3e6ed]">
            <div className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#6f737b]">
              Human-in-the-Loop Case Stages
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
              {data.workflow_breakdown.slice(0, 6).map((wf) => (
                <div key={wf.stage} className="p-2.5 rounded-[9px] bg-white border border-[#e3e6ed]">
                  <div className="text-[11px] text-[#60646c] truncate">{wf.stage}</div>
                  <div className="font-mono text-[16px] font-bold text-[#15191e] mt-0.5">{wf.count}</div>
                </div>
              ))}
            </div>
          </div>
        </section>
      </div>

      {/* Bottom Row: Priority Review Accounts + Recent Investigator Activity */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {/* Priority Accounts Flagged for Investigation (8 cols) */}
        <section className="xl:col-span-8 mulex-card overflow-hidden">
          <div className="px-5 py-4 border-b border-[#e3e6ed] flex flex-wrap items-center justify-between gap-2 bg-white">
            <div>
              <h2 className="text-[17px] heading-tight">Accounts Surfaced for Investigation</h2>
              <p className="text-[12.5px] text-[#60646c]">
                Model-generated suspicion queue awaiting human examination — click any account to inspect evidence and network links
              </p>
            </div>
            <Link
              to="/accounts"
              className="text-[13px] text-[#ff3d00] hover:text-[#ff5900] inline-flex items-center gap-1 font-medium"
            >
              <span>View all accounts</span>
              <ArrowUpRight className="w-4 h-4" />
            </Link>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead className="bg-[#f3f3f7] border-b border-[#e3e6ed] font-mono text-[10px] uppercase text-[#60646c]">
                <tr>
                  <th className="py-2.5 px-3">Account & Branch</th>
                  <th className="py-2.5 px-2.5">Review Status</th>
                  <th className="py-2.5 px-2.5">Observed Indicator</th>
                  <th className="py-2.5 px-2.5 text-right">Avg Balance</th>
                  <th className="py-2.5 px-3 text-right">Investigate</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#e3e6ed] text-[12px] bg-white">
                {data.priority_review_accounts.slice(0, 10).map((acct) => (
                  <tr key={acct.account_id} className="hover:bg-[#f3f3f7]/70 transition-colors">
                    <td className="py-2 px-3 whitespace-nowrap">
                      <button
                        type="button"
                        onClick={() => handleOpenAccount(acct.account_id, 'dossier')}
                        className="mono-id font-bold text-[#15191e] hover:text-[#ff3d00] block leading-tight"
                      >
                        {acct.account_id}
                      </button>
                      <div className="text-[10.5px] text-[#6f737b] truncate max-w-[145px]">
                        <span>{acct.branch_state}</span>
                        {acct.branch_code && (
                          <span className="font-mono ml-1">#{acct.branch_code}</span>
                        )}
                      </div>
                    </td>
                    <td className="py-2 px-2.5 whitespace-nowrap">
                      <span
                        className={`inline-flex items-center px-2 py-0.5 rounded-[7px] text-[11px] font-medium ${getStatusBadgeClasses(
                          acct.operational_status
                        )}`}
                      >
                        {acct.operational_status}
                      </span>
                    </td>
                    <td className="py-2 px-2 text-[#60646c] max-w-[140px] truncate">{acct.top_indicator}</td>
                    <td className="py-2 px-2 font-mono text-[11px] text-right text-[#15191e] whitespace-nowrap">
                      {formatINR(acct.avg_balance)}
                    </td>
                    <td className="py-2 px-2.5 text-right whitespace-nowrap">
                      <div className="inline-flex items-center gap-1">
                        <button
                          type="button"
                          onClick={() => handleOpenAccount(acct.account_id, 'graph')}
                          className="px-2 py-1 rounded-[7px] bg-[#000710] text-white text-[11px] font-medium hover:bg-[#ff3d00] transition-colors inline-flex items-center gap-1"
                        >
                          <Network className="w-3 h-3" />
                          <span>Graph</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => handleOpenAccount(acct.account_id, 'flow')}
                          className="px-2 py-1 rounded-[7px] bg-white border border-[#e3e6ed] text-[#15191e] text-[11px] font-medium hover:border-[#ff3d00] hover:text-[#ff3d00] transition-colors inline-flex items-center gap-1"
                        >
                          <GitBranch className="w-3 h-3" />
                          <span>Flow</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => handleOpenAccount(acct.account_id, 'dossier')}
                          className="px-2 py-1 rounded-[7px] bg-white border border-[#e3e6ed] text-[#60646c] text-[11px] hover:text-[#15191e]"
                        >
                          Dossier
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Recent Cases & Investigator Activity Feed (4 cols) */}
        <section className="xl:col-span-4 mulex-card p-5 flex flex-col space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-[17px] heading-tight">Investigation Activity</h2>
              <p className="text-[12.5px] text-[#60646c]">Recent persistent cases and recorded audit events</p>
            </div>
            <Link to="/investigations" className="text-[12.5px] text-[#ff3d00] font-medium hover:text-[#ff5900]">
              Open queue
            </Link>
          </div>

          {data.recent_cases.length === 0 ? (
            <div className="p-4 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed] text-[12.5px] text-[#60646c] space-y-2">
              <div className="font-medium text-[#15191e] flex items-center gap-1.5">
                <FileSearch className="w-4 h-4 text-[#ff3d00]" />
                <span>No open investigation cases yet</span>
              </div>
              <p>
                Select any flagged account to review its graph and evidence dossier, then open an audited case in the
                human-in-the-loop workflow.
              </p>
            </div>
          ) : (
            <div className="space-y-2">
              {data.recent_cases.slice(0, 4).map((c) => (
                <Link
                  key={c.case_id}
                  to={`/cases/${c.case_id}`}
                  className="block p-3 rounded-[10px] border border-[#e3e6ed] hover:border-[#ff3d00]/40 hover:bg-[#fcfcfd] transition-colors space-y-1"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="mono-id font-bold text-[#15191e]">{c.account_id}</span>
                    <span className={`px-2 py-0.5 rounded-[6px] text-[11px] font-medium ${getStatusBadgeClasses(c.workflow_status)}`}>
                      {c.workflow_status}
                    </span>
                  </div>
                  <div className="text-[12px] text-[#60646c] truncate">{c.summary}</div>
                  <div className="font-mono text-[10.5px] text-[#6f737b]">
                    {c.case_id} • {c.updated_at ? formatObservedTimestamp(c.updated_at) : 'Recently updated'}
                  </div>
                </Link>
              ))}
            </div>
          )}

          {/* Recent Audit Trail */}
          <div className="pt-2 border-t border-[#e3e6ed] space-y-2 flex-1">
            <div className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#6f737b]">
              Recorded System Audit Trail
            </div>
            {data.recent_activity.length === 0 ? (
              <div className="text-[12px] text-[#60646c]">No audit events recorded yet.</div>
            ) : (
              <div className="space-y-1.5 max-h-[210px] overflow-y-auto">
                {data.recent_activity.slice(0, 8).map((ev) => (
                  <div
                    key={ev.event_id}
                    className="px-2.5 py-2 rounded-[8px] bg-[#f3f3f7]/75 border border-[#e3e6ed] flex items-start justify-between gap-2 text-[11.5px]"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="font-mono text-[10.5px] font-bold text-[#15191e] truncate">{ev.action}</div>
                      <div className="font-mono text-[10.5px] text-[#60646c] truncate">{ev.resource_id}</div>
                    </div>
                    <span className="font-mono text-[9.5px] text-[#6f737b] flex-shrink-0 pt-0.5">{ev.actor_role}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
};
