import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  Search,
  Filter,
  ShieldAlert,
  ChevronLeft,
  ChevronRight,
  ArrowRight,
  AlertTriangle,
  RotateCcw,
  Clock,
  Cpu,
  Layers,
  CheckCircle,
  X,
} from 'lucide-react';
import { apiClient } from '../api/client';
import { useTriageStore } from '../stores/triage-store';
import { formatINR, formatRiskScore, getRiskTierBadge } from '../utils/formatters';

export const TriageQueue: React.FC = () => {
  const navigate = useNavigate();

  // Zustand persistent state
  const {
    search,
    riskTier,
    page,
    pageSize,
    setSearch,
    setRiskTier,
    setPage,
    setPageSize,
    resetFilters,
  } = useTriageStore();

  // Local debounced search query state
  const [debouncedSearch, setDebouncedSearch] = useState(search);

  useEffect(() => {
    const handler = setTimeout(() => {
      setDebouncedSearch(search);
    }, 350);
    return () => clearTimeout(handler);
  }, [search]);

  // Query execution with automatic cancellation
  const {
    data,
    isLoading,
    isFetching,
    isError,
    error,
  } = useQuery({
    queryKey: ['accounts', { page, pageSize, riskTier, search: debouncedSearch }],
    queryFn: ({ signal }) =>
      apiClient.getAccounts(
        {
          page,
          page_size: pageSize,
          risk_tier: riskTier,
          search: debouncedSearch,
        },
        signal
      ),
  });

  const accounts = data?.items ?? [];
  const total = data?.total ?? 0;
  const totalPages = data?.total_pages ?? 1;

  const { data: livePolicy } = useQuery({
    queryKey: ['live-policy'],
    queryFn: ({ signal }) => apiClient.getLivePolicy(signal),
  });
  const critCut = Number(livePolicy?.risk_policy?.thresholds?.critical ?? 0.85).toFixed(2);
  const highCut = Number(livePolicy?.risk_policy?.thresholds?.high ?? 0.68).toFixed(2);
  const medCut = Number(livePolicy?.risk_policy?.thresholds?.medium ?? 0.40).toFixed(2);

  const tiers = [
    { label: 'ALL COHORTS', value: 'ALL' },
    { label: `CRITICAL (≥${critCut})`, value: 'CRITICAL' },
    { label: `HIGH (${highCut}-${critCut})`, value: 'HIGH' },
    { label: `MEDIUM (${medCut}-${highCut})`, value: 'MEDIUM' },
    { label: `LOW (<${medCut})`, value: 'LOW' },
  ];

  const handleSearchChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    setSearch(e.target.value);
  };

  const handleClearSearch = () => {
    setSearch('');
  };

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6">
      {/* 1. Header & Context */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-border/80 pb-6">
        <div>
          <div className="flex items-center space-x-3">
            <h1 className="text-2xl font-bold font-mono tracking-wide text-white">
              Account Triage Queue
            </h1>
            <span className="px-2.5 py-0.5 rounded-full text-xs font-mono font-semibold bg-emerald-500/10 text-emerald-400 border border-emerald-500/30">
              Server Paginated
            </span>
          </div>
          <p className="text-sm text-slate-400 mt-1">
            Prioritized investigative queue across 160,153 accounts. Filter by model risk tier or search by account identifier.
          </p>
        </div>

        <div className="flex items-center space-x-3 text-xs font-mono">
          <div className="px-3 py-1.5 rounded-lg bg-surface border border-border text-slate-300 flex items-center gap-2">
            <Cpu className="w-3.5 h-3.5 text-indigo-400" />
            <span>Model: v7_GBDT_Ensemble</span>
          </div>
          <div className="px-3 py-1.5 rounded-lg bg-surface border border-border text-slate-300 flex items-center gap-2">
            <Clock className="w-3.5 h-3.5 text-sky-400" />
            <span>Cutoff: 2025-06-30</span>
          </div>
        </div>
      </div>

      {/* 2. Controls & Filter Bar */}
      <div className="glass-panel p-4 rounded-xl border border-border space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          {/* Search Input */}
          <div className="relative flex-1 max-w-md">
            <Search className="w-4 h-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              placeholder="Filter by Account ID (e.g. ACCT_156)..."
              value={search}
              onChange={handleSearchChange}
              className="w-full pl-10 pr-9 py-2 rounded-lg bg-[#080C14] border border-border text-xs text-white placeholder-slate-500 focus:outline-none focus:border-sky-500 focus:ring-1 focus:ring-sky-500 font-mono"
            />
            {search && (
              <button
                onClick={handleClearSearch}
                className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-400 hover:text-white"
                title="Clear search"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            )}
          </div>

          {/* Risk Tier Filter Pills */}
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-xs font-mono text-slate-400 mr-1 flex items-center gap-1">
              <Filter className="w-3.5 h-3.5" /> Tier:
            </span>
            {tiers.map((tier) => {
              const active = riskTier === tier.value;
              return (
                <button
                  key={tier.value}
                  onClick={() => setRiskTier(tier.value)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-mono font-semibold transition-all border ${
                    active
                      ? 'bg-sky-500/20 text-sky-400 border-sky-500/40 shadow-sm'
                      : 'bg-[#080C14] text-slate-400 border-border hover:text-white hover:border-slate-600'
                  }`}
                >
                  {tier.label}
                </button>
              );
            })}

            {(search || riskTier !== 'ALL') && (
              <button
                onClick={resetFilters}
                className="px-2.5 py-1.5 rounded-lg text-xs font-mono text-slate-400 hover:text-white hover:bg-surface-raised flex items-center gap-1 ml-2 transition-colors"
                title="Reset all filters"
              >
                <RotateCcw className="w-3 h-3" />
                <span>Reset</span>
              </button>
            )}
          </div>
        </div>

        {/* Live Filter Telemetry */}
        <div className="flex items-center justify-between text-xs font-mono text-slate-400 pt-2 border-t border-border/60">
          <div>
            Showing <span className="text-white font-bold">{accounts.length}</span> of{' '}
            <span className="text-white font-bold">{total.toLocaleString()}</span> matching accounts
            {isFetching && (
              <span className="text-sky-400 ml-2 inline-flex items-center gap-1 animate-pulse">
                • Refreshing...
              </span>
            )}
          </div>
          <div>
            Page <span className="text-white font-bold">{page}</span> of{' '}
            <span className="text-white font-bold">{totalPages}</span>
          </div>
        </div>
      </div>

      {/* 3. Triage Data Grid */}
      <div className="glass-panel rounded-xl overflow-hidden border border-border shadow-xl">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead className="bg-[#080C14] text-slate-400 uppercase tracking-wider border-b border-border">
              <tr>
                <th className="py-3 px-4 font-semibold">Account Identifier</th>
                <th className="py-3 px-4 font-semibold">Risk Score</th>
                <th className="py-3 px-4 font-semibold">Assigned Tier</th>
                <th className="py-3 px-4 font-semibold">Account Status</th>
                <th className="py-3 px-4 font-semibold">Scheme Code</th>
                <th className="py-3 px-4 font-semibold">Avg Balance</th>
                <th className="py-3 px-4 font-semibold">Leading Typology</th>
                <th className="py-3 px-4 font-semibold text-right">Investigation</th>
              </tr>
            </thead>

            <tbody className="divide-y divide-border/60">
              {isLoading ? (
                <tr>
                  <td colSpan={8} className="py-12 text-center text-slate-400">
                    <div className="inline-block animate-spin rounded-full h-6 w-6 border-2 border-sky-400 border-t-transparent mr-2" />
                    Querying serving analytical store...
                  </td>
                </tr>
              ) : isError ? (
                <tr>
                  <td colSpan={8} className="py-12 text-center text-red-400">
                    Error loading accounts from backend: {(error as any)?.message || 'Service unavailable'}
                  </td>
                </tr>
              ) : accounts.length === 0 ? (
                <tr>
                  <td colSpan={8} className="py-12 text-center text-slate-400">
                    No accounts found matching search or risk tier criteria.
                  </td>
                </tr>
              ) : (
                accounts.map((acc) => {
                  const badge = getRiskTierBadge(acc.risk_tier as any);
                  return (
                    <tr
                      key={acc.account_id}
                      onClick={() => navigate(`/accounts/${acc.account_id}`)}
                      className="hover:bg-surface-raised/50 cursor-pointer transition-colors"
                    >
                      <td className="py-3.5 px-4 font-bold text-sky-400">
                        {acc.account_id}
                      </td>
                      <td className="py-3.5 px-4 font-bold text-white text-sm">
                        {formatRiskScore(acc.risk_score)}
                      </td>
                      <td className="py-3.5 px-4">
                        <span
                          className={`px-2 py-0.5 rounded text-[10px] font-bold border ${badge.bg} ${badge.text} ${badge.border}`}
                        >
                          {acc.risk_tier}
                        </span>
                      </td>
                      <td className="py-3.5 px-4">
                        <span
                          className={`uppercase text-[11px] font-semibold ${
                            acc.account_status === 'frozen' ? 'text-red-400' : 'text-slate-300'
                          }`}
                        >
                          {acc.account_status}
                        </span>
                      </td>
                      <td className="py-3.5 px-4 text-slate-300">
                        {acc.scheme_code || 'REGULAR'}
                      </td>
                      <td className="py-3.5 px-4 font-medium text-slate-300">
                        {formatINR(acc.avg_balance)}
                      </td>
                      <td className="py-3.5 px-4 text-amber-300/90 font-medium">
                        {acc.top_indicator || 'Structuring Pattern'}
                      </td>
                      <td className="py-3.5 px-4 text-right">
                        <span className="text-sky-400 hover:text-sky-300 inline-flex items-center gap-1 font-semibold group">
                          Open Dossier{' '}
                          <ArrowRight className="w-3.5 h-3.5 group-hover:translate-x-0.5 transition-transform" />
                        </span>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>

        {/* 4. Accessible Server-Side Pagination Bar */}
        <div className="px-5 py-3.5 bg-[#080C14] border-t border-border flex flex-col sm:flex-row items-center justify-between gap-4 text-xs font-mono">
          <div className="flex items-center space-x-2">
            <span className="text-slate-400">Rows per page:</span>
            <select
              value={pageSize}
              onChange={(e) => setPageSize(Number(e.target.value))}
              className="bg-[#0F172A] border border-border text-white rounded px-2 py-1 text-xs focus:outline-none focus:border-sky-500"
            >
              <option value={10}>10</option>
              <option value={25}>25</option>
              <option value={50}>50</option>
              <option value={100}>100</option>
            </select>
          </div>

          <div className="flex items-center space-x-2">
            <button
              onClick={() => setPage(Math.max(1, page - 1))}
              disabled={page <= 1 || isLoading}
              className="p-1.5 rounded bg-surface border border-border text-slate-300 hover:text-white disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
              aria-label="Previous page"
            >
              <ChevronLeft className="w-4 h-4" />
            </button>

            <span className="text-slate-300 px-2">
              Page <span className="font-bold text-white">{page}</span> of{' '}
              <span className="font-bold text-white">{totalPages}</span>
            </span>

            <button
              onClick={() => setPage(Math.min(totalPages, page + 1))}
              disabled={page >= totalPages || isLoading}
              className="p-1.5 rounded bg-surface border border-border text-slate-300 hover:text-white disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
              aria-label="Next page"
            >
              <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
