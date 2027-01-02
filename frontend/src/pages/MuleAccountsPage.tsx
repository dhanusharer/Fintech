import React, { useEffect, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  ChevronLeft,
  ChevronRight,
  Clock,
  FileSearch,
  GitBranch,
  Network,
  Search,
  Users,
} from 'lucide-react';
import { operationsApi } from '../services/operationsApi';
import { useWorkspaceStore } from '../stores/workspace-store';
import {
  formatINR,
  getStatusBadgeClasses,
  mapTierToOperationalStatus,
} from '../utils/confidentiality';
import { EmptyWorkspaceState, PanelSkeleton } from '../components/common/ErrorBoundary';

const STATUS_FILTER_OPTIONS = [
  { value: 'ALL', label: 'All Review Statuses' },
  { value: 'CRITICAL', label: 'Investigation required' },
  { value: 'HIGH', label: 'Flagged for review' },
  { value: 'MEDIUM', label: 'Evidence identified' },
  { value: 'LOW', label: 'Routine monitoring' },
];

export const MuleAccountsPage: React.FC = () => {
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();
  const { setActiveAccountId } = useWorkspaceStore();

  const [search, setSearch] = useState(searchParams.get('search') || '');
  const [debouncedSearch, setDebouncedSearch] = useState(search);
  const [tierFilter, setTierFilter] = useState('ALL');
  const [splitFilter, setSplitFilter] = useState('ALL');
  const [page, setPage] = useState(1);
  const pageSize = 25;

  useEffect(() => {
    const t = window.setTimeout(() => {
      const trimmed = search.trim();
      setDebouncedSearch((prev) => {
        if (prev !== trimmed) setPage(1);
        return trimmed;
      });
      const currentParam = (searchParams.get('search') || '').trim();
      if (currentParam !== trimmed) {
        if (trimmed) setSearchParams({ search: trimmed }, { replace: true });
        else setSearchParams({}, { replace: true });
      }
    }, 240);
    return () => window.clearTimeout(t);
  }, [search, searchParams, setSearchParams]);

  const { data, isLoading, isFetching } = useQuery({
    queryKey: ['mule-accounts-list', debouncedSearch, tierFilter, splitFilter, page],
    queryFn: ({ signal }) =>
      operationsApi.getAccounts(
        {
          page,
          page_size: pageSize,
          ...(tierFilter !== 'ALL' ? { risk_tier: tierFilter } : {}),
          ...(splitFilter !== 'ALL' ? { split: splitFilter } : {}),
          ...(debouncedSearch.trim() ? { search: debouncedSearch.trim() } : {}),
        },
        signal
      ),
    staleTime: 30000,
  });

  const openAccount = (acctId: string, route: 'dossier' | 'graph' | 'flow' | 'timeline') => {
    setActiveAccountId(acctId);
    if (route === 'graph') navigate(`/graph/${acctId}`);
    else if (route === 'flow') navigate(`/money-flow/${acctId}`);
    else if (route === 'timeline') navigate(`/timeline/${acctId}`);
    else navigate(`/accounts/${acctId}`);
  };

  return (
    <div className="w-full space-y-4">
      {/* Page Header */}
      <div className="mulex-card p-5 bg-white flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div>
          <div className="font-mono text-[11px] uppercase tracking-[0.06em] text-[#ff3d00]">
            Account Investigation Directory
          </div>
          <h1 className="text-[28px] leading-[1.12] heading-tight mt-0.5">Mule Accounts Review Queue</h1>
          <p className="text-[13.5px] text-[#60646c] mt-1">
            Accounts prioritized for human investigation based on behavioral indicators and network topology. Review
            status reflects model-generated suspicion until verified by an authorized investigator.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center h-[38px] px-3 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed] focus-within:bg-white focus-within:border-[#ff3d00]">
            <Search className="w-4 h-4 text-[#6f737b] mr-2" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search account ID..."
              className="w-48 bg-transparent text-[13px] text-[#15191e] placeholder-[#6f737b] focus:outline-none"
            />
          </div>

          <select
            value={tierFilter}
            onChange={(e) => {
              setTierFilter(e.target.value);
              setPage(1);
            }}
            className="h-[38px] px-3 rounded-[10px] bg-white border border-[#e3e6ed] text-[13px] text-[#15191e]"
          >
            {STATUS_FILTER_OPTIONS.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>

          <select
            value={splitFilter}
            onChange={(e) => {
              setSplitFilter(e.target.value);
              setPage(1);
            }}
            className="h-[38px] px-3 rounded-[10px] bg-white border border-[#e3e6ed] text-[13px] text-[#15191e]"
          >
            <option value="ALL">All Partitions</option>
            <option value="test">Active Evaluation Window</option>
            <option value="train">Historical Baseline</option>
          </select>
        </div>
      </div>

      {/* Main Paginated Accounts Table */}
      {isLoading ? (
        <PanelSkeleton rows={10} />
      ) : (data?.items?.length ?? 0) === 0 ? (
        <EmptyWorkspaceState
          icon={<Users className="w-5 h-5" />}
          title="No accounts match the active filters"
          description="Clear the search string or widen the operational review status filter to view accounts."
          action={
            <button
              type="button"
              onClick={() => {
                setSearch('');
                setTierFilter('ALL');
                setSplitFilter('ALL');
              }}
              className="mulex-btn-secondary h-9 px-3.5 text-[12.5px]"
            >
              Reset Filters
            </button>
          }
        />
      ) : (
        <div className="mulex-card overflow-hidden bg-white">
          <div className="px-4 py-3 border-b border-[#e3e6ed] bg-[#fcfcfd] flex items-center justify-between text-[12.5px] text-[#60646c]">
            <div>
              Showing <strong className="text-[#15191e] font-medium">{data!.items.length}</strong> of{' '}
              <strong className="text-[#15191e] font-medium">{data!.total.toLocaleString()}</strong> indexed accounts
              {isFetching && <span className="ml-2 font-mono text-[11px] text-[#ff3d00]">Updating...</span>}
            </div>
            <div className="font-mono text-[11px]">
              Page {data!.page} / {data!.total_pages.toLocaleString()}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead className="bg-[#f3f3f7] border-b border-[#e3e6ed] font-mono text-[10.5px] uppercase text-[#60646c]">
                <tr>
                  <th className="py-2.5 px-4">Account ID</th>
                  <th className="py-2.5 px-4">Operational Status</th>
                  <th className="py-2.5 px-4">Signal Origin</th>
                  <th className="py-2.5 px-4">Primary Behavioral Indicator</th>
                  <th className="py-2.5 px-4">Product / Account Status</th>
                  <th className="py-2.5 px-4">Scheme</th>
                  <th className="py-2.5 px-4 text-right">Avg Balance</th>
                  <th className="py-2.5 px-4 text-right">Investigation Workspace</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#e3e6ed] text-[13px]">
                {data!.items.map((acct) => {
                  const opStatus = mapTierToOperationalStatus(acct.risk_tier);
                  return (
                    <tr key={acct.account_id} className="hover:bg-[#f3f3f7]/65 transition-colors">
                      <td className="py-2.5 px-4">
                        <button
                          type="button"
                          onClick={() => openAccount(acct.account_id, 'dossier')}
                          className="mono-id font-bold text-[#15191e] hover:text-[#ff3d00]"
                        >
                          {acct.account_id}
                        </button>
                      </td>
                      <td className="py-2.5 px-4">
                        <span
                          className={`inline-flex items-center px-2.5 py-0.5 rounded-[7px] text-[11.5px] font-medium ${getStatusBadgeClasses(
                            opStatus
                          )}`}
                        >
                          {opStatus}
                        </span>
                      </td>
                      <td className="py-2.5 px-4 text-[12px] text-[#60646c]">
                        {opStatus === 'Routine monitoring' ? 'Baseline population' : 'Model-generated suspicion'}
                      </td>
                      <td className="py-2.5 px-4 text-[#15191e] max-w-[240px] truncate">
                        {acct.top_indicator || 'Observed transaction pattern'}
                      </td>
                      <td className="py-2.5 px-4">
                        <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-[#f3f3f7] border border-[#e3e6ed] text-[#15191e]">
                          {acct.product_family || 'S'}
                        </span>
                        <span className="text-[12px] text-[#60646c] ml-2 capitalize">{acct.account_status}</span>
                      </td>
                      <td className="py-2.5 px-4 font-mono text-[11.5px] text-[#60646c]">
                        {acct.scheme_code || 'STANDARD'}
                      </td>
                      <td className="py-2.5 px-4 font-mono text-[12px] text-right text-[#15191e]">
                        {formatINR(acct.avg_balance)}
                      </td>
                      <td className="py-2.5 px-4 text-right">
                        <div className="inline-flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => openAccount(acct.account_id, 'dossier')}
                            className="px-2.5 py-1 rounded-[7px] bg-[#fff3ef] border border-[#ff3d00]/25 text-[#d93400] text-[11.5px] font-medium hover:bg-[#ff3d00] hover:text-white transition-colors inline-flex items-center gap-1"
                          >
                            <FileSearch className="w-3 h-3" />
                            <span>Dossier</span>
                          </button>
                          <button
                            type="button"
                            onClick={() => openAccount(acct.account_id, 'graph')}
                            className="px-2.5 py-1 rounded-[7px] bg-[#000710] text-white text-[11.5px] font-medium hover:bg-[#ff3d00] transition-colors inline-flex items-center gap-1"
                          >
                            <Network className="w-3 h-3" />
                            <span>Graph</span>
                          </button>
                          <button
                            type="button"
                            onClick={() => openAccount(acct.account_id, 'flow')}
                            className="px-2 py-1 rounded-[7px] bg-white border border-[#e3e6ed] text-[#15191e] text-[11.5px] hover:border-[#ff3d00] hover:text-[#ff3d00] inline-flex items-center gap-1"
                          >
                            <GitBranch className="w-3 h-3" />
                            <span>Flow</span>
                          </button>
                          <button
                            type="button"
                            onClick={() => openAccount(acct.account_id, 'timeline')}
                            title="Evidence Timeline"
                            className="p-1.5 rounded-[7px] bg-white border border-[#e3e6ed] text-[#60646c] hover:text-[#15191e]"
                          >
                            <Clock className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Pagination Footer */}
          <div className="px-4 py-3 border-t border-[#e3e6ed] bg-[#fcfcfd] flex items-center justify-between">
            <button
              type="button"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="mulex-btn-secondary h-8.5 py-1.5 px-3 text-[12.5px] disabled:opacity-40"
            >
              <ChevronLeft className="w-4 h-4" />
              <span>Previous</span>
            </button>
            <span className="font-mono text-[11.5px] text-[#60646c]">
              Page {page} of {data!.total_pages.toLocaleString()}
            </span>
            <button
              type="button"
              disabled={page >= data!.total_pages}
              onClick={() => setPage((p) => p + 1)}
              className="mulex-btn-secondary h-8.5 py-1.5 px-3 text-[12.5px] disabled:opacity-40"
            >
              <span>Next</span>
              <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
