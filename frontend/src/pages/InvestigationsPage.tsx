import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Briefcase,
  ChevronLeft,
  ChevronRight,
  FileSearch,
  GitBranch,
  Lock,
  Network,
  Search,
  ShieldCheck,
  UserCheck,
} from 'lucide-react';
import { operationsApi } from '../services/operationsApi';
import { useAuthStore } from '../stores/auth-store';
import { useWorkspaceStore } from '../stores/workspace-store';
import {
  getStatusBadgeClasses,
  mapTierToOperationalStatus,
  sanitizeOperationalText,
} from '../utils/confidentiality';
import { EmptyWorkspaceState, PanelSkeleton } from '../components/common/ErrorBoundary';

const WORKFLOW_STAGES = [
  'Flagged for review',
  'Pending assignment',
  'Under investigation',
  'Awaiting verification',
  'Supervisor review',
  'Confirmed by investigator',
  'Cleared by investigator',
  'Closed',
];

export const InvestigationsPage: React.FC = () => {
  const navigate = useNavigate();
  const qc = useQueryClient();
  const { user } = useAuthStore();
  const { setActiveAccountId, pushToast } = useWorkspaceStore();

  const [priorityTier, setPriorityTier] = useState('ALL');
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(1);

  const { data, isLoading, isFetching } = useQuery({
    queryKey: ['investigations-queue', priorityTier, search, page],
    queryFn: ({ signal }) =>
      operationsApi.getPrioritizedQueue(
        {
          page,
          page_size: 20,
          ...(priorityTier !== 'ALL' ? { priority_tier: priorityTier } : {}),
          ...(search.trim() ? { search: search.trim() } : {}),
        },
        signal
      ),
    staleTime: 30000,
  });

  const openCaseMutation = useMutation({
    mutationFn: (payload: { account_id: string; priority_tier: string }) =>
      operationsApi.createCase({
        account_id: payload.account_id,
        priority_tier: payload.priority_tier,
        summary: `Human investigation opened for ${payload.account_id} from prioritized evidence queue.`,
        initial_note: 'Case created for structured evidence review and supervisor workflow.',
      }),
    onSuccess: (created) => {
      qc.invalidateQueries({ queryKey: ['investigations-queue'] });
      qc.invalidateQueries({ queryKey: ['cases-list'] });
      qc.invalidateQueries({ queryKey: ['operations-overview'] });
      pushToast({
        tone: 'success',
        title: 'Investigation case opened',
        detail: `${created.case_id} assigned and recorded in audit trail.`,
      });
      navigate(`/cases/${created.case_id}`);
    },
    onError: (err: any) => {
      pushToast({
        tone: 'error',
        title: 'Authentication required',
        detail: err?.response?.data?.detail || 'Sign in as an investigator or supervisor to open a case.',
      });
    },
  });

  const items: any[] = data?.items || [];
  const total: number = data?.total || 0;
  const totalPages = Math.max(1, Math.ceil(total / 20));

  return (
    <div className="w-full space-y-4">
      {/* Header Banner */}
      <div className="mulex-card p-5 bg-white space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div>
            <div className="font-mono text-[11px] uppercase tracking-[0.06em] text-[#ff3d00]">
              HUMAN-IN-THE-LOOP INVESTIGATION
            </div>
            <h1 className="text-[28px] leading-[1.12] heading-tight mt-0.5">
              Prioritized Investigation Queue & Governance
            </h1>
            <p className="text-[13.5px] text-[#60646c] mt-1 max-w-3xl">
              Automated detection organises supporting evidence and network links. Authorised human investigators verify
              underlying records, document findings, and route escalations through mandatory supervisor approval gates.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {user ? (
              <div className="px-3 py-2 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed] flex items-center gap-2 text-[12.5px]">
                <UserCheck className="w-4 h-4 text-emerald-600" />
                <span>
                  Signed in as <strong className="text-[#15191e] font-medium">{user.full_name}</strong>{' '}
                  <span className="font-mono text-[10.5px] text-[#ff3d00]">({user.role})</span>
                </span>
              </div>
            ) : (
              <Link to="/login" className="mulex-btn-primary h-9 px-4 text-[12.5px]">
                <Lock className="w-3.5 h-3.5" />
                <span>Sign In to Open / Approve Cases</span>
              </Link>
            )}
            <Link to="/cases" className="mulex-btn-secondary h-9 px-3.5 text-[12.5px]">
              <Briefcase className="w-4 h-4" />
              <span>Active Case Workspace</span>
            </Link>
          </div>
        </div>

        {/* Workflow Lifecycle Ribbon */}
        <div className="pt-3 border-t border-[#e3e6ed] flex flex-wrap items-center gap-1.5">
          <span className="font-mono text-[10px] uppercase text-[#6f737b] mr-1">Governed Lifecycle:</span>
          {WORKFLOW_STAGES.map((stage, i) => (
            <React.Fragment key={stage}>
              <span className="px-2.5 py-1 rounded-[7px] bg-[#f3f3f7] border border-[#e3e6ed] text-[11.5px] text-[#15191e]">
                {stage}
              </span>
              {i < WORKFLOW_STAGES.length - 1 && <span className="text-[#c8cfdd] text-[11px]">→</span>}
            </React.Fragment>
          ))}
        </div>

        {/* Filter Controls */}
        <div className="flex flex-wrap items-center gap-2.5 pt-1">
          <div className="flex items-center h-[36px] px-3 rounded-[9px] bg-[#f3f3f7] border border-[#e3e6ed] focus-within:bg-white focus-within:border-[#ff3d00]">
            <Search className="w-3.5 h-3.5 text-[#6f737b] mr-2" />
            <input
              type="text"
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                setPage(1);
              }}
              placeholder="Search account ID..."
              className="w-48 bg-transparent text-[12.5px] text-[#15191e] focus:outline-none"
            />
          </div>
          <select
            value={priorityTier}
            onChange={(e) => {
              setPriorityTier(e.target.value);
              setPage(1);
            }}
            className="h-[36px] px-3 rounded-[9px] bg-white border border-[#e3e6ed] text-[12.5px] text-[#15191e]"
          >
            <option value="ALL">All Queue Priorities</option>
            <option value="P1_IMMEDIATE">Immediate Investigation</option>
            <option value="P2_PRIORITY">Priority Review</option>
            <option value="P3_STANDARD">Standard Verification</option>
          </select>
          <div className="ml-auto flex items-center gap-1.5 text-[12px] text-[#60646c]">
            <ShieldCheck className="w-4 h-4 text-[#ff3d00]" />
            <span>Supervisor/Admin role enforced by backend for escalated closure & reopening</span>
          </div>
        </div>
      </div>

      {/* Queue Table */}
      {isLoading ? (
        <PanelSkeleton rows={8} />
      ) : items.length === 0 ? (
        <EmptyWorkspaceState
          icon={<FileSearch className="w-5 h-5" />}
          title="No prioritized accounts matched"
          description="Adjust the search query or queue priority filter to inspect flagged accounts."
        />
      ) : (
        <div className="mulex-card overflow-hidden bg-white">
          <div className="px-4 py-2.5 border-b border-[#e3e6ed] bg-[#fcfcfd] flex items-center justify-between text-[12px] text-[#60646c]">
            <div>
              <strong className="text-[#15191e] font-medium">{total.toLocaleString()}</strong> accounts in review queue
              {isFetching && <span className="ml-2 font-mono text-[#ff3d00]">Updating...</span>}
            </div>
            <span className="font-mono text-[11px]">Page {page} / {totalPages.toLocaleString()}</span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead className="bg-[#f3f3f7] border-b border-[#e3e6ed] font-mono text-[10px] uppercase text-[#60646c]">
                <tr>
                  <th className="py-2.5 px-4">Account ID</th>
                  <th className="py-2.5 px-4">Operational Status</th>
                  <th className="py-2.5 px-4">Evidence Basis & Rules</th>
                  <th className="py-2.5 px-4">Recommended Verification</th>
                  <th className="py-2.5 px-4">Case Linkage</th>
                  <th className="py-2.5 px-4 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#e3e6ed] text-[12.5px]">
                {items.map((item) => {
                  const status = mapTierToOperationalStatus(item.priority_tier || item.risk_tier, item.active_case_status);
                  const rules: string[] = item.triggered_rules || [];
                  return (
                    <tr key={item.account_id} className="hover:bg-[#f3f3f7]/65 transition-colors">
                      <td className="py-3 px-4">
                        <Link
                          to={`/accounts/${item.account_id}`}
                          onClick={() => setActiveAccountId(item.account_id)}
                          className="mono-id font-bold text-[#15191e] hover:text-[#ff3d00]"
                        >
                          {item.account_id}
                        </Link>
                        <div className="text-[11px] text-[#6f737b] mt-0.5">
                          {item.active_case_id ? 'Active Human Workflow' : 'Model-generated suspicion'}
                        </div>
                      </td>
                      <td className="py-3 px-4">
                        <span className={`inline-flex px-2.5 py-0.5 rounded-[7px] text-[11.5px] font-medium ${getStatusBadgeClasses(status)}`}>
                          {status}
                        </span>
                      </td>
                      <td className="py-3 px-4 max-w-[300px]">
                        <div className="text-[#15191e] text-[12.5px]">
                          {sanitizeOperationalText(item.explanation, 'Prioritized for behavioral and network review.')}
                        </div>
                        {rules.length > 0 && (
                          <div className="flex flex-wrap gap-1 mt-1">
                            {rules.slice(0, 3).map((r) => (
                              <span
                                key={r}
                                className="px-1.5 py-0.5 rounded bg-[#f3f3f7] border border-[#e3e6ed] font-mono text-[9.5px] text-[#60646c]"
                              >
                                {r}
                              </span>
                            ))}
                          </div>
                        )}
                      </td>
                      <td className="py-3 px-4 max-w-[230px] text-[#60646c] text-[12px]">
                        {sanitizeOperationalText(item.recommended_next_action, 'Review graph relationships and transaction ledger')}
                      </td>
                      <td className="py-3 px-4">
                        {item.active_case_id ? (
                          <Link
                            to={`/cases/${item.active_case_id}`}
                            className="mono-id text-[11px] text-[#ff3d00] font-bold hover:underline"
                          >
                            {item.active_case_id}
                          </Link>
                        ) : (
                          <span className="text-[11.5px] text-[#6f737b]">Unassigned</span>
                        )}
                      </td>
                      <td className="py-3 px-4 text-right">
                        <div className="inline-flex items-center gap-1.5">
                          <Link
                            to={`/graph/${item.account_id}`}
                            onClick={() => setActiveAccountId(item.account_id)}
                            className="p-1.5 rounded-[7px] bg-[#000710] text-white hover:bg-[#ff3d00]"
                            title="Open Network Graph"
                          >
                            <Network className="w-3.5 h-3.5" />
                          </Link>
                          <Link
                            to={`/money-flow/${item.account_id}`}
                            onClick={() => setActiveAccountId(item.account_id)}
                            className="p-1.5 rounded-[7px] bg-white border border-[#e3e6ed] text-[#15191e] hover:border-[#ff3d00]"
                            title="Trace Money Flow"
                          >
                            <GitBranch className="w-3.5 h-3.5" />
                          </Link>
                          {item.active_case_id ? (
                            <Link
                              to={`/cases/${item.active_case_id}`}
                              className="mulex-btn-secondary h-8 px-3 text-[11.5px] whitespace-nowrap"
                            >
                              Open Case
                            </Link>
                          ) : (
                            <button
                              type="button"
                              disabled={openCaseMutation.isPending}
                              onClick={() =>
                                openCaseMutation.mutate({
                                  account_id: item.account_id,
                                  priority_tier: item.priority_tier || 'P2_PRIORITY',
                                })
                              }
                              className="mulex-btn-primary h-8 px-3 text-[11.5px] whitespace-nowrap disabled:opacity-45"
                            >
                              Open Case
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="px-4 py-3 border-t border-[#e3e6ed] bg-[#fcfcfd] flex items-center justify-between">
            <button
              type="button"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="mulex-btn-secondary h-8.5 py-1.5 px-3 text-[12px] disabled:opacity-40"
            >
              <ChevronLeft className="w-4 h-4" /> Previous
            </button>
            <span className="font-mono text-[11.5px] text-[#60646c]">
              Page {page} / {totalPages.toLocaleString()}
            </span>
            <button
              type="button"
              disabled={page >= totalPages}
              onClick={() => setPage((p) => p + 1)}
              className="mulex-btn-secondary h-8.5 py-1.5 px-3 text-[12px] disabled:opacity-40"
            >
              Next <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
