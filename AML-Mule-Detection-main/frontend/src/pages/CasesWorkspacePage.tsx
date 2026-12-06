import React, { useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Briefcase,
  CheckCircle2,
  Clock,
  FileText,
  GitBranch,
  Lock,
  MessageSquarePlus,
  Network,
  Plus,
  ShieldCheck,
  ShieldAlert,
} from 'lucide-react';
import { operationsApi } from '../services/operationsApi';
import type { CaseDisposition, CaseStatus } from '../types';
import { useAuthStore } from '../stores/auth-store';
import { useWorkspaceStore } from '../stores/workspace-store';
import {
  formatObservedTimestamp,
  getStatusBadgeClasses,
  mapTierToOperationalStatus,
  sanitizeOperationalText,
} from '../utils/confidentiality';
import { NetworkWorkspace } from '../components/graph/NetworkWorkspace';
import { EmptyWorkspaceState, PanelSkeleton } from '../components/common/ErrorBoundary';

const ALLOWED_NEXT_STATUS: Record<CaseStatus, CaseStatus[]> = {
  NEW: ['UNDER_REVIEW', 'VERIFICATION_REQUIRED', 'CLOSED'],
  UNDER_REVIEW: ['VERIFICATION_REQUIRED', 'ESCALATED', 'CLOSED'],
  VERIFICATION_REQUIRED: ['UNDER_REVIEW', 'ESCALATED', 'CLOSED'],
  ESCALATED: ['CLOSED'],
  CLOSED: ['REOPENED'],
  REOPENED: ['UNDER_REVIEW', 'VERIFICATION_REQUIRED', 'ESCALATED', 'CLOSED'],
};

const DISPOSITION_OPTIONS: Array<{ value: CaseDisposition; label: string }> = [
  { value: 'FIU_IND_STR_RECOMMENDED', label: 'Confirmed by investigator (FIU-IND STR)' },
  { value: 'ENHANCED_MONITORING', label: 'Enhanced ongoing monitoring' },
  { value: 'CLEARED', label: 'Cleared by investigator (Legitimate activity)' },
  { value: 'FALSE_POSITIVE', label: 'Cleared by investigator (False positive)' },
  { value: 'UNRESOLVED_DATA_GAP', label: 'Closed — Unresolved external data gap' },
];

export const CasesWorkspacePage: React.FC = () => {
  const { caseId } = useParams<{ caseId?: string }>();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const { user } = useAuthStore();
  const { activeAccountId, setActiveAccountId, pushToast } = useWorkspaceStore();

  const [statusFilter, setStatusFilter] = useState('ALL');
  const [selectedCaseId, setSelectedCaseId] = useState<string | null>(caseId || null);
  const [detailTab, setDetailTab] = useState<'summary' | 'graph' | 'tasks' | 'notes' | 'audit'>('summary');

  // New Case Modal inline form
  const [showCreateForm, setShowCreateForm] = useState(false);
  const [newAcctId, setNewAcctId] = useState(activeAccountId || 'ACCT_097111');
  const [newPriority, setNewPriority] = useState('P1_IMMEDIATE');
  const [newSummary, setNewSummary] = useState('');

  // Status Update / Supervisor Approval state
  const [nextStatus, setNextStatus] = useState<CaseStatus | ''>('');
  const [disposition, setDisposition] = useState<CaseDisposition | ''>('');
  const [justification, setJustification] = useState('');
  const [noteInput, setNoteInput] = useState('');

  useEffect(() => {
    if (caseId) setSelectedCaseId(caseId);
  }, [caseId]);

  const { data: casesList, isLoading: loadingList } = useQuery({
    queryKey: ['cases-list', statusFilter],
    queryFn: () =>
      operationsApi.listCases({
        ...(statusFilter !== 'ALL' ? { case_status: statusFilter } : {}),
        page: 1,
        page_size: 50,
      }),
    enabled: Boolean(user),
  });

  const effectiveCaseId = selectedCaseId || casesList?.items?.[0]?.case_id || null;

  const { data: detail, isLoading: loadingDetail } = useQuery({
    queryKey: ['case-detail', effectiveCaseId],
    queryFn: () => operationsApi.getCaseDetail(effectiveCaseId!),
    enabled: Boolean(user && effectiveCaseId),
  });

  const { data: auditTrail } = useQuery({
    queryKey: ['case-audit', effectiveCaseId],
    queryFn: () => operationsApi.getCaseAudit(effectiveCaseId!),
    enabled: Boolean(user && effectiveCaseId && detailTab === 'audit'),
  });

  const createMutation = useMutation({
    mutationFn: () =>
      operationsApi.createCase({
        account_id: newAcctId.trim().toUpperCase(),
        priority_tier: newPriority,
        summary:
          newSummary.trim() ||
          `Formal investigation opened for ${newAcctId.trim().toUpperCase()} for evidence review and graph verification.`,
      }),
    onSuccess: (created) => {
      qc.invalidateQueries({ queryKey: ['cases-list'] });
      qc.invalidateQueries({ queryKey: ['operations-overview'] });
      setShowCreateForm(false);
      setNewSummary('');
      setSelectedCaseId(created.case_id);
      navigate(`/cases/${created.case_id}`);
      pushToast({ tone: 'success', title: 'Case created', detail: `${created.case_id} persisted in database.` });
    },
    onError: (err: any) => {
      pushToast({ tone: 'error', title: 'Case creation failed', detail: err?.response?.data?.detail || 'Check account ID.' });
    },
  });

  const updateMutation = useMutation({
    mutationFn: () =>
      operationsApi.updateCase(effectiveCaseId!, {
        ...(nextStatus ? { case_status: nextStatus as CaseStatus } : {}),
        ...(disposition ? { disposition: disposition as CaseDisposition } : {}),
        ...(justification.trim() ? { justification_note: justification.trim() } : {}),
      }),
    onSuccess: (updated) => {
      qc.invalidateQueries({ queryKey: ['case-detail', effectiveCaseId] });
      qc.invalidateQueries({ queryKey: ['case-audit', effectiveCaseId] });
      qc.invalidateQueries({ queryKey: ['cases-list'] });
      qc.invalidateQueries({ queryKey: ['operations-overview'] });
      setNextStatus('');
      setJustification('');
      pushToast({
        tone: 'success',
        title: 'Case updated & audited',
        detail: `Workflow state transitioned to ${mapTierToOperationalStatus(null, updated.case_status, updated.disposition)}.`,
      });
    },
    onError: (err: any) => {
      pushToast({
        tone: 'error',
        title: 'Transition rejected by backend',
        detail: err?.response?.data?.detail || 'Verify allowed transitions and supervisor approval permissions.',
      });
    },
  });

  const noteMutation = useMutation({
    mutationFn: () => operationsApi.addCaseNote(effectiveCaseId!, noteInput.trim(), [detail?.account_id || '']),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['case-detail', effectiveCaseId] });
      qc.invalidateQueries({ queryKey: ['case-audit', effectiveCaseId] });
      setNoteInput('');
      pushToast({ tone: 'success', title: 'Note appended', detail: 'Saved to append-only case record.' });
    },
    onError: (err: any) => {
      pushToast({ tone: 'error', title: 'Failed to append note', detail: err?.response?.data?.detail || 'Try again.' });
    },
  });

  const taskMutation = useMutation({
    mutationFn: ({ actionId, status }: { actionId: string; status: string }) =>
      operationsApi.updateCaseVerificationTask(effectiveCaseId!, actionId, status, `Updated by ${user?.username}`),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['case-detail', effectiveCaseId] });
      pushToast({ tone: 'success', title: 'Verification task updated' });
    },
  });

  if (!user) {
    return (
      <div className="w-full max-w-2xl mx-auto py-12">
        <div className="mulex-card p-8 bg-white text-center space-y-4">
          <div className="w-12 h-12 rounded-xl bg-[#fff3ef] border border-[#ff3d00]/25 text-[#ff3d00] flex items-center justify-center mx-auto">
            <Lock className="w-6 h-6" />
          </div>
          <h1 className="text-[22px] heading-tight">Operator Sign-In Required for Case Management</h1>
          <p className="text-[13.5px] text-[#60646c]">
            Case creation, investigator notes, supervisor approval gates, and append-only audit chains require verified
            JWT identity and role permissions.
          </p>
          <Link to="/login" className="mulex-btn-primary h-10 px-6 text-[13.5px]">
            Sign In to Case Workspace
          </Link>
        </div>
      </div>
    );
  }

  const allowedTransitions = detail ? ALLOWED_NEXT_STATUS[detail.case_status] || [] : [];
  const needsSupervisorGate =
    detail &&
    ((detail.case_status === 'ESCALATED' && nextStatus === 'CLOSED') ||
      (detail.case_status === 'CLOSED' && nextStatus === 'REOPENED'));
  const isSupervisorOrAdmin = user.role === 'SUPERVISOR' || user.role === 'ADMIN';

  return (
    <div className="w-full space-y-4">
      {/* Header */}
      <div className="mulex-card p-5 bg-white flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="font-mono text-[11px] uppercase tracking-[0.06em] text-[#ff3d00]">
            Audited Case Operations & Supervisor Approval
          </div>
          <h1 className="text-[28px] leading-[1.12] heading-tight mt-0.5">Case Management</h1>
        </div>
        <div className="flex items-center gap-2">
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="h-9 px-3 rounded-[9px] bg-white border border-[#e3e6ed] text-[12.5px] text-[#15191e]"
          >
            <option value="ALL">All Case States</option>
            <option value="NEW">Flagged for review (NEW)</option>
            <option value="UNDER_REVIEW">Under investigation</option>
            <option value="VERIFICATION_REQUIRED">Awaiting verification</option>
            <option value="ESCALATED">Supervisor review (ESCALATED)</option>
            <option value="CLOSED">Closed</option>
          </select>
          <button
            type="button"
            onClick={() => setShowCreateForm((v) => !v)}
            className="mulex-btn-primary h-9 px-4 text-[12.5px]"
          >
            <Plus className="w-4 h-4" />
            <span>Open New Case</span>
          </button>
        </div>
      </div>

      {/* Inline Create Case Drawer */}
      {showCreateForm && (
        <div className="mulex-card p-4 bg-[#fcfcfd] border-[#ff3d00]/30 space-y-3">
          <div className="font-mono text-[10.5px] uppercase text-[#ff3d00]">Initiate Audited Investigation Case</div>
          <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
            <input
              type="text"
              value={newAcctId}
              onChange={(e) => setNewAcctId(e.target.value)}
              placeholder="Account ID (e.g. ACCT_097111)"
              className="h-9 px-3 rounded-[9px] bg-white border border-[#e3e6ed] mono-id text-[#15191e]"
            />
            <select
              value={newPriority}
              onChange={(e) => setNewPriority(e.target.value)}
              className="h-9 px-3 rounded-[9px] bg-white border border-[#e3e6ed] text-[12.5px]"
            >
              <option value="P1_IMMEDIATE">Immediate Investigation</option>
              <option value="P2_PRIORITY">Priority Review</option>
              <option value="P3_STANDARD">Standard Review</option>
            </select>
            <input
              type="text"
              value={newSummary}
              onChange={(e) => setNewSummary(e.target.value)}
              placeholder="Evidence-based opening summary..."
              className="md:col-span-2 h-9 px-3 rounded-[9px] bg-white border border-[#e3e6ed] text-[12.5px]"
            />
          </div>
          <div className="flex justify-end gap-2">
            <button type="button" onClick={() => setShowCreateForm(false)} className="mulex-btn-secondary h-8.5 py-1.5 px-3 text-[12px]">
              Cancel
            </button>
            <button
              type="button"
              disabled={createMutation.isPending || !newAcctId.trim()}
              onClick={() => createMutation.mutate()}
              className="mulex-btn-primary h-8.5 py-1.5 px-4 text-[12px] disabled:opacity-45"
            >
              {createMutation.isPending ? 'Creating...' : 'Create Case'}
            </button>
          </div>
        </div>
      )}

      {/* Split Workspace: Left Case List (4 cols) + Right Case Detail Workspace (8 cols) */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {/* Case List */}
        <aside className="xl:col-span-4 mulex-card bg-white overflow-hidden flex flex-col max-h-[760px]">
          <div className="px-4 py-3 border-b border-[#e3e6ed] bg-[#fcfcfd] flex items-center justify-between">
            <span className="font-mono text-[10.5px] uppercase text-[#60646c]">
              Persisted Cases ({casesList?.total ?? 0})
            </span>
          </div>
          <div className="flex-1 overflow-y-auto divide-y divide-[#e3e6ed]">
            {loadingList ? (
              <div className="p-4"><PanelSkeleton rows={4} /></div>
            ) : (casesList?.items?.length ?? 0) === 0 ? (
              <div className="p-6">
                <EmptyWorkspaceState
                  icon={<Briefcase className="w-5 h-5" />}
                  title="No cases opened yet"
                  description="Click Open New Case above or launch a case directly from any Account Dossier."
                />
              </div>
            ) : (
              casesList!.items.map((c) => {
                const active = effectiveCaseId === c.case_id;
                const opStatus = mapTierToOperationalStatus(null, c.case_status, c.disposition);
                return (
                  <button
                    key={c.case_id}
                    type="button"
                    onClick={() => {
                      setSelectedCaseId(c.case_id);
                      setActiveAccountId(c.account_id);
                      navigate(`/cases/${c.case_id}`);
                    }}
                    className={`w-full text-left p-3.5 transition-colors space-y-1.5 ${
                      active ? 'bg-[#fff3ef]/70 border-l-2 border-l-[#ff3d00]' : 'hover:bg-[#f3f3f7]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="mono-id font-bold text-[#15191e]">{c.account_id}</span>
                      <span className={`px-2 py-0.5 rounded-[6px] text-[11px] font-medium ${getStatusBadgeClasses(opStatus)}`}>
                        {opStatus}
                      </span>
                    </div>
                    <div className="text-[12px] text-[#60646c] line-clamp-2">
                      {sanitizeOperationalText(c.summary, 'Formal investigation case.')}
                    </div>
                    <div className="flex items-center justify-between font-mono text-[10px] text-[#6f737b]">
                      <span>{c.case_id}</span>
                      <span>{c.assigned_to || 'Unassigned'}</span>
                    </div>
                  </button>
                );
              })
            )}
          </div>
        </aside>

        {/* Case Detail Workspace */}
        <section className="xl:col-span-8 mulex-card bg-white overflow-hidden">
          {!effectiveCaseId ? (
            <div className="p-10">
              <EmptyWorkspaceState
                icon={<Briefcase className="w-5 h-5" />}
                title="Select or open an investigation case"
                description="Case detail workspaces link the account dossier, relationship graph, verification checklist, investigator notes, supervisor approval gate, and append-only audit trail."
              />
            </div>
          ) : loadingDetail || !detail ? (
            <div className="p-5"><PanelSkeleton rows={6} /></div>
          ) : (
            <div className="flex flex-col">
              {/* Case Detail Top Strip */}
              <div className="p-5 border-b border-[#e3e6ed] bg-[#fcfcfd] flex flex-wrap items-center justify-between gap-3">
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="mono-id text-[15px] font-bold text-[#15191e]">{detail.case_id}</span>
                    <span
                      className={`px-2.5 py-0.5 rounded-[7px] text-[11.5px] font-medium ${getStatusBadgeClasses(
                        mapTierToOperationalStatus(null, detail.case_status, detail.disposition)
                      )}`}
                    >
                      {mapTierToOperationalStatus(null, detail.case_status, detail.disposition)}
                    </span>
                  </div>
                  <div className="text-[12.5px] text-[#60646c]">
                    Subject Account: <Link to={`/accounts/${detail.account_id}`} className="mono-id font-bold text-[#ff3d00] hover:underline">{detail.account_id}</Link> • Assigned:{' '}
                    <span className="font-mono text-[#15191e]">{detail.assigned_to || 'Unassigned'}</span> • Updated{' '}
                    <span className="font-mono">{formatObservedTimestamp(detail.updated_at)}</span>
                  </div>
                </div>
                <div className="flex items-center gap-1.5">
                  <Link to={`/accounts/${detail.account_id}`} className="mulex-btn-secondary h-8.5 py-1.5 px-3 text-[12px]">
                    Dossier
                  </Link>
                  <Link to={`/money-flow/${detail.account_id}`} className="mulex-btn-secondary h-8.5 py-1.5 px-3 text-[12px]">
                    <GitBranch className="w-3.5 h-3.5 text-[#ff3d00]" /> Flow
                  </Link>
                  <Link to={`/timeline/${detail.account_id}`} className="mulex-btn-secondary h-8.5 py-1.5 px-3 text-[12px]">
                    <Clock className="w-3.5 h-3.5" /> Timeline
                  </Link>
                </div>
              </div>

              {/* Detail Tabs */}
              <div className="px-4 py-2 border-b border-[#e3e6ed] bg-white flex flex-wrap items-center gap-1.5">
                {[
                  { key: 'summary', label: 'Workflow & Supervisor Approval', icon: <ShieldCheck className="w-3.5 h-3.5" /> },
                  { key: 'graph', label: 'Relationship Graph', icon: <Network className="w-3.5 h-3.5" /> },
                  { key: 'tasks', label: `Verification (${detail.verification_tasks.length})`, icon: <CheckCircle2 className="w-3.5 h-3.5" /> },
                  { key: 'notes', label: `Notes (${detail.notes.length})`, icon: <MessageSquarePlus className="w-3.5 h-3.5" /> },
                  { key: 'audit', label: 'Audit Trail', icon: <FileText className="w-3.5 h-3.5" /> },
                ].map((tab) => (
                  <button
                    key={tab.key}
                    type="button"
                    onClick={() => setDetailTab(tab.key as any)}
                    className={`px-3 py-1.5 rounded-[8px] text-[12.5px] font-medium inline-flex items-center gap-1.5 transition-colors ${
                      detailTab === tab.key
                        ? 'bg-[#fff3ef] text-[#ff3d00] border border-[#ff3d00]/25'
                        : 'text-[#60646c] hover:bg-[#f3f3f7] hover:text-[#15191e]'
                    }`}
                  >
                    {tab.icon}
                    <span>{tab.label}</span>
                  </button>
                ))}
              </div>

              {/* Tab Body */}
              <div className="p-5 space-y-4">
                {detailTab === 'summary' && (
                  <div className="space-y-4">
                    <div className="p-4 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed] space-y-1">
                      <div className="font-mono text-[10px] uppercase text-[#6f737b]">Case Summary</div>
                      <div className="text-[13.5px] text-[#15191e]">
                        {sanitizeOperationalText(detail.summary, `Formal investigation case for ${detail.account_id}.`)}
                      </div>
                    </div>

                    {/* Governed Transition & Supervisor Approval Panel */}
                    <div className="p-4 rounded-[12px] border border-[#e3e6ed] bg-white space-y-3.5">
                      <div className="flex items-center justify-between">
                        <div>
                          <h3 className="text-[15px] heading-tight">Status Transition & Supervisor Approval Gate</h3>
                          <p className="text-[12px] text-[#60646c]">
                            All transitions are validated server-side against the case state machine and RBAC policy.
                          </p>
                        </div>
                        <span className="font-mono text-[10.5px] px-2.5 py-1 rounded bg-[#f3f3f7] border border-[#e3e6ed]">
                          Your Role: {user.role}
                        </span>
                      </div>

                      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                        <div>
                          <label className="block font-mono text-[10px] uppercase text-[#60646c] mb-1">
                            Next Allowed Workflow State
                          </label>
                          <select
                            value={nextStatus}
                            onChange={(e) => setNextStatus(e.target.value as CaseStatus)}
                            className="w-full h-9 px-3 rounded-[9px] bg-white border border-[#e3e6ed] text-[12.5px]"
                          >
                            <option value="">Select state transition...</option>
                            {allowedTransitions.map((st) => (
                              <option key={st} value={st}>
                                {mapTierToOperationalStatus(null, st)} ({st})
                              </option>
                            ))}
                          </select>
                        </div>
                        <div>
                          <label className="block font-mono text-[10px] uppercase text-[#60646c] mb-1">
                            Human Investigator Disposition
                          </label>
                          <select
                            value={disposition}
                            onChange={(e) => setDisposition(e.target.value as CaseDisposition)}
                            className="w-full h-9 px-3 rounded-[9px] bg-white border border-[#e3e6ed] text-[12.5px]"
                          >
                            <option value="">Keep current disposition ({detail.disposition || 'Pending'})</option>
                            {DISPOSITION_OPTIONS.map((d) => (
                              <option key={d.value} value={d.value}>
                                {d.label}
                              </option>
                            ))}
                          </select>
                        </div>
                      </div>

                      <div>
                        <label className="block font-mono text-[10px] uppercase text-[#60646c] mb-1">
                          Decision Rationale / Supervisor Approval Notes
                        </label>
                        <textarea
                          rows={2}
                          value={justification}
                          onChange={(e) => setJustification(e.target.value)}
                          placeholder="Record supporting evidence references and human rationale..."
                          className="w-full p-2.5 rounded-[9px] bg-white border border-[#e3e6ed] text-[12.5px] focus:outline-none focus:border-[#ff3d00]"
                        />
                      </div>

                      {needsSupervisorGate && !isSupervisorOrAdmin && (
                        <div className="p-3 rounded-[9px] bg-amber-50 border border-amber-200 flex items-center gap-2 text-[12px] text-amber-900">
                          <ShieldAlert className="w-4 h-4 flex-shrink-0" />
                          <span>
                            <strong>Supervisor Approval Gate:</strong> Closing an escalated case or reopening a closed
                            case requires <span className="font-mono">SUPERVISOR</span> or{' '}
                            <span className="font-mono">ADMIN</span> authorization. Sign in as{' '}
                            <span className="font-mono">supervisor1</span> to approve.
                          </span>
                        </div>
                      )}

                      <div className="flex justify-end">
                        <button
                          type="button"
                          disabled={
                            updateMutation.isPending ||
                            (!nextStatus && !disposition) ||
                            Boolean(needsSupervisorGate && !isSupervisorOrAdmin)
                          }
                          onClick={() => updateMutation.mutate()}
                          className="mulex-btn-primary h-9 px-4 text-[12.5px] disabled:opacity-45"
                        >
                          {updateMutation.isPending ? 'Recording Decision...' : 'Record Governed Decision'}
                        </button>
                      </div>
                    </div>
                  </div>
                )}

                {detailTab === 'graph' && (
                  <NetworkWorkspace seedAccountId={detail.account_id} embedded />
                )}

                {detailTab === 'tasks' && (
                  <div className="space-y-2.5">
                    {detail.verification_tasks.length === 0 ? (
                      <div className="text-[13px] text-[#60646c]">No verification tasks attached to this case.</div>
                    ) : (
                      detail.verification_tasks.map((t) => (
                        <div key={t.task_id} className="p-3.5 rounded-[10px] border border-[#e3e6ed] flex flex-wrap items-center justify-between gap-3">
                          <div>
                            <div className="text-[13px] font-medium text-[#15191e]">{t.action_type.replace(/_/g, ' ')}</div>
                            <div className="font-mono text-[10.5px] text-[#60646c]">
                              {t.action_id} • Owner: {t.owner_role} • Status: {t.status}
                            </div>
                          </div>
                          <div className="flex items-center gap-1.5">
                            {(['IN_PROGRESS', 'COMPLETED', 'BLOCKED'] as const).map((st) => (
                              <button
                                key={st}
                                type="button"
                                onClick={() => taskMutation.mutate({ actionId: t.action_id, status: st })}
                                className={`px-2.5 py-1 rounded-[7px] text-[11px] font-medium border ${
                                  t.status === st
                                    ? 'bg-[#15191e] text-white border-[#15191e]'
                                    : 'bg-white text-[#60646c] border-[#e3e6ed] hover:text-[#15191e]'
                                }`}
                              >
                                {st.replace(/_/g, ' ')}
                              </button>
                            ))}
                          </div>
                        </div>
                      ))
                    )}
                  </div>
                )}

                {detailTab === 'notes' && (
                  <div className="space-y-4">
                    <div className="flex gap-2">
                      <input
                        type="text"
                        value={noteInput}
                        onChange={(e) => setNoteInput(e.target.value)}
                        placeholder="Add immutable investigator observation or evidence reference..."
                        className="flex-1 h-9 px-3 rounded-[9px] bg-white border border-[#e3e6ed] text-[12.5px] focus:outline-none focus:border-[#ff3d00]"
                      />
                      <button
                        type="button"
                        disabled={!noteInput.trim() || noteMutation.isPending}
                        onClick={() => noteMutation.mutate()}
                        className="mulex-btn-primary h-9 px-4 text-[12.5px] disabled:opacity-45"
                      >
                        Append Note
                      </button>
                    </div>

                    <div className="space-y-2.5">
                      {detail.notes.map((n) => (
                        <div key={n.note_id} className="p-3.5 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed] space-y-1">
                          <div className="flex items-center justify-between font-mono text-[10.5px] text-[#60646c]">
                            <span>
                              <strong className="text-[#15191e]">{n.author_username}</strong> ({n.author_role}) •{' '}
                              {n.note_type}
                            </span>
                            <span>{formatObservedTimestamp(n.created_at)}</span>
                          </div>
                          <div className="text-[13px] text-[#15191e]">{sanitizeOperationalText(n.content)}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {detailTab === 'audit' && (
                  <div className="space-y-2.5">
                    {auditTrail?.chain_valid !== undefined && (
                      <div className="p-3 rounded-[9px] bg-emerald-50 border border-emerald-200 text-[12px] text-emerald-900 font-medium">
                        Cryptographic Hash-Chained Audit Trail Verified: {auditTrail.chain_valid ? 'INTACT' : 'CHECK REQUIRED'}
                      </div>
                    )}
                    {(auditTrail?.events || []).map((ev: any) => (
                      <div key={ev.event_id} className="p-3 rounded-[9px] border border-[#e3e6ed] text-[12px] space-y-1">
                        <div className="flex items-center justify-between">
                          <span className="font-mono font-bold text-[#15191e]">{ev.action}</span>
                          <span className="font-mono text-[10.5px] text-[#60646c]">{formatObservedTimestamp(ev.created_at)}</span>
                        </div>
                        <div className="text-[#60646c]">
                          Actor: <span className="font-mono text-[#15191e]">{ev.actor_id}</span> ({ev.actor_role}) • Event Hash:{' '}
                          <span className="font-mono text-[10.5px]">{String(ev.event_hash || '').slice(0, 14)}…</span>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
};
