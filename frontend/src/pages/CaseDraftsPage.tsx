import React, { useState } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  FileCheck2,
  Lock,
  CheckCircle2,
  History,
  Plus,
  Send,
  ShieldCheck,
  AlertCircle,
} from 'lucide-react';
import { Link } from 'react-router-dom';
import { apiClient } from '../api/client';
import { useAuthStore } from '../stores/auth-store';
import type { CaseDisposition, CaseStatus } from '../types';

export const CaseDraftsPage: React.FC = () => {
  const queryClient = useQueryClient();
  const { user } = useAuthStore();
  const [selectedCaseId, setSelectedCaseId] = useState<string | null>(null);
  const [newAcctId, setNewAcctId] = useState('ACCT_000002');
  const [newSummary, setNewSummary] = useState('');
  const [noteInput, setNoteInput] = useState('');
  const [nextStatus, setNextStatus] = useState<CaseStatus>('UNDER_REVIEW');
  const [nextDisp, setNextDisp] = useState<CaseDisposition>('ENHANCED_MONITORING');
  const [statusJustif, setStatusJustif] = useState('');
  const [feedback, setFeedback] = useState<string | null>(null);

  const { data: casesRes, isLoading } = useQuery({
    queryKey: ['cases-list', user?.user_id],
    queryFn: () => apiClient.listCases({ page: 1, page_size: 50 }),
    enabled: !!user,
  });

  const activeId = selectedCaseId || casesRes?.items?.[0]?.case_id || null;

  const { data: caseDetail } = useQuery({
    queryKey: ['case-detail', activeId],
    queryFn: () => apiClient.getCaseDetail(activeId!),
    enabled: !!user && !!activeId,
  });

  const { data: auditTrail, refetch: refetchAudit } = useQuery({
    queryKey: ['case-audit', activeId],
    queryFn: () => apiClient.getCaseAudit(activeId!),
    enabled: !!user && !!activeId,
  });

  const { data: replayCheck, refetch: refetchReplay } = useQuery({
    queryKey: ['case-replay-verify', activeId],
    queryFn: () => apiClient.verifyCaseReplay(activeId!),
    enabled: !!user && !!activeId,
  });

  const createMut = useMutation({
    mutationFn: () =>
      apiClient.createCase({
        account_id: newAcctId.trim().toUpperCase(),
        priority_tier: 'P2_HIGH',
        summary: newSummary.trim() || undefined,
      }),
    onSuccess: (created) => {
      setSelectedCaseId(created.case_id);
      setNewSummary('');
      setFeedback(`Created case ${created.case_id}`);
      queryClient.invalidateQueries({ queryKey: ['cases-list'] });
    },
    onError: (err: any) => setFeedback(err?.response?.data?.detail || 'Failed to create case'),
  });

  const addNoteMut = useMutation({
    mutationFn: () => apiClient.addCaseNote(activeId!, noteInput),
    onSuccess: () => {
      setNoteInput('');
      queryClient.invalidateQueries({ queryKey: ['case-detail', activeId] });
      refetchAudit();
    },
  });

  const updateStatusMut = useMutation({
    mutationFn: () =>
      apiClient.updateCase(activeId!, {
        case_status: nextStatus,
        disposition: nextDisp,
        justification_note: statusJustif || undefined,
      }),
    onSuccess: () => {
      setStatusJustif('');
      setFeedback(`Updated case ${activeId} -> ${nextStatus}`);
      queryClient.invalidateQueries({ queryKey: ['case-detail', activeId] });
      queryClient.invalidateQueries({ queryKey: ['cases-list'] });
      refetchAudit();
      refetchReplay();
    },
    onError: (err: any) => setFeedback(err?.response?.data?.detail || 'Transition rejected by policy/RBAC'),
  });

  if (!user) {
    return (
      <div className="max-w-3xl mx-auto px-4 py-16">
        <div className="glass-panel p-8 rounded-2xl border border-amber-500/30 bg-amber-500/5 text-center space-y-4">
          <Lock className="w-10 h-10 text-amber-400 mx-auto" />
          <h1 className="text-xl font-bold text-white font-mono">Authenticated Operator Sign-In Required</h1>
          <p className="text-xs text-slate-300 max-w-lg mx-auto">
            Institutional case workflows, append-only notes, and cryptographic audit trails (`/api/v1/cases`) enforce JWT & RBAC authentication.
          </p>
          <Link
            to="/login"
            className="inline-flex items-center space-x-2 px-5 py-2.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold text-sm"
          >
            <span>Sign In to Case Workspace</span>
          </Link>
        </div>
      </div>
    );
  }

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-border pb-4">
        <div>
          <div className="flex items-center space-x-3">
            <h1 className="text-2xl font-bold font-mono text-white">Persistent Case Management & Decision Replay</h1>
            <span className="px-2.5 py-0.5 rounded-full text-xs font-mono bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
              DB + Hash-Chained Audit Active
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1 font-mono">
            Signed in as <strong>{user.username}</strong> ({user.role}) • Append-only notes & SHA-256 audit chain
          </p>
        </div>

        {/* Quick Create Case */}
        <div className="flex items-center gap-2 font-mono text-xs">
          <input
            type="text"
            value={newAcctId}
            onChange={(e) => setNewAcctId(e.target.value)}
            placeholder="ACCT_000002"
            className="px-2.5 py-1.5 rounded bg-[#080C14] border border-border text-white w-36"
          />
          <button
            onClick={() => createMut.mutate()}
            disabled={createMut.isPending}
            className="px-3 py-1.5 rounded bg-sky-500 hover:bg-sky-400 text-slate-950 font-bold flex items-center gap-1"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>Open Case</span>
          </button>
        </div>
      </div>

      {feedback && (
        <div className="p-3 rounded-lg bg-sky-500/10 border border-sky-500/30 text-xs font-mono text-sky-200 flex items-center gap-2">
          <AlertCircle className="w-4 h-4" />
          <span>{feedback}</span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left Case Inbox */}
        <div className="glass-panel p-4 rounded-xl border border-border space-y-3">
          <h2 className="text-xs font-mono font-bold uppercase text-slate-300">Case Inbox ({casesRes?.total ?? 0})</h2>
          {isLoading ? (
            <div className="text-xs text-slate-400 font-mono py-4">Loading cases...</div>
          ) : (casesRes?.items?.length ?? 0) === 0 ? (
            <div className="text-xs text-slate-400 font-mono py-6">No cases yet. Enter an Account ID above and click Open Case.</div>
          ) : (
            <div className="space-y-2 max-h-[540px] overflow-y-auto">
              {casesRes!.items.map((c) => (
                <button
                  key={c.case_id}
                  onClick={() => setSelectedCaseId(c.case_id)}
                  className={`w-full text-left p-3 rounded-lg border transition-colors font-mono text-xs space-y-1 ${
                    c.case_id === activeId
                      ? 'bg-sky-500/10 border-sky-500/40 text-white'
                      : 'bg-[#080C14] border-border text-slate-300 hover:border-slate-600'
                  }`}
                >
                  <div className="flex justify-between">
                    <span className="font-bold">{c.account_id}</span>
                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-surface border border-border">{c.case_status}</span>
                  </div>
                  <div className="text-[11px] text-slate-400 truncate">{c.case_id}</div>
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Right Case Detail + Audit + Replay */}
        <div className="lg:col-span-2 space-y-5">
          {!caseDetail ? (
            <div className="glass-panel p-12 rounded-xl border border-border text-center text-xs font-mono text-slate-400">
              Select or create a case to manage notes, verification tasks, transitions, and replay verification.
            </div>
          ) : (
            <>
              <div className="glass-panel p-5 rounded-xl border border-border space-y-4">
                <div className="flex flex-wrap justify-between items-start gap-3">
                  <div>
                    <div className="text-xs font-mono text-slate-400">{caseDetail.case_id}</div>
                    <h3 className="text-lg font-bold font-mono text-white">
                      <Link to={`/accounts/${caseDetail.account_id}`} className="hover:text-sky-400">
                        {caseDetail.account_id}
                      </Link>{' '}
                      <span className="text-xs px-2 py-0.5 rounded bg-sky-500/20 text-sky-300 border border-sky-500/30">
                        {caseDetail.case_status}
                      </span>
                    </h3>
                    <p className="text-xs text-slate-300 mt-1">{caseDetail.summary}</p>
                  </div>
                  {replayCheck && (
                    <div
                      className={`px-3 py-1.5 rounded-lg border font-mono text-xs flex items-center gap-1.5 ${
                        replayCheck.determinism_verified
                          ? 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30'
                          : 'bg-red-500/10 text-red-300 border-red-500/30'
                      }`}
                    >
                      <History className="w-4 h-4" />
                      <span>Replay: {replayCheck.determinism_verified ? 'VERIFIED' : 'MISMATCH'}</span>
                    </div>
                  )}
                </div>

                {/* Transition Controls */}
                <div className="p-3 rounded-lg bg-[#080C14] border border-border flex flex-wrap items-center gap-2 font-mono text-xs">
                  <select
                    value={nextStatus}
                    onChange={(e) => setNextStatus(e.target.value as CaseStatus)}
                    className="bg-surface border border-border rounded px-2 py-1 text-white"
                  >
                    <option value="UNDER_REVIEW">UNDER_REVIEW</option>
                    <option value="VERIFICATION_REQUIRED">VERIFICATION_REQUIRED</option>
                    <option value="ESCALATED">ESCALATED</option>
                    <option value="CLOSED">CLOSED</option>
                    <option value="REOPENED">REOPENED</option>
                  </select>
                  <select
                    value={nextDisp}
                    onChange={(e) => setNextDisp(e.target.value as CaseDisposition)}
                    className="bg-surface border border-border rounded px-2 py-1 text-white"
                  >
                    <option value="ENHANCED_MONITORING">ENHANCED_MONITORING</option>
                    <option value="FIU_IND_STR_RECOMMENDED">FIU_IND_STR_RECOMMENDED</option>
                    <option value="FALSE_POSITIVE">FALSE_POSITIVE</option>
                    <option value="CLEARED">CLEARED</option>
                    <option value="UNRESOLVED_DATA_GAP">UNRESOLVED_DATA_GAP</option>
                  </select>
                  <input
                    type="text"
                    value={statusJustif}
                    onChange={(e) => setStatusJustif(e.target.value)}
                    placeholder="Justification note (required on reopen)"
                    className="flex-1 min-w-[180px] bg-surface border border-border rounded px-2.5 py-1 text-white"
                  />
                  <button
                    onClick={() => updateStatusMut.mutate()}
                    className="px-3 py-1 rounded bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold"
                  >
                    Apply Transition
                  </button>
                </div>
              </div>

              {/* Append-Only Notes */}
              <div className="glass-panel p-5 rounded-xl border border-border space-y-3">
                <h4 className="text-xs font-mono font-bold uppercase text-white flex items-center gap-2">
                  <FileCheck2 className="w-4 h-4 text-sky-400" />
                  <span>Append-Only Investigation Notes ({caseDetail.notes.length})</span>
                </h4>
                <div className="space-y-2 max-h-52 overflow-y-auto">
                  {caseDetail.notes.map((n) => (
                    <div key={n.note_id} className="p-2.5 rounded bg-[#080C14] border border-border text-xs font-mono">
                      <div className="flex justify-between text-[11px] text-slate-400">
                        <span>{n.author_username} ({n.author_role}) • {n.note_type}</span>
                        <span>{new Date(n.created_at).toLocaleString()}</span>
                      </div>
                      <p className="text-slate-200 mt-1 font-sans">{n.content}</p>
                    </div>
                  ))}
                </div>
                <div className="flex gap-2">
                  <input
                    type="text"
                    value={noteInput}
                    onChange={(e) => setNoteInput(e.target.value)}
                    placeholder="Add immutable investigator observation..."
                    className="flex-1 px-3 py-1.5 rounded bg-[#080C14] border border-border text-xs text-white"
                  />
                  <button
                    onClick={() => noteInput.trim() && addNoteMut.mutate()}
                    className="px-3 py-1.5 rounded bg-sky-500 text-slate-950 text-xs font-bold flex items-center gap-1"
                  >
                    <Send className="w-3.5 h-3.5" />
                    <span>Append Note</span>
                  </button>
                </div>
              </div>

              {/* Hash-Chained Audit Trail */}
              {auditTrail && (
                <div className="glass-panel p-5 rounded-xl border border-border space-y-2 font-mono text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-bold uppercase text-white flex items-center gap-1.5">
                      <ShieldCheck className="w-4 h-4 text-emerald-400" />
                      Cryptographic Audit Chain ({auditTrail.events.length} case events)
                    </span>
                    <span className={auditTrail.chain_valid ? 'text-emerald-400' : 'text-red-400'}>
                      {auditTrail.chain_valid ? `CHAIN VALID (${auditTrail.global_events_checked} global)` : 'CHAIN BROKEN'}
                    </span>
                  </div>
                  <div className="space-y-1.5 max-h-40 overflow-y-auto">
                    {auditTrail.events.map((ev: any) => (
                      <div key={ev.event_id} className="p-2 rounded bg-[#080C14] border border-border/60 flex justify-between text-[11px]">
                        <span className="text-slate-200">
                          #{ev.seq_no} <strong>{ev.action}</strong> by {ev.actor_id} ({ev.actor_role})
                        </span>
                        <span className="text-slate-500">{String(ev.event_hash).slice(0, 14)}...</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
