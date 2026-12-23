import React, { useState } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { FileCheck2, Lock, Plus, Send, CheckCircle2 } from 'lucide-react';
import { Link } from 'react-router-dom';
import { apiClient } from '../../api/client';
import { useAuthStore } from '../../stores/auth-store';

interface CaseNotesViewProps {
  accountId: string;
}

export const CaseNotesView: React.FC<CaseNotesViewProps> = ({ accountId }) => {
  const queryClient = useQueryClient();
  const { user } = useAuthStore();
  const [noteText, setNoteText] = useState('');

  const { data: caseList } = useQuery({
    queryKey: ['account-cases', accountId, user?.user_id],
    queryFn: () => apiClient.listCases({ account_id: accountId, page: 1, page_size: 5 }),
    enabled: !!user && !!accountId,
  });

  const activeCaseSummary = caseList?.items?.[0];

  const { data: caseDetail } = useQuery({
    queryKey: ['case-detail', activeCaseSummary?.case_id],
    queryFn: () => apiClient.getCaseDetail(activeCaseSummary!.case_id),
    enabled: !!user && !!activeCaseSummary?.case_id,
  });

  const createCaseMut = useMutation({
    mutationFn: () =>
      apiClient.createCase({
        account_id: accountId,
        priority_tier: 'P2_HIGH',
        initial_note: noteText.trim() || 'Initiated case from Account Dossier.',
      }),
    onSuccess: () => {
      setNoteText('');
      queryClient.invalidateQueries({ queryKey: ['account-cases', accountId] });
      queryClient.invalidateQueries({ queryKey: ['cases-list'] });
    },
  });

  const addNoteMut = useMutation({
    mutationFn: () => apiClient.addCaseNote(activeCaseSummary!.case_id, noteText.trim(), [accountId]),
    onSuccess: () => {
      setNoteText('');
      queryClient.invalidateQueries({ queryKey: ['case-detail', activeCaseSummary?.case_id] });
    },
  });

  if (!user) {
    return (
      <div className="glass-panel p-8 rounded-xl border border-amber-500/30 bg-amber-500/5 text-center space-y-3">
        <Lock className="w-8 h-8 text-amber-400 mx-auto" />
        <h3 className="text-sm font-mono font-bold text-white uppercase">Operator Sign-In Required for Persistent Case Audit Notes</h3>
        <p className="text-xs text-slate-300 max-w-lg mx-auto">
          Browser `localStorage` drafts have been retired for statutory compliance. Sign in to create persistent, hash-chained investigation notes for {accountId}.
        </p>
        <Link to="/login" className="inline-block px-4 py-2 rounded-lg bg-sky-500 text-slate-950 text-xs font-bold">
          Sign In
        </Link>
      </div>
    );
  }

  return (
    <div className="glass-panel p-6 rounded-xl border border-border space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center space-x-2">
          <FileCheck2 className="w-5 h-5 text-emerald-400" />
          <h3 className="text-sm font-mono font-bold text-white uppercase">
            Persistent Case Notes & Audit ({activeCaseSummary ? activeCaseSummary.case_id : 'No Case Opened'})
          </h3>
        </div>
        {activeCaseSummary && (
          <Link to="/cases" className="text-xs font-mono text-sky-400 hover:underline flex items-center gap-1">
            <CheckCircle2 className="w-3.5 h-3.5" />
            <span>Open Full Case Workspace ({activeCaseSummary.case_status})</span>
          </Link>
        )}
      </div>

      {caseDetail && caseDetail.notes.length > 0 && (
        <div className="space-y-2">
          {caseDetail.notes.map((n) => (
            <div key={n.note_id} className="p-3 rounded-lg bg-[#080C14] border border-border text-xs">
              <div className="flex justify-between font-mono text-[11px] text-slate-400 mb-1">
                <span>{n.author_username} ({n.author_role}) • {n.note_type}</span>
                <span>{new Date(n.created_at).toLocaleString()}</span>
              </div>
              <p className="text-slate-200">{n.content}</p>
            </div>
          ))}
        </div>
      )}

      <div className="flex flex-col sm:flex-row gap-2">
        <input
          type="text"
          value={noteText}
          onChange={(e) => setNoteText(e.target.value)}
          placeholder={
            activeCaseSummary
              ? 'Append immutable observation to persistent audit trail...'
              : 'Enter initial finding to open persistent case for this account...'
          }
          className="flex-1 px-3 py-2 rounded-lg bg-[#080C14] border border-border text-xs text-white"
        />
        {activeCaseSummary ? (
          <button
            onClick={() => noteText.trim() && addNoteMut.mutate()}
            className="px-4 py-2 rounded-lg bg-sky-500 text-slate-950 font-bold text-xs flex items-center justify-center gap-1.5"
          >
            <Send className="w-3.5 h-3.5" />
            <span>Append Note</span>
          </button>
        ) : (
          <button
            onClick={() => createCaseMut.mutate()}
            className="px-4 py-2 rounded-lg bg-emerald-500 text-slate-950 font-bold text-xs flex items-center justify-center gap-1.5"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>Initiate Case & Replay Snapshot</span>
          </button>
        )}
      </div>
    </div>
  );
};
