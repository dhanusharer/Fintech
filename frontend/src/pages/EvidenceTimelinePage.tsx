import React, { useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { useMutation, useQuery } from '@tanstack/react-query';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ReferenceArea,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  ArrowRight,
  Clock,
  FilePlus2,
  GitBranch,
  Network,
  Sparkles,
} from 'lucide-react';
import { operationsApi } from '../services/operationsApi';
import { useAuthStore } from '../stores/auth-store';
import { useWorkspaceStore } from '../stores/workspace-store';
import { formatINR, formatObservedTimestamp } from '../utils/confidentiality';
import { EmptyWorkspaceState, PanelSkeleton } from '../components/common/ErrorBoundary';

export const EvidenceTimelinePage: React.FC = () => {
  const { id } = useParams<{ id?: string }>();
  const navigate = useNavigate();
  const { user } = useAuthStore();
  const { activeAccountId, setActiveAccountId, pushToast } = useWorkspaceStore();
  const accountId = id || activeAccountId || 'ACCT_097111';

  const [acctInput, setAcctInput] = useState(accountId);
  const [frequency, setFrequency] = useState<'daily' | 'weekly'>('daily');
  const [expandedMotifId, setExpandedMotifId] = useState<string | null>(null);

  useEffect(() => {
    setAcctInput(accountId);
    if (id && id !== activeAccountId) setActiveAccountId(id);
  }, [id, accountId, activeAccountId, setActiveAccountId]);

  const { data: timeline, isLoading: loadingTl } = useQuery({
    queryKey: ['evidence-timeline', accountId, frequency],
    queryFn: ({ signal }) => operationsApi.getAccountTimeline(accountId, { frequency }, signal),
    enabled: Boolean(accountId),
  });

  const { data: motifs } = useQuery({
    queryKey: ['evidence-motifs', accountId],
    queryFn: ({ signal }) =>
      operationsApi.getAccountMotifs(accountId, signal, { max_events: 5000, motifs_limit: 20, episodes_limit: 10 }),
    enabled: Boolean(accountId && timeline),
  });

  const { data: txns } = useQuery({
    queryKey: ['timeline-txns', accountId],
    queryFn: ({ signal }) => operationsApi.getTransactions({ account_id: accountId, page: 1, page_size: 40 }, signal),
    enabled: Boolean(accountId),
  });

  const { data: acctCases } = useQuery({
    queryKey: ['timeline-cases', accountId],
    queryFn: () => operationsApi.listCases({ account_id: accountId, page: 1, page_size: 3 }),
    enabled: Boolean(user && accountId),
  });

  const attachEvidenceMutation = useMutation({
    mutationFn: ({ caseId, text, refs }: { caseId: string; text: string; refs: string[] }) =>
      operationsApi.addCaseNote(caseId, text, refs),
    onSuccess: () => {
      pushToast({ tone: 'success', title: 'Evidence appended to case', detail: 'Recorded in immutable investigator audit trail.' });
    },
    onError: (err: any) => {
      pushToast({ tone: 'error', title: 'Could not attach evidence', detail: err?.response?.data?.detail || 'Sign in first.' });
    },
  });

  const activeCase = acctCases?.items?.[0] || null;
  const chartData = (timeline?.buckets || []).map((b) => ({
    period: b.date?.slice(0, 10) || '',
    credits: Math.round(b.credit_amount || 0),
    debits: Math.round(b.debit_amount || 0),
    txns: (b.credit_count || 0) + (b.debit_count || 0),
  }));
  const candWin = timeline?.candidate_window || null;

  return (
    <div className="w-full space-y-4">
      {/* Header */}
      <div className="mulex-card p-5 bg-white flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div>
          <div className="font-mono text-[11px] uppercase tracking-[0.06em] text-[#ff3d00]">
            TimelineLocalizer • Chronological Forensic View
          </div>
          <h1 className="text-[28px] leading-[1.12] heading-tight mt-0.5">Evidence Timeline</h1>
          <p className="text-[13px] text-[#60646c] mt-1">
            Chronological account credits, debits, candidate burst windows, and deterministic temporal motifs for{' '}
            <span className="mono-id font-bold text-[#15191e]">{accountId}</span>. Original timestamp precision is preserved.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              const clean = acctInput.trim().toUpperCase();
              if (clean) {
                setActiveAccountId(clean);
                navigate(`/timeline/${clean}`);
              }
            }}
            className="flex items-center h-[36px] rounded-[9px] bg-[#f3f3f7] border border-[#e3e6ed] px-2.5 gap-1.5"
          >
            <Clock className="w-3.5 h-3.5 text-[#ff3d00]" />
            <input
              type="text"
              value={acctInput}
              onChange={(e) => setAcctInput(e.target.value)}
              className="w-28 bg-transparent mono-id text-[#15191e] focus:outline-none"
            />
            <button type="submit" className="px-2 py-0.5 rounded-[6px] bg-[#15191e] text-white text-[11px] font-medium">
              Load
            </button>
          </form>

          <div className="flex items-center rounded-[9px] bg-[#f3f3f7] border border-[#e3e6ed] p-0.5">
            {(['daily', 'weekly'] as const).map((f) => (
              <button
                key={f}
                type="button"
                onClick={() => setFrequency(f)}
                className={`px-3 py-1 rounded-[7px] text-[12px] capitalize ${
                  frequency === f ? 'bg-white text-[#15191e] font-medium shadow-form-lift' : 'text-[#60646c]'
                }`}
              >
                {f}
              </button>
            ))}
          </div>

          <Link to={`/graph/${accountId}`} className="mulex-btn-primary h-[36px] px-3 text-[12px]">
            <Network className="w-3.5 h-3.5" />
            <span>Graph</span>
          </Link>
          <Link to={`/money-flow/${accountId}`} className="mulex-btn-secondary h-[36px] px-3 text-[12px]">
            <GitBranch className="w-3.5 h-3.5 text-[#ff3d00]" />
            <span>Money Flow</span>
          </Link>
        </div>
      </div>

      {/* Main Temporal Activity Chart + Candidate Anomaly Windows */}
      {loadingTl ? (
        <PanelSkeleton rows={6} />
      ) : chartData.length === 0 ? (
        <EmptyWorkspaceState
          icon={<Clock className="w-5 h-5" />}
          title="No timeline buckets found for this account"
          description="Select an active account from the review queue to inspect its transaction timeline."
        />
      ) : (
        <section className="mulex-card p-5 bg-white space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-[16px] heading-tight">Chronological Credit vs. Debit Volume ({frequency})</h2>
              <p className="text-[12px] text-[#60646c]">
                Shaded orange bands indicate candidate localized burst windows proposed by TimelineLocalizer
              </p>
            </div>
            <div className="flex items-center gap-4 text-[11.5px]">
              <span className="flex items-center gap-1.5 text-[#15191e]">
                <span className="w-2.5 h-2.5 rounded-sm bg-[#15191e]" /> Credits (Inflow)
              </span>
              <span className="flex items-center gap-1.5 text-[#ff3d00]">
                <span className="w-2.5 h-2.5 rounded-sm bg-[#ff3d00]" /> Debits (Outflow)
              </span>
            </div>
          </div>

          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e3e6ed" />
                <XAxis dataKey="period" tick={{ fontSize: 10, fill: '#60646c', fontFamily: 'Space Mono' }} />
                <YAxis tick={{ fontSize: 10.5, fill: '#60646c' }} />
                <Tooltip
                  formatter={(val: any) => formatINR(Number(val))}
                  contentStyle={{
                    backgroundColor: '#ffffff',
                    borderColor: '#e3e6ed',
                    borderRadius: '10px',
                    fontSize: '12px',
                  }}
                />
                {candWin && (
                  <ReferenceArea
                    x1={candWin.start_date?.slice(0, 10)}
                    x2={candWin.end_date?.slice(0, 10)}
                    fill="#ff3d00"
                    fillOpacity={0.12}
                  />
                )}
                <Bar dataKey="credits" name="Credits (INR)" fill="#15191e" radius={[3, 3, 0, 0]} />
                <Bar dataKey="debits" name="Debits (INR)" fill="#ff3d00" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          {candWin && (
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2.5 pt-2 border-t border-[#e3e6ed]">
              <div className="p-3 rounded-[10px] bg-[#fff3ef] border border-[#ff3d00]/25 space-y-1">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-[10px] uppercase text-[#d93400]">
                    Candidate Burst Window ({candWin.window_type})
                  </span>
                  <span className="font-mono text-[10.5px] text-[#15191e]">
                    {candWin.burst_transaction_count} txns • {candWin.duration_days}d
                  </span>
                </div>
                <div className="mono-id font-bold text-[#15191e]">
                  {candWin.start_date?.slice(0, 10)} → {candWin.end_date?.slice(0, 10)}
                </div>
                <div className="text-[11.5px] text-[#60646c]">
                  Burst volume: <strong className="font-mono text-[#15191e]">{formatINR(candWin.burst_volume)}</strong>
                </div>
                <div className="text-[11.5px] text-[#60646c]">
                  Detection method: <span className="font-mono">{candWin.detection_method}</span>
                </div>
              </div>
            </div>
          )}
        </section>
      )}

      {/* Lower Split: Temporal Motifs + Chronological Transaction Events */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {/* Deterministic Temporal Motifs (5 cols) */}
        <section className="xl:col-span-5 mulex-card p-5 bg-white space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-[16px] heading-tight">Detected Temporal Motifs</h2>
              <p className="text-[12px] text-[#60646c]">
                Deterministic sequences (rapid pass-through, fan-in/fan-out, dormancy bursts)
              </p>
            </div>
            <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-[#f3f3f7] border border-[#e3e6ed]">
              {motifs?.motifs?.length ?? 0} motifs
            </span>
          </div>

          {(motifs?.motifs?.length ?? 0) === 0 ? (
            <div className="p-4 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed] text-[12.5px] text-[#60646c]">
              No discrete motif instances triggered within the bounded scan slice for {accountId}.
            </div>
          ) : (
            <div className="space-y-2 max-h-[420px] overflow-y-auto">
              {motifs!.motifs.map((m) => {
                const open = expandedMotifId === m.motif_id;
                return (
                  <div key={m.motif_id} className="p-3 rounded-[10px] border border-[#e3e6ed] bg-[#fcfcfd] space-y-2">
                    <button
                      type="button"
                      onClick={() => setExpandedMotifId(open ? null : m.motif_id)}
                      className="w-full text-left flex items-start justify-between gap-2"
                    >
                      <div>
                        <div className="flex items-center gap-1.5">
                          <Sparkles className="w-3.5 h-3.5 text-[#ff3d00]" />
                          <span className="text-[13px] font-medium text-[#15191e]">
                            {String(m.motif_type).replace(/_/g, ' ')}
                          </span>
                        </div>
                        <div className="font-mono text-[10.5px] text-[#60646c] mt-0.5">
                          {formatObservedTimestamp(m.window_start)} → {formatObservedTimestamp(m.window_end)}
                        </div>
                      </div>
                      <span className="font-mono text-[11px] text-[#ff3d00] flex-shrink-0">
                        {open ? 'Hide' : 'Inspect'}
                      </span>
                    </button>

                    {open && (
                      <div className="pt-2 border-t border-[#e3e6ed] space-y-2 text-[12px]">
                        <div className="text-[#60646c]">
                          Rule <span className="font-mono text-[#15191e]">{m.rule_id}</span> • {m.transaction_count} txns •
                          Inflow {formatINR(m.total_inflow)} / Outflow {formatINR(m.total_outflow)}
                        </div>
                        {m.limitations && m.limitations.length > 0 && (
                          <div className="text-[11.5px] text-[#6f737b]">{m.limitations[0]}</div>
                        )}
                        <div className="font-mono text-[10.5px] text-[#6f737b] break-all">
                          Supporting Txns ({m.supporting_transaction_ids?.length || 0}):{' '}
                          {(m.supporting_transaction_ids || []).slice(0, 5).join(', ')}
                        </div>
                        <div className="flex items-center gap-2 pt-1">
                          <Link
                            to={`/graph/${accountId}`}
                            className="px-2.5 py-1 rounded-[7px] bg-[#000710] text-white text-[11px] font-medium"
                          >
                            Highlight in Graph
                          </Link>
                          {activeCase && (
                            <button
                              type="button"
                              onClick={() =>
                                attachEvidenceMutation.mutate({
                                  caseId: activeCase.case_id,
                                  text: `Timeline motif attached: ${m.motif_type} (${m.window_start} to ${m.window_end}) — rule ${m.rule_id}, ${m.transaction_count} txns.`,
                                  refs: (m.supporting_transaction_ids || []).slice(0, 5),
                                })
                              }
                              className="px-2.5 py-1 rounded-[7px] bg-[#fff3ef] border border-[#ff3d00]/25 text-[#d93400] text-[11px] font-medium inline-flex items-center gap-1"
                            >
                              <FilePlus2 className="w-3 h-3" /> Add to Case
                            </button>
                          )}
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* Chronological Transaction Event Stream (7 cols) */}
        <section className="xl:col-span-7 mulex-card p-5 bg-white space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-[16px] heading-tight">Chronological Account Event Stream</h2>
              <p className="text-[12px] text-[#60646c]">Actual transaction timestamps with exact direction and source provenance</p>
            </div>
            <Link to={`/transactions?account_id=${accountId}`} className="text-[12.5px] text-[#ff3d00] font-medium hover:underline">
              Full Ledger →
            </Link>
          </div>

          <div className="divide-y divide-[#e3e6ed] max-h-[420px] overflow-y-auto">
            {(txns?.items || []).map((tx) => (
              <div key={tx.transaction_id} className="py-2.5 flex flex-wrap items-center justify-between gap-2 text-[12.5px]">
                <div className="space-y-0.5 min-w-0">
                  <div className="flex items-center gap-1.5 flex-wrap">
                    <span className="font-mono text-[10.5px] text-[#6f737b]">
                      {formatObservedTimestamp(tx.timestamp)}
                    </span>
                    <span className="px-1.5 py-0.5 rounded bg-[#f3f3f7] border border-[#e3e6ed] font-mono text-[10px] text-[#15191e]">
                      {tx.channel}
                    </span>
                    <span className="mono-id text-[10.5px] text-[#60646c]">{tx.transaction_id}</span>
                  </div>
                  <div className="flex items-center gap-1.5 mono-id text-[11.5px] text-[#15191e]">
                    <span className="font-bold">{tx.source_account}</span>
                    <ArrowRight className="w-3 h-3 text-[#ff3d00]" />
                    <span>{tx.destination_account}</span>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <span className="font-mono font-bold text-[#15191e]">{formatINR(tx.amount)}</span>
                  {activeCase && (
                    <button
                      type="button"
                      onClick={() =>
                        attachEvidenceMutation.mutate({
                          caseId: activeCase.case_id,
                          text: `Transaction evidence referenced: ${tx.transaction_id} (${tx.source_account} -> ${tx.destination_account}, ${formatINR(tx.amount)} via ${tx.channel} on ${tx.timestamp}).`,
                          refs: [tx.transaction_id],
                        })
                      }
                      title="Add transaction reference to active case"
                      className="p-1.5 rounded-[7px] bg-[#f3f3f7] hover:bg-[#fff3ef] text-[#60646c] hover:text-[#ff3d00]"
                    >
                      <FilePlus2 className="w-3.5 h-3.5" />
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
};
