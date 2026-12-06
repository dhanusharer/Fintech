import React, { useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  ArrowDownUp,
  ArrowLeftRight,
  ArrowRight,
  ChevronLeft,
  ChevronRight,
  Download,
  GitBranch,
  Network,
  Search,
  X,
} from 'lucide-react';
import { operationsApi, type TransactionRecordItem } from '../services/operationsApi';
import { useWorkspaceStore } from '../stores/workspace-store';
import {
  formatINR,
  formatObservedTimestamp,
  getStatusBadgeClasses,
} from '../utils/confidentiality';
import { EmptyWorkspaceState, PanelSkeleton } from '../components/common/ErrorBoundary';

export const TransactionsPage: React.FC = () => {
  const [searchParams, setSearchParams] = useSearchParams();
  const { setActiveAccountId, pushToast } = useWorkspaceStore();

  const [accountId, setAccountId] = useState(searchParams.get('account_id') || '');
  const [search, setSearch] = useState('');
  const [channel, setChannel] = useState('ALL');
  const [txnType, setTxnType] = useState('ALL');
  const [minAmount, setMinAmount] = useState('');
  const [startDate, setStartDate] = useState('');
  const [endDate, setEndDate] = useState('');
  const [sortBy, setSortBy] = useState<'timestamp' | 'amount'>('timestamp');
  const [sortDesc, setSortDesc] = useState(true);
  const [page, setPage] = useState(1);

  const [selectedTxn, setSelectedTxn] = useState<TransactionRecordItem | null>(null);
  const [selectedIds, setSelectedIds] = useState<Set<string>>(() => new Set());

  const { data, isLoading, isFetching } = useQuery({
    queryKey: ['transactions-explorer', accountId, search, channel, txnType, minAmount, startDate, endDate, sortBy, sortDesc, page],
    queryFn: ({ signal }) =>
      operationsApi.getTransactions(
        {
          account_id: accountId.trim() || undefined,
          search: search.trim() || undefined,
          channel,
          txn_type: txnType,
          min_amount: minAmount ? Number(minAmount) : undefined,
          start_date: startDate || undefined,
          end_date: endDate || undefined,
          sort_by: sortBy,
          sort_desc: sortDesc,
          page,
          page_size: 25,
        },
        signal
      ),
    staleTime: 25000,
  });

  const handleExportCsv = () => {
    const rows = (data?.items || []).filter((r) => selectedIds.size === 0 || selectedIds.has(r.transaction_id));
    if (rows.length === 0) return;
    const header = [
      'transaction_id',
      'source_account',
      'destination_account',
      'direction_status',
      'amount_inr',
      'timestamp',
      'channel',
      'branch',
      'evidence_status',
      'dataset_source',
    ];
    const csvLines = [
      header.join(','),
      ...rows.map((r) =>
        [
          r.transaction_id,
          r.source_account,
          r.destination_account,
          r.direction_status,
          r.amount,
          r.timestamp,
          r.channel,
          `"${r.branch_label}"`,
          `"${r.evidence_status}"`,
          r.dataset_source,
        ].join(',')
      ),
    ];
    const blob = new Blob([csvLines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `MULEX_Transactions_${accountId || 'TopQueue'}_p${page}.csv`;
    a.click();
    URL.revokeObjectURL(url);
    pushToast({ tone: 'success', title: 'Transactions exported', detail: `Exported ${rows.length} verified records to CSV.` });
  };

  return (
    <div className="w-full space-y-4">
      {/* Header & Filters */}
      <div className="mulex-card p-5 bg-white space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="font-mono text-[11px] uppercase tracking-[0.06em] text-[#ff3d00]">
              Verified Ledger Inspection
            </div>
            <h1 className="text-[28px] leading-[1.12] heading-tight mt-0.5">Transaction Explorer</h1>
            <p className="text-[13px] text-[#60646c] mt-1">
              {data?.scope_note ||
                'Inspect underlying payment transfers with exact Source → Destination resolution and raw source provenance.'}
            </p>
          </div>
          <button
            type="button"
            onClick={handleExportCsv}
            disabled={!data?.items?.length}
            className="mulex-btn-secondary h-9 px-3.5 text-[12.5px] disabled:opacity-45"
          >
            <Download className="w-4 h-4" />
            <span>{selectedIds.size > 0 ? `Export Selected (${selectedIds.size})` : 'Export Page CSV'}</span>
          </button>
        </div>

        {/* Filter Bar */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7 gap-2.5">
          <div className="flex items-center h-[36px] px-2.5 rounded-[9px] bg-[#f3f3f7] border border-[#e3e6ed] focus-within:bg-white focus-within:border-[#ff3d00]">
            <Search className="w-3.5 h-3.5 text-[#6f737b] mr-1.5" />
            <input
              type="text"
              value={accountId}
              onChange={(e) => {
                setAccountId(e.target.value);
                setPage(1);
                if (e.target.value.trim()) setSearchParams({ account_id: e.target.value.trim() });
                else setSearchParams({});
              }}
              placeholder="Account ID (ACCT_...)"
              className="w-full bg-transparent mono-id text-[#15191e] placeholder-[#6f737b] focus:outline-none"
            />
          </div>

          <input
            type="text"
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            placeholder="Search Txn ID or CP..."
            className="h-[36px] px-3 rounded-[9px] bg-white border border-[#e3e6ed] text-[12.5px] text-[#15191e] focus:outline-none focus:border-[#ff3d00]"
          />

          <select
            value={channel}
            onChange={(e) => {
              setChannel(e.target.value);
              setPage(1);
            }}
            className="h-[36px] px-2.5 rounded-[9px] bg-white border border-[#e3e6ed] text-[12.5px] text-[#15191e]"
          >
            <option value="ALL">All Channels</option>
            {(data?.available_channels || []).map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>

          <select
            value={txnType}
            onChange={(e) => {
              setTxnType(e.target.value);
              setPage(1);
            }}
            className="h-[36px] px-2.5 rounded-[9px] bg-white border border-[#e3e6ed] text-[12.5px] text-[#15191e]"
          >
            <option value="ALL">Debit & Credit</option>
            <option value="D">Debit (Outbound)</option>
            <option value="C">Credit (Inbound)</option>
          </select>

          <input
            type="number"
            min={0}
            value={minAmount}
            onChange={(e) => {
              setMinAmount(e.target.value);
              setPage(1);
            }}
            placeholder="Min INR..."
            className="h-[36px] px-2.5 rounded-[9px] bg-white border border-[#e3e6ed] text-[12.5px] text-[#15191e]"
          />

          <input
            type="date"
            value={startDate}
            onChange={(e) => {
              setStartDate(e.target.value);
              setPage(1);
            }}
            aria-label="Start date"
            className="h-[36px] px-2.5 rounded-[9px] bg-white border border-[#e3e6ed] font-mono text-[11.5px] text-[#15191e]"
          />

          <input
            type="date"
            value={endDate}
            onChange={(e) => {
              setEndDate(e.target.value);
              setPage(1);
            }}
            aria-label="End date"
            className="h-[36px] px-2.5 rounded-[9px] bg-white border border-[#e3e6ed] font-mono text-[11.5px] text-[#15191e]"
          />
        </div>
      </div>

      {/* Table */}
      {isLoading ? (
        <PanelSkeleton rows={10} />
      ) : (data?.items?.length ?? 0) === 0 ? (
        <EmptyWorkspaceState
          icon={<ArrowLeftRight className="w-5 h-5" />}
          title="No transaction records matched"
          description="Try clearing the date range, channel filter, or entering a valid ACCT_ identifier."
        />
      ) : (
        <div className="mulex-card overflow-hidden bg-white">
          <div className="px-4 py-2.5 border-b border-[#e3e6ed] bg-[#fcfcfd] flex items-center justify-between text-[12px] text-[#60646c]">
            <div>
              <strong className="text-[#15191e] font-medium">{data!.total.toLocaleString()}</strong> verified records
              {isFetching && <span className="ml-2 font-mono text-[#ff3d00]">Loading...</span>}
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  if (sortBy === 'timestamp') setSortDesc((v) => !v);
                  else {
                    setSortBy('timestamp');
                    setSortDesc(true);
                  }
                }}
                className={`px-2 py-1 rounded-[7px] border text-[11.5px] inline-flex items-center gap-1 ${
                  sortBy === 'timestamp' ? 'bg-[#15191e] text-white border-[#15191e]' : 'bg-white border-[#e3e6ed] text-[#60646c]'
                }`}
              >
                <ArrowDownUp className="w-3 h-3" /> Date
              </button>
              <button
                type="button"
                onClick={() => {
                  if (sortBy === 'amount') setSortDesc((v) => !v);
                  else {
                    setSortBy('amount');
                    setSortDesc(true);
                  }
                }}
                className={`px-2 py-1 rounded-[7px] border text-[11.5px] inline-flex items-center gap-1 ${
                  sortBy === 'amount' ? 'bg-[#15191e] text-white border-[#15191e]' : 'bg-white border-[#e3e6ed] text-[#60646c]'
                }`}
              >
                <ArrowDownUp className="w-3 h-3" /> Amount
              </button>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead className="bg-[#f3f3f7] border-b border-[#e3e6ed] font-mono text-[10px] uppercase text-[#60646c]">
                <tr>
                  <th className="py-2.5 px-3 w-8" />
                  <th className="py-2.5 px-3">Transaction ID</th>
                  <th className="py-2.5 px-3">Source (Debit) → Destination (Credit)</th>
                  <th className="py-2.5 px-3 text-right">Amount</th>
                  <th className="py-2.5 px-3">Timestamp</th>
                  <th className="py-2.5 px-3">Channel</th>
                  <th className="py-2.5 px-3">Evidence Status</th>
                  <th className="py-2.5 px-3 text-right">Graph / Flow</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#e3e6ed] text-[12.5px]">
                {data!.items.map((tx) => {
                  const checked = selectedIds.has(tx.transaction_id);
                  return (
                    <tr
                      key={tx.transaction_id}
                      onClick={() => setSelectedTxn(tx)}
                      className={`cursor-pointer hover:bg-[#f3f3f7]/70 transition-colors ${
                        selectedTxn?.transaction_id === tx.transaction_id ? 'bg-[#fff3ef]/60' : ''
                      }`}
                    >
                      <td className="py-2.5 px-3" onClick={(e) => e.stopPropagation()}>
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => {
                            const next = new Set(selectedIds);
                            if (checked) next.delete(tx.transaction_id);
                            else next.add(tx.transaction_id);
                            setSelectedIds(next);
                          }}
                          className="accent-[#ff3d00]"
                        />
                      </td>
                      <td className="py-2.5 px-3 mono-id font-bold text-[#15191e]">{tx.transaction_id}</td>
                      <td className="py-2.5 px-3">
                        <div className="flex items-center gap-1.5 flex-wrap mono-id text-[11px]">
                          <span className="text-[#15191e] font-bold">{tx.source_account}</span>
                          <ArrowRight className="w-3 h-3 text-[#ff3d00]" />
                          <span className="text-[#15191e]">{tx.destination_account}</span>
                        </div>
                        <div className="text-[10.5px] text-[#6f737b] mt-0.5">{tx.branch_label}</div>
                      </td>
                      <td className="py-2.5 px-3 font-mono font-bold text-right text-[#15191e]">
                        {formatINR(tx.amount)}
                      </td>
                      <td className="py-2.5 px-3 font-mono text-[11px] text-[#60646c]">
                        {formatObservedTimestamp(tx.timestamp)}
                      </td>
                      <td className="py-2.5 px-3">
                        <span className="px-2 py-0.5 rounded bg-[#f3f3f7] border border-[#e3e6ed] font-mono text-[10.5px] text-[#15191e]">
                          {tx.channel}
                        </span>
                      </td>
                      <td className="py-2.5 px-3">
                        <span className={`px-2 py-0.5 rounded-[6px] text-[11px] font-medium ${getStatusBadgeClasses(tx.evidence_status)}`}>
                          {tx.evidence_status}
                        </span>
                      </td>
                      <td className="py-2.5 px-3 text-right" onClick={(e) => e.stopPropagation()}>
                        <div className="inline-flex items-center gap-1">
                          <Link
                            to={`/graph/${tx.account_id}`}
                            onClick={() => setActiveAccountId(tx.account_id)}
                            className="p-1.5 rounded-[7px] bg-[#000710] text-white hover:bg-[#ff3d00]"
                            title="Open Graph Relationship"
                          >
                            <Network className="w-3.5 h-3.5" />
                          </Link>
                          <Link
                            to={`/money-flow/${tx.account_id}`}
                            onClick={() => setActiveAccountId(tx.account_id)}
                            className="p-1.5 rounded-[7px] bg-white border border-[#e3e6ed] text-[#15191e] hover:border-[#ff3d00] hover:text-[#ff3d00]"
                            title="Trace Money Flow"
                          >
                            <GitBranch className="w-3.5 h-3.5" />
                          </Link>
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
              Page {data!.page} / {Math.max(1, data!.total_pages)}
            </span>
            <button
              type="button"
              disabled={page >= data!.total_pages}
              onClick={() => setPage((p) => p + 1)}
              className="mulex-btn-secondary h-8.5 py-1.5 px-3 text-[12px] disabled:opacity-40"
            >
              Next <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      )}

      {/* Slide-Over Transaction Detail Drawer (Normalized + Actual Raw Source Fields) */}
      {selectedTxn && (
        <div className="fixed inset-0 z-50 flex justify-end">
          <div className="fixed inset-0 bg-[#000710]/40" onClick={() => setSelectedTxn(null)} />
          <aside className="relative z-10 w-full max-w-lg bg-white h-full border-l border-[#e3e6ed] shadow-2xl flex flex-col overflow-hidden">
            <div className="px-5 py-4 border-b border-[#e3e6ed] flex items-center justify-between bg-[#fcfcfd]">
              <div>
                <div className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#ff3d00]">
                  Transaction Evidence Record
                </div>
                <div className="mono-id text-[15px] font-bold text-[#15191e] mt-0.5">{selectedTxn.transaction_id}</div>
              </div>
              <button
                type="button"
                onClick={() => setSelectedTxn(null)}
                className="p-1.5 rounded-lg text-[#60646c] hover:bg-[#f3f3f7]"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-5 space-y-5">
              {/* Source -> Destination Visual */}
              <div className="p-4 rounded-[12px] bg-[#000710] text-[#fcfcfd] space-y-2">
                <div className="font-mono text-[10px] uppercase text-[#ff5900]">
                  Resolved Transfer Direction ({selectedTxn.direction_status})
                </div>
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-[10.5px] text-[#8b8d98]">SOURCE (SENDER)</div>
                    <div className="mono-id font-bold text-white">{selectedTxn.source_account}</div>
                  </div>
                  <ArrowRight className="w-5 h-5 text-[#ff3d00] flex-shrink-0" />
                  <div className="text-right">
                    <div className="text-[10.5px] text-[#8b8d98]">DESTINATION (RECEIVER)</div>
                    <div className="mono-id font-bold text-white">{selectedTxn.destination_account}</div>
                  </div>
                </div>
                <div className="pt-2 border-t border-[#182232] flex items-center justify-between">
                  <span className="font-mono text-[18px] font-bold text-[#ff5900]">{formatINR(selectedTxn.amount)}</span>
                  <span className="font-mono text-[11px] text-[#b9bbc6]">{selectedTxn.channel}</span>
                </div>
              </div>

              {/* Normalized Attributes */}
              <div className="divide-y divide-[#e3e6ed] text-[12.5px]">
                {[
                  ['Timestamp', formatObservedTimestamp(selectedTxn.timestamp)],
                  ['Currency', selectedTxn.currency],
                  ['Ledger Sign / Type', `${selectedTxn.txn_type} (${selectedTxn.signed_amount})`],
                  ['MCC Code', selectedTxn.mcc_code || '—'],
                  ['Branch Context', selectedTxn.branch_label],
                  ['Evidence Status', selectedTxn.evidence_status],
                  ['Related Case', selectedTxn.related_case_id || 'None opened yet'],
                  ['Source Dataset', selectedTxn.dataset_source],
                ].map(([k, v]) => (
                  <div key={k} className="py-2 flex justify-between gap-3">
                    <span className="text-[#60646c]">{k}</span>
                    <span className="font-mono text-[11.5px] text-[#15191e] text-right">{v}</span>
                  </div>
                ))}
              </div>

              {selectedTxn.negative_posting_class && (
                <div className="p-3 rounded-[10px] bg-amber-50 border border-amber-200 text-[12px] text-amber-900">
                  <strong>Negative Posting Semantics:</strong> {selectedTxn.negative_posting_class}
                </div>
              )}

              {/* Raw Source Record */}
              <div className="space-y-1.5">
                <div className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#6f737b]">
                  Raw Source Fields (Parquet Record)
                </div>
                <pre className="p-3.5 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed] font-mono text-[11px] text-[#15191e] overflow-x-auto">
                  {JSON.stringify(selectedTxn.raw_record, null, 2)}
                </pre>
              </div>
            </div>

            <div className="p-4 border-t border-[#e3e6ed] bg-[#fcfcfd] grid grid-cols-2 gap-2">
              <Link
                to={`/graph/${selectedTxn.account_id}`}
                onClick={() => setActiveAccountId(selectedTxn.account_id)}
                className="mulex-btn-primary h-9 text-[12.5px]"
              >
                <Network className="w-4 h-4" />
                <span>Inspect in Graph</span>
              </Link>
              <Link
                to={`/money-flow/${selectedTxn.account_id}`}
                onClick={() => setActiveAccountId(selectedTxn.account_id)}
                className="mulex-btn-secondary h-9 text-[12.5px]"
              >
                <GitBranch className="w-4 h-4 text-[#ff3d00]" />
                <span>Trace Flow Path</span>
              </Link>
            </div>
          </aside>
        </div>
      )}
    </div>
  );
};
