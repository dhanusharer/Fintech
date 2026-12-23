import React, { useState, useMemo, useEffect } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  CartesianGrid,
  ReferenceArea,
  ComposedChart,
} from 'recharts';
import {
  Clock,
  TrendingUp,
  TrendingDown,
  AlertTriangle,
  Calendar,
  Filter,
  ArrowDownRight,
  ArrowUpRight,
  Activity,
  Layers,
  Info,
  GitBranch,
  X,
} from 'lucide-react';
import type {
  TimelineResponse,
  TimelineBucket,
  AnomalyCandidateWindow,
  TimelineMotifFocus,
} from '../../types';
import { formatINR } from '../../utils/formatters';

interface Props {
  timeline: TimelineResponse;
  frequency?: 'daily' | 'weekly';
  onFrequencyChange?: (freq: 'daily' | 'weekly') => void;
  highlightedMotif?: TimelineMotifFocus | null;
  onClearHighlightedMotif?: () => void;
}

export function resolveHighlightBucketBounds(
  buckets: Array<{ date: string }>,
  windowStart: string,
  windowEnd: string
): { startStr: string; endStr: string } | null {
  if (!buckets || buckets.length === 0 || !windowStart || !windowEnd) return null;
  const targetStart = windowStart.split('T')[0];
  const targetEnd = windowEnd.split('T')[0];
  const sortedDates = buckets.map((b) => b.date).sort((a, b) => a.localeCompare(b));

  // Clamp/snap onto existing chronological bucket keys so Recharts categorical XAxis renders ReferenceArea
  const overlapping = sortedDates.filter((d) => d >= targetStart && d <= targetEnd);
  if (overlapping.length > 0) {
    return {
      startStr: overlapping[0],
      endStr: overlapping[overlapping.length - 1],
    };
  }

  // If weekly roll-up or sparse buckets fall around the window, snap to nearest containing bucket
  let startBucket = sortedDates[0];
  for (const d of sortedDates) {
    if (d <= targetStart) startBucket = d;
  }
  const endBucket = sortedDates.find((d) => d >= targetEnd) ?? sortedDates[sortedDates.length - 1];
  return startBucket <= endBucket
    ? { startStr: startBucket, endStr: endBucket }
    : { startStr: endBucket, endStr: startBucket };
}

export const TransactionTimeline: React.FC<Props> = ({
  timeline,
  frequency,
  onFrequencyChange,
  highlightedMotif = null,
  onClearHighlightedMotif,
}) => {
  const [localViewMode, setLocalViewMode] = useState<'daily' | 'weekly'>(
    (timeline.bucket_frequency as 'daily' | 'weekly') || 'daily'
  );
  const viewMode = frequency ?? localViewMode;
  const handleModeChange = (nextMode: 'daily' | 'weekly') => {
    if (onFrequencyChange) {
      onFrequencyChange(nextMode);
    } else {
      setLocalViewMode(nextMode);
    }
  };
  const [dateRangePreset, setDateRangePreset] = useState<'all' | '30d' | '90d' | 'candidate' | 'motif'>(
    highlightedMotif ? 'motif' : 'all'
  );
  const [startDate, setStartDate] = useState<string>('');
  const [endDate, setEndDate] = useState<string>('');

  useEffect(() => {
    if (highlightedMotif) {
      setDateRangePreset('motif');
      setStartDate('');
      setEndDate('');
    } else {
      setDateRangePreset((prev) => (prev === 'motif' ? 'all' : prev));
    }
  }, [highlightedMotif]);

  const rawBuckets = useMemo(() => {
    const list = [...(timeline.buckets || [])];
    // Strict chronological sort ascending
    return list.sort((a, b) => new Date(a.date).getTime() - new Date(b.date).getTime());
  }, [timeline.buckets]);

  const candidateWindow: AnomalyCandidateWindow | null = timeline.candidate_window || null;

  // Aggregate buckets daily vs weekly only if backend returned daily buckets while weekly view is requested
  const aggregatedBuckets = useMemo(() => {
    if (viewMode === 'daily' || timeline.bucket_frequency === 'weekly') {
      return rawBuckets;
    }

    // Weekly aggregation: group by ISO week starting Monday
    const weeklyMap = new Map<string, TimelineBucket>();

    rawBuckets.forEach((b) => {
      const d = new Date(b.date);
      const day = d.getDay();
      const diff = d.getDate() - day + (day === 0 ? -6 : 1); // Monday
      const monday = new Date(d.setDate(diff)).toISOString().split('T')[0];

      if (!weeklyMap.has(monday)) {
        weeklyMap.set(monday, {
          date: monday,
          credit_amount: 0,
          debit_amount: 0,
          credit_count: 0,
          debit_count: 0,
          net_flow: 0,
          end_of_period_balance: null,
        });
      }

      const item = weeklyMap.get(monday)!;
      item.credit_amount += b.credit_amount;
      item.debit_amount += b.debit_amount;
      item.credit_count += b.credit_count;
      item.debit_count += b.debit_count;
      item.net_flow += b.net_flow;
    });

    return Array.from(weeklyMap.values()).sort(
      (a, b) => new Date(a.date).getTime() - new Date(b.date).getTime()
    );
  }, [rawBuckets, viewMode]);

  // Apply Date Range Filter
  const filteredBuckets = useMemo(() => {
    if (aggregatedBuckets.length === 0) return [];

    let start = startDate;
    let end = endDate;

    if (dateRangePreset === '30d') {
      const lastDate = new Date(aggregatedBuckets[aggregatedBuckets.length - 1].date);
      const past30 = new Date(lastDate);
      past30.setDate(past30.getDate() - 30);
      start = past30.toISOString().split('T')[0];
    } else if (dateRangePreset === '90d') {
      const lastDate = new Date(aggregatedBuckets[aggregatedBuckets.length - 1].date);
      const past90 = new Date(lastDate);
      past90.setDate(past90.getDate() - 90);
      start = past90.toISOString().split('T')[0];
    } else if (dateRangePreset === 'candidate' && candidateWindow) {
      const cStart = new Date(candidateWindow.start_date);
      const cEnd = new Date(candidateWindow.end_date);
      cStart.setDate(cStart.getDate() - 7);
      cEnd.setDate(cEnd.getDate() + 7);
      start = cStart.toISOString().split('T')[0];
      end = cEnd.toISOString().split('T')[0];
    } else if (dateRangePreset === 'motif' && highlightedMotif) {
      const mStart = new Date(highlightedMotif.windowStart);
      const mEnd = new Date(highlightedMotif.windowEnd);
      if (!isNaN(mStart.getTime()) && !isNaN(mEnd.getTime())) {
        mStart.setDate(mStart.getDate() - 7);
        mEnd.setDate(mEnd.getDate() + 7);
        start = mStart.toISOString().split('T')[0];
        end = mEnd.toISOString().split('T')[0];
      }
    }

    return aggregatedBuckets.filter((b) => {
      if (start && b.date < start) return false;
      if (end && b.date > end) return false;
      return true;
    });
  }, [aggregatedBuckets, dateRangePreset, startDate, endDate, candidateWindow, highlightedMotif]);

  // Summary Metrics over filtered view
  const summary = useMemo(() => {
    let inflow = 0;
    let outflow = 0;
    let net = 0;
    let totalTxns = 0;

    filteredBuckets.forEach((b) => {
      inflow += b.credit_amount;
      outflow += b.debit_amount;
      net += b.net_flow;
      totalTxns += b.credit_count + b.debit_count;
    });

    return { inflow, outflow, net, totalTxns };
  }, [filteredBuckets]);

  // Chart data format
  const chartData = useMemo(() => {
    return filteredBuckets.map((b) => ({
      date: b.date,
      inflow: b.credit_amount,
      outflow: b.debit_amount,
      netFlow: b.net_flow,
      inflowCount: b.credit_count,
      outflowCount: b.debit_count,
      totalCount: b.credit_count + b.debit_count,
    }));
  }, [filteredBuckets]);

  // Candidate Window Date Boundaries for ReferenceArea
  const candidateHighlight = useMemo(() => {
    if (!candidateWindow) return null;
    return resolveHighlightBucketBounds(filteredBuckets, candidateWindow.start_date, candidateWindow.end_date);
  }, [candidateWindow, filteredBuckets]);

  // Highlighted Motif / Episode Window Boundaries for ReferenceArea
  const motifHighlight = useMemo(() => {
    if (!highlightedMotif) return null;
    return resolveHighlightBucketBounds(
      filteredBuckets,
      highlightedMotif.windowStart,
      highlightedMotif.windowEnd
    );
  }, [highlightedMotif, filteredBuckets]);

  if (rawBuckets.length === 0) {
    return (
      <div className="glass-panel p-12 rounded-xl border border-border text-center text-slate-400 font-mono text-xs">
        No chronological transaction records exist for this account.
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* 1. Summary Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 text-xs font-mono">
        {/* Total Inflow */}
        <div className="p-4 rounded-xl bg-[#080C14] border border-border space-y-1">
          <span className="text-slate-400 block text-[10px] uppercase flex items-center gap-1">
            <ArrowDownRight className="w-3.5 h-3.5 text-emerald-400" />
            Total Credits / Inflow
          </span>
          <span className="text-emerald-400 font-bold text-base block">
            {formatINR(summary.inflow)}
          </span>
          <span className="text-slate-500 text-[10px] block">
            Aggregated funds received
          </span>
        </div>

        {/* Total Outflow */}
        <div className="p-4 rounded-xl bg-[#080C14] border border-border space-y-1">
          <span className="text-slate-400 block text-[10px] uppercase flex items-center gap-1">
            <ArrowUpRight className="w-3.5 h-3.5 text-red-400" />
            Total Debits / Outflow
          </span>
          <span className="text-red-400 font-bold text-base block">
            {formatINR(summary.outflow)}
          </span>
          <span className="text-slate-500 text-[10px] block">
            Aggregated funds disbursed
          </span>
        </div>

        {/* Net Flow */}
        <div className="p-4 rounded-xl bg-[#080C14] border border-border space-y-1">
          <span className="text-slate-400 block text-[10px] uppercase flex items-center gap-1">
            <Activity className="w-3.5 h-3.5 text-sky-400" />
            Net Ledger Velocity
          </span>
          <span
            className={`font-bold text-base block ${
              summary.net >= 0 ? 'text-emerald-400' : 'text-red-400'
            }`}
          >
            {formatINR(summary.net)}
          </span>
          <span className="text-slate-500 text-[10px] block">
            Net balance delta
          </span>
        </div>

        {/* Transaction Count */}
        <div className="p-4 rounded-xl bg-[#080C14] border border-border space-y-1">
          <span className="text-slate-400 block text-[10px] uppercase flex items-center gap-1">
            <Clock className="w-3.5 h-3.5 text-indigo-400" />
            Observed Postings
          </span>
          <span className="text-white font-bold text-base block">
            {summary.totalTxns.toLocaleString()} Txns
          </span>
          <span className="text-slate-500 text-[10px] block">
            In filtered observation period
          </span>
        </div>
      </div>

      {/* 2. Controls & Granularity Bar */}
      <div className="glass-panel p-4 rounded-xl border border-border flex flex-wrap items-center justify-between gap-4 font-mono text-xs">
        {/* Daily / Weekly Granularity Toggle */}
        <div className="flex items-center gap-1 bg-[#080C14] p-1 rounded-lg border border-border">
          <button
            onClick={() => handleModeChange('daily')}
            className={`px-3 py-1 rounded text-xs font-semibold transition-colors ${
              viewMode === 'daily'
                ? 'bg-sky-500/20 text-sky-400 border border-sky-500/30'
                : 'text-slate-400 hover:text-white'
            }`}
          >
            Daily Flow
          </button>
          <button
            onClick={() => handleModeChange('weekly')}
            className={`px-3 py-1 rounded text-xs font-semibold transition-colors ${
              viewMode === 'weekly'
                ? 'bg-sky-500/20 text-sky-400 border border-sky-500/30'
                : 'text-slate-400 hover:text-white'
            }`}
          >
            Weekly Roll-up
          </button>
        </div>

        {/* Preset Range Buttons */}
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-slate-400 mr-1 flex items-center gap-1">
            <Filter className="w-3.5 h-3.5" /> Window:
          </span>
          <button
            onClick={() => {
              setDateRangePreset('all');
              setStartDate('');
              setEndDate('');
            }}
            className={`px-2.5 py-1 rounded border text-xs ${
              dateRangePreset === 'all'
                ? 'bg-surface-raised text-white border-sky-500/30 font-bold'
                : 'bg-[#080C14] text-slate-400 border-border hover:text-white'
            }`}
          >
            All History ({rawBuckets.length} Days)
          </button>
          <button
            onClick={() => setDateRangePreset('90d')}
            className={`px-2.5 py-1 rounded border text-xs ${
              dateRangePreset === '90d'
                ? 'bg-surface-raised text-white border-sky-500/30 font-bold'
                : 'bg-[#080C14] text-slate-400 border-border hover:text-white'
            }`}
          >
            Last 90 Days
          </button>
          <button
            onClick={() => setDateRangePreset('30d')}
            className={`px-2.5 py-1 rounded border text-xs ${
              dateRangePreset === '30d'
                ? 'bg-surface-raised text-white border-sky-500/30 font-bold'
                : 'bg-[#080C14] text-slate-400 border-border hover:text-white'
            }`}
          >
            Last 30 Days
          </button>
          {candidateWindow && (
            <button
              onClick={() => setDateRangePreset('candidate')}
              className={`px-2.5 py-1 rounded border text-xs flex items-center gap-1 ${
                dateRangePreset === 'candidate'
                  ? 'bg-amber-500/20 text-amber-300 border-amber-500/40 font-bold'
                  : 'bg-[#080C14] text-amber-400/80 border-border hover:text-amber-300'
              }`}
            >
              <AlertTriangle className="w-3 h-3 text-amber-400" />
              <span>Burst Window</span>
            </button>
          )}
          {highlightedMotif && (
            <button
              onClick={() => setDateRangePreset('motif')}
              className={`px-2.5 py-1 rounded border text-xs flex items-center gap-1 ${
                dateRangePreset === 'motif'
                  ? 'bg-sky-500/20 text-sky-300 border-sky-500/40 font-bold'
                  : 'bg-[#080C14] text-sky-400/80 border-border hover:text-sky-300'
              }`}
            >
              <GitBranch className="w-3 h-3 text-sky-400" />
              <span>Motif Window</span>
            </button>
          )}
        </div>
      </div>

      {/* 2b. Highlighted Motif / Episode Window Inspection Banner */}
      {highlightedMotif && (
        <div
          className="glass-panel p-4 rounded-xl border border-sky-500/40 bg-sky-500/10 space-y-2.5 font-mono text-xs"
          data-testid="timeline-highlighted-motif-banner"
        >
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-sky-500/20 pb-2">
            <div className="flex flex-wrap items-center gap-2">
              <GitBranch className="w-4 h-4 text-sky-400" />
              <span className="font-bold text-sky-300 uppercase">
                Inspecting {highlightedMotif.sourceType === 'episode' ? 'Motif Episode' : 'Motif Instance'}:{' '}
                {highlightedMotif.sourceId}
              </span>
              <span className="px-2 py-0.5 rounded bg-[#080C14] border border-sky-500/30 text-white text-[10px] font-bold">
                {highlightedMotif.motifType}
              </span>
            </div>
            {onClearHighlightedMotif && (
              <button
                type="button"
                onClick={onClearHighlightedMotif}
                className="px-2.5 py-1 rounded bg-[#080C14] border border-border text-slate-300 hover:text-white inline-flex items-center gap-1 text-[11px] self-start sm:self-auto"
              >
                <X className="w-3 h-3" />
                <span>Clear Highlight</span>
              </button>
            )}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-[11px]">
            <div>
              <span className="text-slate-400">Motif Window: </span>
              <strong className="text-white">
                {highlightedMotif.windowStart} -&gt; {highlightedMotif.windowEnd}
              </strong>
            </div>
            {highlightedMotif.observationCutoff && (
              <div>
                <span className="text-slate-400">Observation Cutoff: </span>
                <strong className="text-slate-200">{highlightedMotif.observationCutoff}</strong>
              </div>
            )}
          </div>

          <div className="space-y-1">
            <span className="text-[10px] uppercase text-slate-300 block">
              Supporting Single-Transaction Ledger IDs ({highlightedMotif.supportingTransactionIds.length}
              {highlightedMotif.supportingIdsTruncated ? ' bounded sample' : ''}):
            </span>
            {highlightedMotif.supportingTransactionIds.length > 0 ? (
              <div className="flex flex-wrap gap-1.5">
                {highlightedMotif.supportingTransactionIds.map((txId) => (
                  <span
                    key={txId}
                    className="px-2 py-0.5 rounded bg-[#080C14] border border-sky-500/30 text-sky-200 text-[10px]"
                  >
                    {txId}
                  </span>
                ))}
              </div>
            ) : (
              <span className="text-slate-400 text-[10px]">No individual transaction IDs attached.</span>
            )}
          </div>

          <p className="text-[10px] text-sky-200/80 leading-relaxed">
            Timeline bars show chronological {viewMode} ledger aggregates up to the observation cutoff; each
            supporting ID above identifies a single posted transaction within this derived indicator window.
          </p>
        </div>
      )}

      {/* 3. Recharts Visualizer */}
      <div className="glass-panel p-6 rounded-xl border border-border space-y-4">
        <div className="flex items-center justify-between border-b border-border/80 pb-3">
          <h4 className="text-sm font-mono font-bold uppercase tracking-wider text-white flex items-center gap-2">
            <TrendingUp className="w-4 h-4 text-sky-400" />
            Chronological Transaction Activity & Fund Velocity
          </h4>
          <span className="text-xs font-mono text-slate-400">
            {chartData.length} Bounded Intervals
          </span>
        </div>

        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={chartData} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
              <XAxis
                dataKey="date"
                stroke="#64748B"
                fontSize={10}
                tickFormatter={(val) => val.slice(5)}
                fontFamily="JetBrains Mono, monospace"
              />
              <YAxis
                stroke="#64748B"
                fontSize={10}
                fontFamily="JetBrains Mono, monospace"
                tickFormatter={(val) =>
                  val >= 1000000
                    ? `${(val / 1000000).toFixed(1)}M`
                    : val >= 1000
                    ? `${(val / 1000).toFixed(0)}k`
                    : val
                }
              />
              <Tooltip
                content={({ active, payload, label }) => {
                  if (!active || !payload || !payload.length) return null;
                  const dataPoint = payload[0].payload;
                  return (
                    <div className="glass-panel p-3 rounded-lg border border-border shadow-xl font-mono text-xs space-y-1.5 bg-[#0F172A]/95 backdrop-blur-md">
                      <span className="text-slate-400 block font-bold border-b border-border pb-1">
                        Interval: {label}
                      </span>
                      <div className="text-emerald-400">
                        Inflow: {formatINR(dataPoint.inflow)} ({dataPoint.inflowCount} txns)
                      </div>
                      <div className="text-red-400">
                        Outflow: {formatINR(dataPoint.outflow)} ({dataPoint.outflowCount} txns)
                      </div>
                      <div className={dataPoint.netFlow >= 0 ? 'text-sky-300' : 'text-amber-400'}>
                        Net: {formatINR(dataPoint.netFlow)}
                      </div>
                    </div>
                  );
                }}
              />
              <Legend
                wrapperStyle={{
                  paddingTop: 10,
                  fontSize: 11,
                  fontFamily: 'JetBrains Mono, monospace',
                }}
              />

              {/* Anomaly Candidate Window Highlight */}
              {candidateHighlight && (
                <ReferenceArea
                  x1={candidateHighlight.startStr}
                  x2={candidateHighlight.endStr}
                  stroke="#F59E0B"
                  strokeOpacity={0.4}
                  fill="#F59E0B"
                  fillOpacity={0.15}
                  label={{
                    value: 'Candidate Anomaly Burst (Heuristic)',
                    fill: '#F59E0B',
                    fontSize: 10,
                    position: 'top',
                  }}
                />
              )}

              {/* Highlighted Temporal Motif / Episode Window */}
              {motifHighlight && (
                <ReferenceArea
                  x1={motifHighlight.startStr}
                  x2={motifHighlight.endStr}
                  stroke="#38BDF8"
                  strokeOpacity={0.65}
                  fill="#38BDF8"
                  fillOpacity={0.18}
                  label={{
                    value: `${highlightedMotif?.motifType || 'Motif'} Window`,
                    fill: '#38BDF8',
                    fontSize: 10,
                    position: 'insideTopRight',
                  }}
                />
              )}

              {/* Inflow Bar */}
              <Bar dataKey="inflow" name="Credit Inflow (₹)" fill="#10B981" radius={[3, 3, 0, 0]} opacity={0.85} />
              {/* Outflow Bar */}
              <Bar dataKey="outflow" name="Debit Outflow (₹)" fill="#EF4444" radius={[3, 3, 0, 0]} opacity={0.85} />
              {/* Net Velocity Line */}
              <Line
                type="monotone"
                dataKey="netFlow"
                name="Net Flow (₹)"
                stroke="#38BDF8"
                strokeWidth={2}
                dot={false}
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* 4. Candidate Anomaly Burst Window Callout Box */}
      {candidateWindow && (
        <div className="glass-panel p-5 rounded-xl border border-amber-500/30 bg-amber-500/5 space-y-3 font-mono text-xs">
          <div className="flex items-center justify-between border-b border-amber-500/20 pb-2.5">
            <h4 className="font-bold text-amber-300 flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 text-amber-400 flex-shrink-0" />
              Heuristic Anomaly Candidate Window (Unverified)
            </h4>
            <span className="px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 text-[10px] font-bold">
              HEURISTIC DETECTION
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
            <div className="p-2.5 rounded bg-[#080C14] border border-border">
              <span className="text-slate-400 block text-[10px] uppercase">Burst Time Interval</span>
              <span className="text-white font-bold block mt-0.5">
                {candidateWindow.start_date.replace('T', ' ')}
              </span>
              <span className="text-slate-500 text-[10px] block">
                to {candidateWindow.end_date.replace('T', ' ')}
              </span>
            </div>

            <div className="p-2.5 rounded bg-[#080C14] border border-border">
              <span className="text-slate-400 block text-[10px] uppercase">Detection Algorithm</span>
              <span className="text-amber-300 font-bold block mt-0.5">
                {candidateWindow.detection_method.replace(/_/g, ' ')}
              </span>
              <span className="text-slate-500 text-[10px] block">
                Confidence heuristic: {(candidateWindow.confidence_score * 100).toFixed(0)}%
              </span>
            </div>

            <div className="p-2.5 rounded bg-[#080C14] border border-border">
              <span className="text-slate-400 block text-[10px] uppercase">Burst Volume</span>
              <span className="text-emerald-400 font-bold block mt-0.5">
                {formatINR(candidateWindow.burst_volume)}
              </span>
              <span className="text-slate-500 text-[10px] block">
                {candidateWindow.burst_transaction_count} Rapid transactions
              </span>
            </div>

            <div className="p-2.5 rounded bg-[#080C14] border border-border">
              <span className="text-slate-400 block text-[10px] uppercase">Ground Truth State</span>
              <span className="text-amber-400 font-bold block mt-0.5">
                {candidateWindow.ground_truth_verified ? 'VERIFIED' : 'UNVERIFIED HEURISTIC'}
              </span>
              <span className="text-slate-500 text-[10px] block">
                Requires analyst corroboration
              </span>
            </div>
          </div>

          {/* Statutory Unverified Disclaimer */}
          <p className="text-[11px] text-amber-200/80 leading-relaxed pt-1">
            <strong>Investigative Caution:</strong> Candidate anomaly intervals are algorithmically flagged using rolling transaction density spikes. In the absence of verified ground truth confirmation, these intervals represent statistical clustering hints rather than confirmed periods of criminal money laundering.
          </p>
        </div>
      )}
    </div>
  );
};
