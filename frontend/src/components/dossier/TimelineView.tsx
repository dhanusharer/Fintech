import React, { useState, useEffect } from 'react';
import {
  ResponsiveContainer,
  ComposedChart,
  Bar,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  CartesianGrid,
} from 'recharts';
import { TimelineResponse, TimelineBucket } from '../../types';
import { apiClient } from '../../api/client';
import { formatINR } from '../../utils/formatters';
import {
  Calendar,
  Zap,
  TrendingDown,
  TrendingUp,
  AlertTriangle,
  Info,
  Clock,
} from 'lucide-react';

interface Props {
  accountId: string;
}

export const TimelineView: React.FC<Props> = ({ accountId }) => {
  const [timeline, setTimeline] = useState<TimelineResponse | null>(null);
  const [frequency, setFrequency] = useState<'daily' | 'weekly'>('daily');
  const [isLoading, setIsLoading] = useState<boolean>(true);

  useEffect(() => {
    setIsLoading(true);
    apiClient
      .getAccountTimeline(accountId, { frequency })
      .then((res) => {
        setTimeline(res);
        setIsLoading(false);
      })
      .catch((err) => {
        console.error('Failed to load timeline:', err);
        setIsLoading(false);
      });
  }, [accountId, frequency]);

  if (isLoading) {
    return (
      <div className="glass-panel p-12 rounded-xl border border-border text-center text-slate-400 font-mono text-sm">
        <div className="inline-block animate-spin rounded-full h-6 w-6 border-2 border-sky-400 border-t-transparent mr-2" />
        Scanning transaction partitions and aggregating chronological buckets...
      </div>
    );
  }

  const buckets = timeline?.buckets || [];

  if (!timeline || buckets.length === 0) {
    return (
      <div className="glass-panel p-12 rounded-xl border border-border text-center text-slate-400 font-mono text-sm">
        No transaction records available for this account.
      </div>
    );
  }

  const { candidate_window } = timeline;

  // Format chart data
  const chartData = buckets.map((b) => ({
    date: b.date,
    credits: b.credit_amount,
    debits: b.debit_amount,
    net: b.net_flow,
    creditCount: b.credit_count,
    debitCount: b.debit_count,
  }));

  return (
    <div className="space-y-6">
      {/* 1. Candidate Anomaly Burst Window Banner */}
      {candidate_window && (
        <div className="p-4 rounded-xl bg-gradient-to-r from-amber-500/15 via-orange-500/10 to-transparent border border-amber-500/30 glass-panel">
          <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
            <div className="flex items-start space-x-3">
              <div className="w-9 h-9 rounded-lg bg-amber-500/20 border border-amber-500/40 flex items-center justify-center flex-shrink-0 text-amber-400">
                <Zap className="w-5 h-5" />
              </div>
              <div>
                <div className="flex items-center space-x-2">
                  <h4 className="font-bold text-white text-sm">Candidate Anomaly Burst Window Detected</h4>
                  <span className="px-2 py-0.5 rounded text-[10px] font-mono font-bold bg-amber-500/20 text-amber-300 border border-amber-500/30">
                    Confidence: {(candidate_window.confidence_score * 100).toFixed(0)}%
                  </span>
                </div>
                <p className="text-xs text-slate-300 mt-0.5 font-mono">
                  {candidate_window.start_date.split('T')[0]} → {candidate_window.end_date.split('T')[0]} ({candidate_window.duration_days} days)
                </p>
              </div>
            </div>

            <div className="flex items-center space-x-4 text-xs font-mono">
              <div className="px-3 py-1.5 rounded-lg bg-[#080C14] border border-border">
                <span className="text-slate-400 block text-[10px]">Burst Volume</span>
                <span className="text-amber-400 font-bold">{formatINR(candidate_window.burst_volume)}</span>
              </div>
              <div className="px-3 py-1.5 rounded-lg bg-[#080C14] border border-border">
                <span className="text-slate-400 block text-[10px]">Burst Txn Count</span>
                <span className="text-white font-bold">{candidate_window.burst_transaction_count} txns</span>
              </div>
            </div>
          </div>

          <div className="mt-3 pt-2 border-t border-amber-500/20 text-[11px] text-amber-200/80 flex items-center gap-1.5">
            <Info className="w-3.5 h-3.5 flex-shrink-0 text-amber-400" />
            <span>
              Heuristic candidate window localized via rolling transaction density search. Ground truth verified: False.
            </span>
          </div>
        </div>
      )}

      {/* 2. Controls & Summary Bar */}
      <div className="flex items-center justify-between">
        <div className="flex items-center space-x-3 text-xs font-mono text-slate-400">
          <span>Earliest: <strong className="text-white">{timeline.earliest_transaction?.split('T')[0]}</strong></span>
          <span>•</span>
          <span>Latest: <strong className="text-white">{timeline.latest_transaction?.split('T')[0]}</strong></span>
          <span>•</span>
          <span>Total Buckets: <strong className="text-white">{timeline.total_buckets}</strong></span>
        </div>

        {/* Daily vs Weekly Toggle */}
        <div className="flex items-center bg-[#080C14] border border-border rounded-lg p-0.5 text-xs font-mono">
          <button
            onClick={() => setFrequency('daily')}
            className={`px-3 py-1 rounded-md transition-all ${
              frequency === 'daily'
                ? 'bg-sky-500 text-white font-bold shadow-sm'
                : 'text-slate-400 hover:text-white'
            }`}
          >
            Daily
          </button>
          <button
            onClick={() => setFrequency('weekly')}
            className={`px-3 py-1 rounded-md transition-all ${
              frequency === 'weekly'
                ? 'bg-sky-500 text-white font-bold shadow-sm'
                : 'text-slate-400 hover:text-white'
            }`}
          >
            Weekly
          </button>
        </div>
      </div>

      {/* 3. Recharts Dual-Axis Histogram & Net Flow Chart */}
      <div className="glass-panel p-5 rounded-xl border border-border space-y-4">
        <h4 className="text-xs font-mono uppercase tracking-wider font-bold text-slate-300 flex items-center gap-2">
          <Clock className="w-4 h-4 text-sky-400" />
          Chronological Inflow / Outflow & Net Balance Flow
        </h4>

        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={chartData} margin={{ top: 10, right: 20, left: 20, bottom: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
              <XAxis
                dataKey="date"
                stroke="#64748B"
                fontSize={11}
                tickLine={false}
                fontFamily="JetBrains Mono, monospace"
              />
              <YAxis
                stroke="#64748B"
                fontSize={11}
                tickFormatter={(v) => `₹${v >= 100000 ? `${(v / 100000).toFixed(1)}L` : v >= 1000 ? `${(v / 1000).toFixed(0)}k` : v}`}
                fontFamily="JetBrains Mono, monospace"
              />
              <Tooltip
                content={({ active, payload, label }) => {
                  if (active && payload && payload.length) {
                    const credits = payload.find((p) => p.dataKey === 'credits')?.value as number || 0;
                    const debits = payload.find((p) => p.dataKey === 'debits')?.value as number || 0;
                    const net = payload.find((p) => p.dataKey === 'net')?.value as number || 0;

                    return (
                      <div className="glass-panel p-3 rounded-lg border border-border shadow-xl text-xs font-mono space-y-1">
                        <p className="font-bold text-white border-b border-border pb-1">{label}</p>
                        <p className="text-emerald-400 flex justify-between gap-4">
                          <span>Credits Inflow:</span>
                          <span className="font-bold">{formatINR(credits)}</span>
                        </p>
                        <p className="text-red-400 flex justify-between gap-4">
                          <span>Debits Outflow:</span>
                          <span className="font-bold">{formatINR(debits)}</span>
                        </p>
                        <p className="text-sky-400 flex justify-between gap-4 pt-1 border-t border-border/50">
                          <span>Net Cash Flow:</span>
                          <span className="font-bold">{formatINR(net)}</span>
                        </p>
                      </div>
                    );
                  }
                  return null;
                }}
              />
              <Legend
                wrapperStyle={{ paddingTop: 10, fontSize: 12, fontFamily: 'Inter, sans-serif' }}
              />
              <Bar dataKey="credits" name="Credit Inflow (₹)" fill="#10B981" radius={[2, 2, 0, 0]} maxBarSize={30} />
              <Bar dataKey="debits" name="Debit Outflow (₹)" fill="#EF4444" radius={[2, 2, 0, 0]} maxBarSize={30} />
              <Line
                type="monotone"
                dataKey="net"
                name="Net Flow (₹)"
                stroke="#38BDF8"
                strokeWidth={2}
                dot={{ r: 2, fill: '#38BDF8' }}
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
};
