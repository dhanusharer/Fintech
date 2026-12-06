import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Activity,
  Bell,
  CheckCircle2,
  Database,
  Pause,
  Play,
  RefreshCw,
  Server,
  ShieldAlert,
} from 'lucide-react';
import { operationsApi } from '../services/operationsApi';
import { useAuthStore } from '../stores/auth-store';
import { useWorkspaceStore } from '../stores/workspace-store';
import { formatCompactNumber, formatObservedTimestamp } from '../utils/confidentiality';
import { PanelSkeleton } from '../components/common/ErrorBoundary';

export const LiveMonitoringPage: React.FC = () => {
  const qc = useQueryClient();
  const { user } = useAuthStore();
  const { setActiveAccountId, pushToast } = useWorkspaceStore();
  const [pollingEnabled, setPollingEnabled] = useState(true);

  const { data, isLoading, isFetching, refetch } = useQuery({
    queryKey: ['monitoring-feed'],
    queryFn: ({ signal }) => operationsApi.getMonitoringFeed(signal),
    refetchInterval: pollingEnabled ? 15000 : false,
    staleTime: 10000,
  });

  const ackMutation = useMutation({
    mutationFn: (alertId: string) => operationsApi.acknowledgeMonitoringAlert(alertId),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['monitoring-feed'] });
      qc.invalidateQueries({ queryKey: ['operations-overview'] });
      pushToast({ tone: 'success', title: 'Operational alert acknowledged', detail: 'Recorded in persistent monitoring log.' });
    },
    onError: (err: any) => {
      pushToast({
        tone: 'error',
        title: 'Supervisor or Admin required',
        detail: err?.response?.data?.detail || 'Sign in as Supervisor or Admin to acknowledge alerts.',
      });
    },
  });

  if (isLoading || !data) {
    return (
      <div className="w-full space-y-4">
        <PanelSkeleton rows={3} />
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          <PanelSkeleton rows={6} />
          <PanelSkeleton rows={6} />
        </div>
      </div>
    );
  }

  return (
    <div className="w-full space-y-4">
      {/* Header + Honest Transport Mode Notice */}
      <div className="mulex-card p-5 bg-white flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-[7px] bg-emerald-50 border border-emerald-200 font-mono text-[10.5px] text-emerald-800">
              <span className="w-2 h-2 rounded-full bg-emerald-500" />
              {data.transport_mode} MODE
            </span>
            <span className="font-mono text-[11px] text-[#60646c]">{data.transport_label}</span>
          </div>
          <h1 className="text-[28px] leading-[1.12] heading-tight">Operational Live Monitoring</h1>
          <p className="text-[13px] text-[#60646c]">
            Verified backend health, batch ingestion integrity, operational alerts, and recorded investigation activity.
            Last checked: <span className="font-mono text-[#15191e]">{formatObservedTimestamp(data.checked_at_utc)}</span>.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setPollingEnabled((v) => !v)}
            className="mulex-btn-secondary h-9 px-3.5 text-[12.5px]"
          >
            {pollingEnabled ? <Pause className="w-4 h-4 text-[#ff3d00]" /> : <Play className="w-4 h-4 text-emerald-600" />}
            <span>{pollingEnabled ? 'Pause 15s Polling' : 'Resume Polling'}</span>
          </button>
          <button
            type="button"
            onClick={() => refetch()}
            className="mulex-btn-primary h-9 px-3.5 text-[12.5px]"
          >
            <RefreshCw className={`w-4 h-4 ${isFetching ? 'animate-spin' : ''}`} />
            <span>Poll Now</span>
          </button>
        </div>
      </div>

      {/* 4 Monitoring Pillars: Platform Health, Data Ingestion, Queue Status, Alert Monitoring */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3.5">
        <div className="mulex-card p-4 bg-white space-y-2">
          <div className="flex items-center justify-between text-[#60646c]">
            <span className="text-[12.5px] font-medium">Platform Health</span>
            <Server className="w-4 h-4 text-emerald-600" />
          </div>
          <div className="text-[24px] font-medium tracking-[-0.02em] text-[#15191e]">
            {data.platform_health.api_status}
          </div>
          <div className="font-mono text-[11px] text-[#60646c]">
            Measured latency: <strong className="text-[#15191e]">{data.api_latency_ms} ms</strong> • DB{' '}
            {data.platform_health.database_status}
          </div>
        </div>

        <div className="mulex-card p-4 bg-white space-y-2">
          <div className="flex items-center justify-between text-[#60646c]">
            <span className="text-[12.5px] font-medium">Data Ingestion & Schema</span>
            <Database className="w-4 h-4 text-[#6f737b]" />
          </div>
          <div className="text-[24px] font-medium tracking-[-0.02em] text-[#15191e]">
            {formatCompactNumber(data.data_ingestion.retained_gross_txns)}
          </div>
          <div className="font-mono text-[11px] text-[#60646c]">
            Schema: <strong className="text-emerald-700">{data.data_ingestion.schema_validation_status}</strong> •{' '}
            {data.data_ingestion.post_cutoff_excluded} post-cutoff excluded
          </div>
        </div>

        <div className="mulex-card p-4 bg-white space-y-2">
          <div className="flex items-center justify-between text-[#60646c]">
            <span className="text-[12.5px] font-medium">Investigation Queue</span>
            <Activity className="w-4 h-4 text-[#6f737b]" />
          </div>
          <div className="text-[24px] font-medium tracking-[-0.02em] text-[#15191e]">
            {data.queue_summary.open_cases} Open
          </div>
          <div className="font-mono text-[11px] text-[#60646c]">
            {data.queue_summary.escalated_cases} awaiting supervisor review •{' '}
            {data.platform_health.accounts_indexed.toLocaleString()} indexed
          </div>
        </div>

        <div className="mulex-card p-4 bg-white space-y-2 border-[#ff3d00]/25">
          <div className="flex items-center justify-between text-[#60646c]">
            <span className="text-[12.5px] font-medium">Operational Alerts</span>
            <Bell className="w-4 h-4 text-[#ff3d00]" />
          </div>
          <div className="text-[24px] font-medium tracking-[-0.02em] text-[#ff3d00]">
            {data.queue_summary.unacknowledged_alerts} Active
          </div>
          <div className="font-mono text-[11px] text-[#60646c]">
            Index {data.data_ingestion.graph_index_version} • Cutoff{' '}
            {data.data_ingestion.observation_cutoff_utc?.slice(0, 10)}
          </div>
        </div>
      </div>

      {/* Main Split: Operational Alerts + Recorded Event Stream */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {/* Operational Alerts (5 cols) */}
        <section className="xl:col-span-5 mulex-card p-5 bg-white space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-[16px] heading-tight">System & Data-Quality Alerts</h2>
              <p className="text-[12px] text-[#60646c]">Persistent backend cohort & ingestion monitoring alerts</p>
            </div>
          </div>

          {data.operational_alerts.length === 0 ? (
            <div className="p-4 rounded-[10px] bg-emerald-50 border border-emerald-200 text-[12.5px] text-emerald-900 flex items-center gap-2">
              <CheckCircle2 className="w-4 h-4" />
              <span>All operational monitoring channels are healthy with no unacknowledged alerts.</span>
            </div>
          ) : (
            <div className="space-y-2.5">
              {data.operational_alerts.map((al) => (
                <div
                  key={al.alert_id}
                  className={`p-3.5 rounded-[10px] border space-y-2 ${
                    al.acknowledged ? 'border-[#e3e6ed] bg-[#fcfcfd]' : 'border-[#ff3d00]/30 bg-[#fff3ef]/50'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="mono-id font-bold text-[#15191e] flex items-center gap-1.5">
                      <ShieldAlert className={`w-3.5 h-3.5 ${al.acknowledged ? 'text-[#6f737b]' : 'text-[#ff3d00]'}`} />
                      {al.dimension}
                    </span>
                    <span className="font-mono text-[10px] uppercase px-2 py-0.5 rounded bg-white border border-[#e3e6ed]">
                      {al.severity}
                    </span>
                  </div>
                  <p className="text-[12.5px] text-[#15191e]">{al.message}</p>
                  <div className="flex items-center justify-between text-[11px] text-[#60646c]">
                    <span className="font-mono">{formatObservedTimestamp(al.created_at)}</span>
                    {al.acknowledged ? (
                      <span className="text-emerald-700 font-medium">Acknowledged by {al.acknowledged_by}</span>
                    ) : (
                      <button
                        type="button"
                        disabled={ackMutation.isPending || !user || user.role === 'INVESTIGATOR'}
                        onClick={() => ackMutation.mutate(al.alert_id)}
                        title={user?.role === 'INVESTIGATOR' ? 'Supervisor or Admin role required' : 'Acknowledge alert'}
                        className="px-2.5 py-1 rounded-[7px] bg-[#15191e] text-white text-[11px] font-medium hover:bg-[#ff3d00] disabled:opacity-40"
                      >
                        Acknowledge
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Recorded Live Operational Event Feed (7 cols) */}
        <section className="xl:col-span-7 mulex-card overflow-hidden bg-white">
          <div className="px-5 py-4 border-b border-[#e3e6ed] flex items-center justify-between">
            <div>
              <h2 className="text-[16px] heading-tight">Recorded Operational & Audit Events</h2>
              <p className="text-[12px] text-[#60646c]">
                Genuine persisted events from SQLAlchemy audit log — click any linked account or case to inspect
              </p>
            </div>
            <span className="font-mono text-[10.5px] text-[#6f737b]">{data.events.length} recent events</span>
          </div>

          {data.events.length === 0 ? (
            <div className="p-8 text-center text-[13px] text-[#60646c]">
              No operational audit events have been recorded yet. Sign in or open an investigation case to observe live
              persisted events here.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead className="bg-[#f3f3f7] border-b border-[#e3e6ed] font-mono text-[10px] uppercase text-[#60646c]">
                  <tr>
                    <th className="py-2.5 px-4">Timestamp</th>
                    <th className="py-2.5 px-4">Event Type</th>
                    <th className="py-2.5 px-4">Resource / Account</th>
                    <th className="py-2.5 px-4">Actor</th>
                    <th className="py-2.5 px-4 text-right">Inspect</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#e3e6ed] text-[12.5px]">
                  {data.events.map((ev) => (
                    <tr key={ev.event_id} className="hover:bg-[#f3f3f7]/65">
                      <td className="py-2.5 px-4 font-mono text-[11px] text-[#60646c]">
                        {formatObservedTimestamp(ev.timestamp)}
                      </td>
                      <td className="py-2.5 px-4 font-mono text-[11px] font-bold text-[#15191e]">{ev.event_type}</td>
                      <td className="py-2.5 px-4 mono-id text-[#15191e]">{ev.account_id || ev.resource_id}</td>
                      <td className="py-2.5 px-4 text-[12px] text-[#60646c]">{ev.actor}</td>
                      <td className="py-2.5 px-4 text-right">
                        {ev.account_id ? (
                          <Link
                            to={`/accounts/${ev.account_id}`}
                            onClick={() => setActiveAccountId(ev.account_id!)}
                            className="text-[12px] text-[#ff3d00] font-medium hover:underline"
                          >
                            Dossier →
                          </Link>
                        ) : String(ev.resource_id).startsWith('CASE-') ? (
                          <Link to={`/cases/${ev.resource_id}`} className="text-[12px] text-[#ff3d00] font-medium hover:underline">
                            Case →
                          </Link>
                        ) : (
                          <span className="font-mono text-[11px] text-[#6f737b]">{ev.status}</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </div>
  );
};
