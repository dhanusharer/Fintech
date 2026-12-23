import React from 'react';
import { useNavigate, Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  ShieldAlert,
  AlertOctagon,
  AlertTriangle,
  AlertCircle,
  ShieldCheck,
  TrendingUp,
  Cpu,
  Database,
  ArrowRight,
  Clock,
  Layers,
  Scale,
  Activity,
  FileCheck2,
} from 'lucide-react';
import { apiClient } from '../api/client';
import { formatINR, formatRiskScore, getRiskTierBadge } from '../utils/formatters';

export const DashboardPage: React.FC = () => {
  const navigate = useNavigate();

  // 1. Fetch Health and Serving Scale
  const { data: health, isLoading: healthLoading, isError: healthError } = useQuery({
    queryKey: ['health-ready'],
    queryFn: () => apiClient.checkHealthReady(),
  });

  // 2. Fetch Top Priority Critical Accounts
  const { data: criticalQueue, isLoading: queueLoading, isError: queueError } = useQuery({
    queryKey: ['dashboard-critical-queue'],
    queryFn: () => apiClient.getAccounts({ risk_tier: 'CRITICAL', page_size: 6 }),
  });

  // 3. Fetch Tier Counts for Dynamic Distribution
  const { data: highAccounts, isError: highError } = useQuery({
    queryKey: ['dashboard-tier-high'],
    queryFn: () => apiClient.getAccounts({ risk_tier: 'HIGH', page_size: 1 }),
  });

  const { data: mediumAccounts, isError: mediumError } = useQuery({
    queryKey: ['dashboard-tier-medium'],
    queryFn: () => apiClient.getAccounts({ risk_tier: 'MEDIUM', page_size: 1 }),
  });

  const { data: lowAccounts, isError: lowError } = useQuery({
    queryKey: ['dashboard-tier-low'],
    queryFn: () => apiClient.getAccounts({ risk_tier: 'LOW', page_size: 1 }),
  });

  // 4. Fetch Model Metrics
  const { data: modelMetrics, isLoading: metricsLoading, isError: metricsError } = useQuery({
    queryKey: ['model-metrics'],
    queryFn: () => apiClient.getModelMetrics(),
  });

  const totalIndexed = health?.total_accounts_indexed ?? null;
  const criticalCount = criticalQueue?.total ?? null;
  const highCount = highAccounts?.total ?? null;
  const mediumCount = mediumAccounts?.total ?? null;
  const lowCount = lowAccounts?.total ?? null;

  const aucMetric = modelMetrics?.metrics?.find((m) => m.metric_name === 'AUC-ROC')?.value ?? null;
  const f1Metric = modelMetrics?.metrics?.find((m) => m.metric_name === 'F1 Score')?.value ?? null;
  const apMetric = modelMetrics?.metrics?.find((m) => m.metric_name === 'Average Precision')?.value ?? null;
  const decisionThreshold = modelMetrics?.decision_threshold ?? null;

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
      {/* 1. Header Banner & Snapshot Notice */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-border/80 pb-6">
        <div>
          <div className="flex items-center space-x-3">
            <h1 className="text-2xl font-bold font-mono tracking-wide text-white">
              Investigation Dashboard
            </h1>
            <span className="px-2.5 py-0.5 rounded-full text-xs font-mono font-semibold bg-sky-500/10 text-sky-400 border border-sky-500/30">
              Active Triage Queue
            </span>
          </div>
          <p className="text-sm text-slate-400 mt-1">
            Research intelligence and triage prioritization workbench evaluated on the RBIH NFPC Phase 2 Challenge Dataset.
          </p>
        </div>

        <div className="flex items-center space-x-3 text-xs font-mono">
          <div className="px-3 py-1.5 rounded-lg bg-surface border border-border text-slate-300 flex items-center gap-2">
            <Clock className="w-3.5 h-3.5 text-sky-400" />
            <span>Cutoff: June 30, 2025</span>
          </div>
          <div className="px-3 py-1.5 rounded-lg bg-surface border border-border text-slate-300 flex items-center gap-2">
            <Cpu className="w-3.5 h-3.5 text-indigo-400" />
            <span>
              Model: {metricsLoading ? '...' : metricsError ? 'Unavailable' : modelMetrics?.model_version || 'Unavailable'}
            </span>
          </div>
        </div>
      </div>

      {(healthError || metricsError) && (
        <div className="p-3 rounded-xl bg-red-500/10 border border-red-500/30 text-xs font-mono text-red-300 flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 text-red-400 flex-shrink-0" />
          <span>Backend telemetry or model registry metrics are temporarily unavailable. No fallback placeholder figures are shown.</span>
        </div>
      )}

      {/* Prominent Research Prototype & Governance Disclaimer */}
      <div className="glass-panel p-4 rounded-xl border border-sky-500/30 bg-sky-500/5 flex items-start gap-3 text-xs font-mono">
        <AlertCircle className="w-5 h-5 text-sky-400 flex-shrink-0 mt-0.5" />
        <div className="space-y-1 text-[11px] leading-relaxed text-slate-300">
          <strong className="text-sky-300">Research & Demonstration Prototype Notice:</strong>
          <p>
            MULE-X is an empirical academic and applied research platform evaluating heterogeneous graph intelligence over the <strong>RBIH NFPC Phase 2 Challenge Dataset</strong> (160,153 benchmark accounts across 396 partitions). Records and counterparties are challenge dataset entities; this prototype is <strong>not integrated into live production core banking</strong>. Double-blind external banking compliance officer validation remains formally <strong>pending</strong>.
          </p>
        </div>
      </div>

      {/* 2. Top-Level Metric Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {/* Total Accounts */}
        <div className="glass-panel p-5 rounded-xl border border-border flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="text-xs font-mono text-slate-400 uppercase tracking-wider">
              Serving Dataset Scale
            </span>
            <Database className="w-4 h-4 text-sky-400" />
          </div>
          <div className="mt-4">
            <span className="text-2xl font-bold font-mono text-white">
              {healthLoading ? '...' : healthError || totalIndexed === null ? 'Unavailable' : totalIndexed.toLocaleString()}
            </span>
            <span className="text-xs text-slate-400 block mt-1 font-mono">
              Accounts Indexed • 396 Partitions
            </span>
          </div>
        </div>

        {/* Critical Risk Cohort */}
        <div className="glass-panel p-5 rounded-xl border border-red-500/20 bg-red-500/5 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="text-xs font-mono text-red-400 uppercase tracking-wider font-semibold">
              Critical Risk Queue
            </span>
            <AlertOctagon className="w-4 h-4 text-red-400" />
          </div>
          <div className="mt-4">
            <span className="text-2xl font-bold font-mono text-red-400">
              {queueLoading ? '...' : queueError || criticalCount === null ? 'Unavailable' : criticalCount.toLocaleString()}
            </span>
            <span className="text-xs text-red-300/80 block mt-1 font-mono">
              Score ≥ 0.85 • Immediate Review
            </span>
          </div>
        </div>

        {/* High Risk Cohort */}
        <div className="glass-panel p-5 rounded-xl border border-orange-500/20 bg-orange-500/5 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="text-xs font-mono text-orange-400 uppercase tracking-wider font-semibold">
              High Risk Queue
            </span>
            <AlertTriangle className="w-4 h-4 text-orange-400" />
          </div>
          <div className="mt-4">
            <span className="text-2xl font-bold font-mono text-orange-400">
              {highError ? 'Unavailable' : highCount !== null ? highCount.toLocaleString() : '...'}
            </span>
            <span className="text-xs text-orange-300/80 block mt-1 font-mono">
              0.68 ≤ Score &lt; 0.85 • Enhanced Due Diligence
            </span>
          </div>
        </div>

        {/* Decision Threshold */}
        <div className="glass-panel p-5 rounded-xl border border-border flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="text-xs font-mono text-slate-400 uppercase tracking-wider">
              Optimal F1 Threshold
            </span>
            <Scale className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="mt-4">
            <span className="text-2xl font-bold font-mono text-emerald-400">
              {metricsLoading
                ? '...'
                : metricsError || decisionThreshold === null
                ? 'Unavailable'
                : decisionThreshold.toFixed(2)}
            </span>
            <span className="text-xs text-slate-400 block mt-1 font-mono">
              {metricsLoading
                ? 'Loading registry benchmarks...'
                : metricsError || aucMetric === null
                ? 'Benchmarks unavailable'
                : `AUC-ROC: ${aucMetric.toFixed(4)} • ${
                    f1Metric !== null ? `F1: ${f1Metric.toFixed(4)}` : apMetric !== null ? `AP: ${apMetric.toFixed(4)}` : 'Registry Synced'
                  }`}
            </span>
          </div>
        </div>
      </div>

      {/* 3. Middle Section: Risk Distribution & Priority Queue */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left: Risk Tier Distribution */}
        <div className="glass-panel p-6 rounded-xl border border-border space-y-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-sm font-bold font-mono uppercase tracking-wider text-slate-200 flex items-center gap-2">
                <Layers className="w-4 h-4 text-sky-400" />
                Risk Cohort Distribution
              </h2>
              <span className="text-xs font-mono text-slate-400">100% Cohort Coverage</span>
            </div>

            <div className="space-y-4">
              {/* Critical */}
              <div>
                <div className="flex justify-between text-xs font-mono mb-1">
                  <span className="text-red-400 font-bold flex items-center gap-1.5">
                    <span className="w-2 h-2 rounded-full bg-red-400" />
                    CRITICAL (Score ≥ 0.85)
                  </span>
                  <span className="text-white font-bold">
                    {queueError ? 'Unavailable' : criticalCount !== null ? criticalCount.toLocaleString() : '...'}
                  </span>
                </div>
                <div className="w-full bg-[#080C14] rounded-full h-2 overflow-hidden border border-border">
                  <div
                    className="bg-red-500 h-2 rounded-full transition-all duration-500"
                    style={{
                      width: `${
                        criticalCount !== null && totalIndexed
                          ? Math.min(100, Math.max(3, (criticalCount / totalIndexed) * 100))
                          : 0
                      }%`,
                    }}
                  />
                </div>
              </div>

              {/* High */}
              <div>
                <div className="flex justify-between text-xs font-mono mb-1">
                  <span className="text-orange-400 font-bold flex items-center gap-1.5">
                    <span className="w-2 h-2 rounded-full bg-orange-400" />
                    HIGH (0.68 - 0.85)
                  </span>
                  <span className="text-white font-bold">
                    {highError ? 'Unavailable' : highCount !== null ? highCount.toLocaleString() : '...'}
                  </span>
                </div>
                <div className="w-full bg-[#080C14] rounded-full h-2 overflow-hidden border border-border">
                  <div
                    className="bg-orange-500 h-2 rounded-full transition-all duration-500"
                    style={{
                      width: `${
                        highCount !== null && totalIndexed
                          ? Math.min(100, Math.max(5, (highCount / totalIndexed) * 100))
                          : 0
                      }%`,
                    }}
                  />
                </div>
              </div>

              {/* Medium */}
              <div>
                <div className="flex justify-between text-xs font-mono mb-1">
                  <span className="text-amber-400 font-bold flex items-center gap-1.5">
                    <span className="w-2 h-2 rounded-full bg-amber-400" />
                    MEDIUM (0.40 - 0.68)
                  </span>
                  <span className="text-white font-bold">
                    {mediumError ? 'Unavailable' : mediumCount !== null ? mediumCount.toLocaleString() : '...'}
                  </span>
                </div>
                <div className="w-full bg-[#080C14] rounded-full h-2 overflow-hidden border border-border">
                  <div
                    className="bg-amber-500 h-2 rounded-full transition-all duration-500"
                    style={{
                      width: `${
                        mediumCount !== null && totalIndexed
                          ? Math.min(100, Math.max(8, (mediumCount / totalIndexed) * 100))
                          : 0
                      }%`,
                    }}
                  />
                </div>
              </div>

              {/* Low */}
              <div>
                <div className="flex justify-between text-xs font-mono mb-1">
                  <span className="text-emerald-400 font-bold flex items-center gap-1.5">
                    <span className="w-2 h-2 rounded-full bg-emerald-400" />
                    LOW (&lt; 0.40)
                  </span>
                  <span className="text-white font-bold">
                    {lowError ? 'Unavailable' : lowCount !== null ? lowCount.toLocaleString() : '...'}
                  </span>
                </div>
                <div className="w-full bg-[#080C14] rounded-full h-2 overflow-hidden border border-border">
                  <div
                    className="bg-emerald-500 h-2 rounded-full transition-all duration-500"
                    style={{
                      width: `${
                        lowCount !== null && totalIndexed
                          ? Math.min(100, (lowCount / totalIndexed) * 100)
                          : 0
                      }%`,
                    }}
                  />
                </div>
              </div>
            </div>
          </div>

          <div className="pt-4 border-t border-border/80">
            <Link
              to="/triage"
              className="w-full py-2.5 rounded-lg bg-surface border border-sky-500/30 text-sky-400 text-xs font-mono font-bold flex items-center justify-center gap-2 hover:bg-sky-500/10 hover:border-sky-500/60 transition-all"
            >
              <span>Explore Full Triage Queue</span>
              <ArrowRight className="w-4 h-4" />
            </Link>
          </div>
        </div>

        {/* Right: Top Priority Account Queue */}
        <div className="lg:col-span-2 glass-panel p-6 rounded-xl border border-border space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-bold font-mono uppercase tracking-wider text-slate-200 flex items-center gap-2">
              <ShieldAlert className="w-4 h-4 text-red-400" />
              Urgent Action Queue (Top Risk Accounts)
            </h2>
            <Link
              to="/triage"
              className="text-xs font-mono text-sky-400 hover:text-sky-300 flex items-center gap-1"
            >
              <span>View All</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="bg-[#080C14] text-slate-400 border-b border-border">
                <tr>
                  <th className="py-2.5 px-3 font-semibold">Account ID</th>
                  <th className="py-2.5 px-3 font-semibold">Risk Score</th>
                  <th className="py-2.5 px-3 font-semibold">Tier</th>
                  <th className="py-2.5 px-3 font-semibold">Status</th>
                  <th className="py-2.5 px-3 font-semibold">Leading Typology</th>
                  <th className="py-2.5 px-3 font-semibold text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border/60">
                {criticalQueue?.items.map((acc) => {
                  const badge = getRiskTierBadge(acc.risk_tier as any);
                  return (
                    <tr
                      key={acc.account_id}
                      onClick={() => navigate(`/accounts/${acc.account_id}`)}
                      className="hover:bg-surface-raised/50 cursor-pointer transition-colors"
                    >
                      <td className="py-3 px-3 font-bold text-sky-400">{acc.account_id}</td>
                      <td className="py-3 px-3 font-bold text-white">
                        {formatRiskScore(acc.risk_score)}
                      </td>
                      <td className="py-3 px-3">
                        <span
                          className={`px-2 py-0.5 rounded text-[10px] font-bold border ${badge.bg} ${badge.text} ${badge.border}`}
                        >
                          {acc.risk_tier}
                        </span>
                      </td>
                      <td className="py-3 px-3">
                        <span
                          className={`uppercase text-[11px] font-semibold ${
                            acc.account_status === 'frozen' ? 'text-red-400' : 'text-slate-300'
                          }`}
                        >
                          {acc.account_status}
                        </span>
                      </td>
                      <td className="py-3 px-3 text-slate-300">
                        {acc.top_indicator || 'Structuring Pattern'}
                      </td>
                      <td className="py-3 px-3 text-right">
                        <span className="text-sky-400 hover:underline inline-flex items-center gap-1 font-semibold">
                          Investigate <ArrowRight className="w-3 h-3" />
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* 4. Mandatory Evidentiary Governance Banner */}
      <div className="p-4 rounded-xl bg-amber-500/10 border border-amber-500/20 text-xs text-amber-200/90 flex items-start space-x-3">
        <AlertTriangle className="w-5 h-5 text-amber-400 flex-shrink-0 mt-0.5" />
        <div className="space-y-1">
          <span className="font-bold text-amber-300 block">
            Regulatory Compliance & Evidentiary Principle
          </span>
          <p className="leading-relaxed">
            Risk scores and triage priority ranks are empirical decision-support metrics fitted strictly prior to the observation cutoff.
            Under statutory banking standards and the Prevention of Money Laundering Act (PMLA), a high risk score does not constitute definitive legal proof of money mule culpability. All formal regulatory reporting (e.g. FIU-IND STR filings) requires corroborated transaction review and verified KYC audit.
          </p>
        </div>
      </div>
    </div>
  );
};
