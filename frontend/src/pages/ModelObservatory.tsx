import React, { useEffect, useState } from 'react';
import { apiClient } from '../api/client';
import { useAuthStore } from '../stores/auth-store';
import { ModelMetricsResponse, MonitoringObservatoryResponse } from '../types';
import {
  Cpu,
  Layers,
  Scale,
  TrendingUp,
  ShieldAlert,
  Info,
  CheckCircle,
  AlertTriangle,
  Activity,
} from 'lucide-react';

export const ModelObservatory: React.FC = () => {
  const { user } = useAuthStore();
  const [metrics, setMetrics] = useState<ModelMetricsResponse | null>(null);
  const [benchmark, setBenchmark] = useState<any>(null);
  const [monitoring, setMonitoring] = useState<MonitoringObservatoryResponse | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    apiClient
      .getModelMetrics()
      .then((res) => {
        setMetrics(res);
        setLoadError(null);
        setIsLoading(false);
      })
      .catch((err) => {
        console.error('Failed to load metrics:', err);
        setLoadError(err instanceof Error ? err.message : 'Unable to load model metrics');
        setIsLoading(false);
      });
    apiClient.getModelBenchmark().then(setBenchmark).catch(() => {});
    apiClient.getMonitoringSummary().then(setMonitoring).catch(() => {});
  }, []);

  if (isLoading) {
    return (
      <div className="max-w-7xl mx-auto px-4 py-20 text-center font-mono text-slate-400">
        <div className="inline-block animate-spin rounded-full h-8 w-8 border-2 border-sky-400 border-t-transparent mr-2" />
        Loading model performance benchmarks and calibration matrices...
      </div>
    );
  }

  if (loadError || !metrics || metrics.registry_available === false) {
    return (
      <div className="max-w-4xl mx-auto px-4 py-16">
        <div className="glass-panel p-8 rounded-xl border border-amber-500/40 bg-amber-950/20 text-center">
          <h2 className="text-lg font-bold text-amber-300 font-mono">
            Authoritative Model Registry Unavailable
          </h2>
          <p className="text-xs text-slate-300 mt-2">
            {loadError
              ? `Failed to fetch /api/v1/model-metrics: ${loadError}`
              : 'models/model_registry.json is unavailable or malformed. Synthetic fallback benchmarks are intentionally disabled.'}
          </p>
        </div>
      </div>
    );
  }

  const rocAuc = metrics.metrics.find((m) => m.metric_name === 'AUC-ROC')?.value;
  const avgPrecision = metrics.metrics.find((m) => m.metric_name === 'Average Precision')?.value;
  const f1Score = metrics.metrics.find((m) => m.metric_name === 'F1 Score')?.value;
  const bestThreshold = metrics.decision_threshold;
  const featureCount = metrics.features_count;
  const mulePrevalence = metrics.mule_class_prevalence;

  const ensembleData = [
    { name: 'LightGBM', weight: (metrics.ensemble_weights?.lightgbm ?? 0) * 100, color: '#10B981' },
    { name: 'XGBoost', weight: (metrics.ensemble_weights?.xgboost ?? 0) * 100, color: '#38BDF8' },
    { name: 'CatBoost', weight: (metrics.ensemble_weights?.catboost ?? 0) * 100, color: '#A855F7' },
  ];

  const calibrationComparison = [
    {
      method: 'Prevalence Baseline',
      brier: null as number | null,
      ece: null as number | null,
      auc: 0.5,
      pr: mulePrevalence ?? null,
    },
    {
      method: `${metrics.score_transform ?? 'Calibrated Serving Score'} [Production]`,
      brier: metrics.brier_score ?? null,
      ece: metrics.expected_calibration_error ?? null,
      auc: rocAuc ?? null,
      pr: avgPrecision ?? null,
    },
  ];

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
      {/* Header */}
      <div className="border-b border-border pb-6">
        <div className="flex items-center space-x-3">
          <Cpu className="w-7 h-7 text-sky-400" />
          <h1 className="text-2xl font-bold tracking-tight text-white font-mono">
            Model Observatory & Artifact Provenance
          </h1>
        </div>
        <p className="text-sm text-slate-400 mt-1">
          Frozen model registry claims (v2.2), 5-fold ensemble weight distribution, and nested out-of-fold calibration evaluation.
        </p>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 font-mono">
        <div className="glass-panel p-5 rounded-xl border border-border">
          <span className="text-xs text-slate-400 block uppercase">ROC-AUC</span>
          <span className="text-3xl font-bold text-white mt-1 block">
            {rocAuc != null ? rocAuc.toFixed(5) : 'N/A'}
          </span>
          <span className="text-[11px] text-slate-400 mt-1 block">5-Fold Customer-Grouped OOF</span>
        </div>

        <div className="glass-panel p-5 rounded-xl border border-border">
          <span className="text-xs text-slate-400 block uppercase">Average Precision (PR-AUC)</span>
          <span className="text-3xl font-bold text-sky-400 mt-1 block">
            {avgPrecision != null ? avgPrecision.toFixed(5) : 'N/A'}
          </span>
          <span className="text-[11px] text-slate-400 mt-1 block">
            {mulePrevalence != null
              ? `Positive Prevalence Baseline: ${mulePrevalence.toFixed(5)}`
              : 'Authoritative Registry Metric'}
          </span>
        </div>

        <div className="glass-panel p-5 rounded-xl border border-border">
          <span className="text-xs text-slate-400 block uppercase">F1 Score</span>
          <span className="text-3xl font-bold text-emerald-400 mt-1 block">
            {f1Score != null ? f1Score.toFixed(5) : 'N/A'}
          </span>
          <span className="text-[11px] text-slate-400 mt-1 block">
            At Threshold = {bestThreshold != null ? bestThreshold.toFixed(2) : 'N/A'}
          </span>
        </div>

        <div className="glass-panel p-5 rounded-xl border border-border">
          <span className="text-xs text-slate-400 block uppercase">Engineered Features</span>
          <span className="text-3xl font-bold text-indigo-400 mt-1 block">
            {featureCount != null ? featureCount : 'N/A'}
          </span>
          <span className="text-[11px] text-slate-400 mt-1 block">Leakage-Free (Post-Flag Excluded)</span>
        </div>
      </div>

      {/* Governance & Methodology Notices */}
      <div className="glass-panel p-5 rounded-xl border border-amber-500/30 bg-amber-500/5 space-y-3">
        <div className="flex items-start space-x-3">
          <AlertTriangle className="w-5 h-5 text-amber-400 flex-shrink-0 mt-0.5" />
          <div className="space-y-1.5 text-xs font-mono">
            <span className="font-bold text-amber-300 uppercase tracking-wider block">
              G0 Scientific Audit Governance Boundaries & Frozen Claims
            </span>
            <ul className="list-disc list-inside space-y-1 text-slate-300">
              <li>
                <strong>Validation Protocol:</strong> Customer-grouped 5-fold cross-validation is an <em>internal validation protocol</em> across 96,091 accounts; no genuinely untouched labeled holdout exists in the dataset.
              </li>
              <li>
                <strong>External Generalization:</strong> External temporal generalization (post-July 2025) and cross-institution portability remain unverified.
              </li>
              <li>
                <strong>Practitioner Review:</strong> Verification rules are deterministically evaluated in code; independent double-blind external AML officer evaluation is pending.
              </li>
              <li>
                <strong>Separation of Concerns:</strong> Ranking discrimination (ROC-AUC / AP) is reported independently from probabilistic calibration (ECE / Brier score).
              </li>
            </ul>
          </div>
        </div>
      </div>

      {/* Ensemble Composition & Architecture */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="glass-panel p-6 rounded-xl border border-border space-y-4">
          <h3 className="text-sm font-bold uppercase tracking-wider text-slate-200 flex items-center gap-2">
            <Layers className="w-4 h-4 text-sky-400" />
            Ensemble Architecture
          </h3>
          <p className="text-xs text-slate-300">
            A weighted soft-voting ensemble combining three gradient-boosted decision tree architectures trained across 5 customer-grouped folds:
          </p>

          <div className="space-y-3 pt-2 font-mono text-xs">
            {ensembleData.map((m) => (
              <div key={m.name} className="flex items-center justify-between p-2.5 rounded-lg bg-[#080C14] border border-border">
                <span className="flex items-center gap-2 text-white">
                  <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: m.color }} />
                  {m.name}
                </span>
                <span className="font-bold" style={{ color: m.color }}>
                  {m.weight.toFixed(0)}% Weight
                </span>
              </div>
            ))}
          </div>

          <div className="pt-2 text-xs text-slate-400 font-mono space-y-1">
            <div>
              <span>Score Calibration: </span>
              <span className="text-sky-300 font-bold">{metrics.score_transform}</span>
            </div>
            <div>
              <span>Model Version: </span>
              <span className="text-slate-300 font-bold">{metrics.model_version}</span>
            </div>
          </div>
        </div>

        {/* Calibration Comparison Table */}
        <div className="lg:col-span-2 glass-panel p-6 rounded-xl border border-border space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold uppercase tracking-wider text-slate-200 flex items-center gap-2">
              <Scale className="w-4 h-4 text-emerald-400" />
              Independent 5-Fold Nested Calibration Benchmark
            </h3>
            <span className="text-xs font-mono text-emerald-400 bg-emerald-500/10 px-2 py-0.5 rounded border border-emerald-500/20">
              Zero Leakage
            </span>
          </div>

          <p className="text-xs text-slate-400">
            Independent evaluation conducted on 96,091 training accounts where calibration parameters were fitted strictly on training folds and tested on out-of-fold validation cohorts:
          </p>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="bg-[#080C14] uppercase text-slate-400 border-b border-border">
                <tr>
                  <th className="py-2.5 px-3">Calibration Method</th>
                  <th className="py-2.5 px-3">Brier Score</th>
                  <th className="py-2.5 px-3">ECE (10 Bins)</th>
                  <th className="py-2.5 px-3">ROC-AUC</th>
                  <th className="py-2.5 px-3">PR-AUC (AP)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border/60">
                {calibrationComparison.map((row) => (
                  <tr key={row.method} className="hover:bg-surface-raised/40 transition-colors">
                    <td className="py-2.5 px-3 font-bold text-white">{row.method}</td>
                    <td className="py-2.5 px-3 text-slate-300">
                      {row.brier != null ? row.brier.toFixed(5) : 'N/A'}
                    </td>
                    <td className="py-2.5 px-3 text-sky-400 font-bold">
                      {row.ece != null ? `${(row.ece * 100).toFixed(2)}%` : 'N/A'}
                    </td>
                    <td className="py-2.5 px-3 text-slate-300">
                      {row.auc != null ? row.auc.toFixed(4) : 'N/A'}
                    </td>
                    <td className="py-2.5 px-3 text-slate-300">
                      {row.pr != null ? row.pr.toFixed(4) : 'N/A'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="p-3 rounded-lg bg-[#080C14] border border-border text-xs text-slate-400 space-y-1">
            <span className="font-bold text-slate-300 block">Production Risk Policy Decision</span>
            <p>
              The {metrics.score_transform ?? 'serving'} transform is retained as the serving score because it was selected to maximize grid F1 (
              {f1Score != null ? f1Score.toFixed(4) : 'N/A'} at threshold{' '}
              {bestThreshold != null ? bestThreshold.toFixed(2) : 'N/A'}). Model outputs are served with an explicit disclaimer (
              <code className="text-sky-300 font-mono">is_calibrated: false</code>) so analysts interpret scores as priority rankings rather than real-world probabilities.
            </p>
          </div>
        </div>
      </div>

      {/* Phase 3 Multi-Model Benchmark (GBDT vs Temporal Transformer vs Meta-Fusion) */}
      {benchmark?.available && benchmark?.models && (
        <div className="glass-panel p-6 rounded-xl border border-border space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-bold uppercase tracking-wider text-white flex items-center gap-2">
              <Cpu className="w-4 h-4 text-sky-400" />
              <span>Phase 3 Cross-Modal OOF Benchmark ({benchmark.cohort_accounts?.toLocaleString()} Accounts)</span>
            </h3>
            <span className="text-[11px] font-mono text-slate-400">{benchmark.validation_disclaimer}</span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="bg-[#080C14] uppercase text-slate-400 border-b border-border">
                <tr>
                  <th className="py-2 px-3">Model Variant</th>
                  <th className="py-2 px-3">Pooled AP</th>
                  <th className="py-2 px-3">ROC-AUC</th>
                  <th className="py-2 px-3">P@2500 / R@2500</th>
                  <th className="py-2 px-3">FP / 1000 (@0.50)</th>
                  <th className="py-2 px-3">Brier / ECE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border/60">
                {Object.entries(benchmark.models).map(([name, m]: [string, any]) => (
                  <tr key={name} className="hover:bg-surface-raised/40">
                    <td className="py-2 px-3 text-white font-semibold">{name}</td>
                    <td className="py-2 px-3 text-emerald-400 font-bold">{m.pooled_ap?.toFixed(6)}</td>
                    <td className="py-2 px-3 text-sky-300">{m.pooled_roc_auc?.toFixed(6)}</td>
                    <td className="py-2 px-3 text-slate-300">
                      {m.at_k?.['2500']?.precision_at_k?.toFixed(4)} / {m.at_k?.['2500']?.recall_at_k?.toFixed(4)}
                    </td>
                    <td className="py-2 px-3 text-slate-300">{m.threshold_0_50?.fp_per_1000_accounts?.toFixed(2)}</td>
                    <td className="py-2 px-3 text-slate-300">
                      {m.calibration?.is_calibrated
                        ? `${m.calibration.brier_score?.toFixed(5)} / ${m.calibration.ece_10bin?.toFixed(5)}`
                        : 'Withheld (Uncalibrated)'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Phase 3 Drift Monitoring & Alerts */}
      {monitoring?.report_available && (
        <div className="glass-panel p-6 rounded-xl border border-border space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-bold uppercase tracking-wider text-white flex items-center gap-2">
              <Activity className="w-4 h-4 text-amber-400" />
              <span>Model & Feature Drift Observatory ({monitoring.reference_window} vs {monitoring.comparison_window})</span>
            </h3>
            <span className="px-2.5 py-0.5 rounded-full text-xs font-mono border bg-amber-500/10 text-amber-300 border-amber-500/30">
              Status: {monitoring.overall_status}
            </span>
          </div>
          <p className="text-xs text-slate-400">{monitoring.drift_disclaimer}</p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="bg-[#080C14] uppercase text-slate-400 border-b border-border">
                <tr>
                  <th className="py-2 px-3">Dimension</th>
                  <th className="py-2 px-3">Metric / Feature</th>
                  <th className="py-2 px-3">PSI</th>
                  <th className="py-2 px-3">KS Stat (p)</th>
                  <th className="py-2 px-3">JSD</th>
                  <th className="py-2 px-3">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border/60">
                {monitoring.metrics.map((m) => (
                  <tr key={`${m.dimension}-${m.feature_or_metric}`} className="hover:bg-surface-raised/40">
                    <td className="py-2 px-3 text-slate-400">{m.dimension}</td>
                    <td className="py-2 px-3 text-white font-semibold">{m.feature_or_metric}</td>
                    <td className="py-2 px-3 text-sky-300">{m.psi?.toFixed(4)}</td>
                    <td className="py-2 px-3 text-slate-300">
                      {m.ks_statistic?.toFixed(4)} ({m.ks_pvalue?.toExponential(2)})
                    </td>
                    <td className="py-2 px-3 text-slate-300">{m.js_divergence?.toFixed(5)}</td>
                    <td className="py-2 px-3">
                      <span className={m.status === 'OK' ? 'text-emerald-400' : 'text-amber-300'}>{m.status}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {monitoring.alerts.length > 0 && (
            <div className="space-y-2 pt-2">
              <div className="text-xs font-mono font-bold text-slate-300 uppercase">Active Monitoring Alerts</div>
              {monitoring.alerts.map((al) => (
                <div key={al.alert_id} className="p-2.5 rounded bg-[#080C14] border border-border flex flex-wrap justify-between items-center gap-2 text-xs font-mono">
                  <span className="text-slate-200">{al.message}</span>
                  {al.acknowledged ? (
                    <span className="text-emerald-400">Ack by {al.acknowledged_by}</span>
                  ) : user && (user.role === 'SUPERVISOR' || user.role === 'ADMIN') ? (
                    <button
                      onClick={() =>
                        apiClient.acknowledgeMonitoringAlert(al.alert_id).then(() => apiClient.getMonitoringSummary().then(setMonitoring))
                      }
                      className="px-2.5 py-1 rounded bg-sky-500 text-slate-950 font-bold"
                    >
                      Acknowledge
                    </button>
                  ) : (
                    <span className="text-amber-300">Supervisor Ack Pending</span>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
