import React, { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Cell,
  RadarChart,
  Radar,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  Legend,
} from 'recharts';
import {
  Activity,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Database,
  GitBranch,
  Layers,
  Lock,
  Network,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Wrench,
} from 'lucide-react';
import { operationsApi } from '../services/operationsApi';
import { formatCompactNumber, formatObservedTimestamp } from '../utils/confidentiality';

type SectionTab = 'all' | 'pipeline' | 'features' | 'strength' | 'maintenance';

const DOMAIN_COLORS: Record<string, string> = {
  'Graph & Topology': '#ff3d00',
  'Pass-Through & Velocity': '#15191e',
  'Causal Alerts & Liens': '#d97706',
  'Branch & Recruitment': '#0284c7',
  'Core Txn & Peer': '#4f46e5',
  'Temporal & Lifecycle': '#0d9488',
  'Anomaly & Structuring': '#9333ea',
  'Digital & Identity': '#059669',
};

const MODEL_SERIES_COLORS = {
  q_lgb_et_v2: '#ff3d00',
  q_cb_gpu_v2: '#15191e',
  q_graph_lgb: '#0284c7',
  q_lgb_std_v2: '#0d9488',
};

export const ModelIntelligencePage: React.FC = () => {
  const [activeTab, setActiveTab] = useState<SectionTab>('all');
  const [selectedStageId, setSelectedStageId] = useState<string>('ensemble');
  const [selectedModelId, setSelectedModelId] = useState<string>('q_lgb_et_v2');
  const [selectedDomain, setSelectedDomain] = useState<string>('ALL');

  const { data, isLoading, isError, refetch, isFetching } = useQuery({
    queryKey: ['operations-model-intelligence'],
    queryFn: ({ signal }) => operationsApi.getModelIntelligence(signal),
    staleTime: 60000,
  });

  const activeStage = useMemo(() => {
    if (!data?.pipeline_stages?.length) return null;
    return data.pipeline_stages.find((s) => s.stage_id === selectedStageId) ?? data.pipeline_stages[0];
  }, [data, selectedStageId]);

  const activeModel = useMemo(() => {
    if (!data?.model_feature_contributions?.length) return null;
    return data.model_feature_contributions.find((m) => m.model_id === selectedModelId) ?? data.model_feature_contributions[0];
  }, [data, selectedModelId]);

  const availableDomains = useMemo(() => {
    if (!activeModel) return [];
    const set = new Set(activeModel.features.map((f) => f.domain));
    return Array.from(set);
  }, [activeModel]);

  const filteredFeatures = useMemo(() => {
    if (!activeModel) return [];
    if (selectedDomain === 'ALL') return activeModel.features.slice(0, 14);
    return activeModel.features.filter((f) => f.domain === selectedDomain).slice(0, 14);
  }, [activeModel, selectedDomain]);

  const radarData = useMemo(() => {
    if (!data?.strength_pillars) return [];
    return data.strength_pillars.map((p) => ({
      axis: p.pillar
        .replace('Zero-Leakage ', '')
        .replace('Multi-Model ', '')
        .replace('Multi-Hop ', '')
        .replace('Cross-Bank ', '')
        .replace(' & Drift Defence', '')
        .replace(' & Artifact Integrity', ''),
      strength: p.radar_index,
      fullPillar: p.pillar,
    }));
  }, [data]);

  if (isLoading) {
    return (
      <div className="space-y-4">
        <div className="h-28 rounded-[12px] bg-white border border-[#e3e6ed] animate-pulse" />
        <div className="grid grid-cols-2 lg:grid-cols-6 gap-3">
          {Array.from({ length: 6 }).map((_, i) => (
            <div key={i} className="h-24 rounded-[12px] bg-white border border-[#e3e6ed] animate-pulse" />
          ))}
        </div>
        <div className="h-96 rounded-[12px] bg-white border border-[#e3e6ed] animate-pulse" />
      </div>
    );
  }

  if (isError || !data) {
    return (
      <div className="mulex-card p-6 max-w-xl">
        <h2 className="text-[18px] heading-tight">Unable to load Model Intelligence telemetry</h2>
        <p className="text-[13px] text-[#60646c] mt-1">
          Verify the FastAPI operations backend is reachable at <code className="font-mono">/api/v1/operations/model-intelligence</code>.
        </p>
        <button type="button" onClick={() => refetch()} className="mulex-btn-primary mt-4">
          Retry Connection
        </button>
      </div>
    );
  }

  const stats = data.summary_stats;
  const showSection = (sec: Exclude<SectionTab, 'all'>) => activeTab === 'all' || activeTab === sec;

  return (
    <div className="w-full space-y-5">
      {/* Executive Page Header */}
      <section className="mulex-card p-5 bg-white space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1 max-w-3xl">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-mono text-[11px] uppercase tracking-[0.06em] text-[#ff3d00]">
                Model Intelligence & Maintenance Tracking
              </span>
              <span className="text-[#e3e6ed]">•</span>
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-[6px] bg-[#f3f3f7] border border-[#e3e6ed] font-mono text-[10.5px] text-[#15191e]">
                <Lock className="w-3 h-3 text-[#ff3d00]" />
                <span>Phase 2 Benchmarks Sealed</span>
              </span>
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-[6px] bg-emerald-50 border border-emerald-200 font-mono text-[10.5px] text-emerald-800">
                <ShieldCheck className="w-3 h-3" />
                <span>{stats.protected_artifacts_matched}/{stats.protected_artifacts_total} SHA-256 Verified</span>
              </span>
            </div>
            <h1 className="text-[28px] lg:text-[32px] leading-[1.12] heading-tight">
              MULE-X Model Architecture, Feature Contributions & Lifecycle Tracking
            </h1>
            <p className="text-[13.5px] text-[#60646c] leading-relaxed">
              {data.confidentiality_notice}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => refetch()}
              className="mulex-btn-secondary h-[36px] text-[12.5px]"
              disabled={isFetching}
            >
              <RefreshCw className={`w-3.5 h-3.5 ${isFetching ? 'animate-spin' : ''}`} />
              <span>Refresh Telemetry</span>
            </button>
            <Link to="/overview" className="mulex-btn-primary h-[36px] text-[12.5px]">
              <span>Investigation Overview</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>
        </div>

        {/* Section Filter Pills */}
        <div className="flex flex-wrap items-center justify-between gap-3 pt-3 border-t border-[#e3e6ed]">
          <div className="flex flex-wrap items-center gap-1.5">
            {(
              [
                { id: 'all', label: 'Complete Showcase' },
                { id: 'pipeline', label: 'How Models Work' },
                { id: 'features', label: 'Feature Contribution Graphs' },
                { id: 'strength', label: 'Architectural Strength & Leakage Audit' },
                { id: 'maintenance', label: 'Model Maintenance & Stack Used' },
              ] as Array<{ id: SectionTab; label: string }>
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`px-3 py-1.5 rounded-[9px] text-[12.5px] font-medium transition-colors border ${
                  activeTab === tab.id
                    ? 'bg-[#15191e] text-white border-[#15191e]'
                    : 'bg-[#f3f3f7] text-[#60646c] border-[#e3e6ed] hover:text-[#15191e] hover:bg-white'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
          <div className="font-mono text-[10.5px] text-[#6f737b]">
            Registry: {data.maintenance_tracking.registry_meta.registry_version} • Index: {data.maintenance_tracking.graph_index_version}
          </div>
        </div>
      </section>

      {/* Top Structural KPI Strip (Zero Evaluation Scores) */}
      <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-3">
        <div className="mulex-card p-4 space-y-1">
          <div className="flex items-center justify-between text-[#60646c] text-[12px]">
            <span>Stacked Models</span>
            <Cpu className="w-4 h-4 text-[#ff3d00]" />
          </div>
          <div className="text-[26px] font-medium tracking-[-0.03em] text-[#15191e] leading-none">
            {stats.total_models} Models
          </div>
          <div className="text-[11px] text-[#60646c]">{stats.model_families} orthogonal model families</div>
        </div>

        <div className="mulex-card p-4 space-y-1">
          <div className="flex items-center justify-between text-[#60646c] text-[12px]">
            <span>Feature Suites</span>
            <Layers className="w-4 h-4 text-[#15191e]" />
          </div>
          <div className="text-[22px] font-mono font-bold tracking-[-0.03em] text-[#15191e] leading-none pt-1">
            {stats.feature_suites.join(' / ')}
          </div>
          <div className="text-[11px] text-[#60646c]">4 multi-resolution feature stores</div>
        </div>

        <div className="mulex-card p-4 space-y-1">
          <div className="flex items-center justify-between text-[#60646c] text-[12px]">
            <span>Explainable Patterns</span>
            <Sparkles className="w-4 h-4 text-[#ff3d00]" />
          </div>
          <div className="text-[26px] font-medium tracking-[-0.03em] text-[#15191e] leading-none">
            {stats.explainable_patterns} Signals
          </div>
          <div className="text-[11px] text-[#60646c]">4 rules • 6 motifs • 5 graph patterns</div>
        </div>

        <div className="mulex-card p-4 space-y-1">
          <div className="flex items-center justify-between text-[#60646c] text-[12px]">
            <span>Harmonised Scale</span>
            <Database className="w-4 h-4 text-[#15191e]" />
          </div>
          <div className="text-[26px] font-medium tracking-[-0.03em] text-[#15191e] leading-none">
            {formatCompactNumber(stats.accounts_analysed)}
          </div>
          <div className="text-[11px] text-[#60646c]">
            {formatCompactNumber(stats.transactions_processed)} txns • {stats.banks_harmonised} banks
          </div>
        </div>

        <div className="mulex-card p-4 space-y-1">
          <div className="flex items-center justify-between text-[#60646c] text-[12px]">
            <span>Leakage Audit</span>
            <ShieldCheck className="w-4 h-4 text-emerald-600" />
          </div>
          <div className="text-[26px] font-medium tracking-[-0.03em] text-emerald-700 leading-none">
            {stats.cross_fold_leakage_count} Leaks
          </div>
          <div className="text-[11px] text-[#60646c]">
            {stats.identity_clusters_isolated.toLocaleString()} identity clusters isolated
          </div>
        </div>

        <div className="mulex-card p-4 space-y-1">
          <div className="flex items-center justify-between text-[#60646c] text-[12px]">
            <span>Artifact Integrity</span>
            <Wrench className="w-4 h-4 text-[#15191e]" />
          </div>
          <div className="text-[26px] font-medium tracking-[-0.03em] text-[#15191e] leading-none">
            {stats.protected_artifacts_matched} / {stats.protected_artifacts_total}
          </div>
          <div className="text-[11px] text-[#60646c]">Frozen SHA-256 locks matched</div>
        </div>
      </div>

      {/* SECTION 1: HOW THE MODELS WORK (Interactive Architecture Flow Graph) */}
      {showSection('pipeline') && (
        <section className="mulex-card p-5 bg-white space-y-5">
          <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[#e3e6ed] pb-3.5">
            <div>
              <div className="font-mono text-[10.5px] uppercase tracking-[0.06em] text-[#ff3d00]">
                End-to-End Inference & Training Architecture
              </div>
              <h2 className="text-[20px] heading-tight mt-0.5">How MULE-X Models Work Together</h2>
              <p className="text-[12.5px] text-[#60646c] mt-0.5">
                Click any pipeline stage below to inspect exact inputs, multi-model orchestration, and zero-leakage controls.
              </p>
            </div>
            <span className="px-2.5 py-1 rounded-[8px] bg-[#f3f3f7] border border-[#e3e6ed] font-mono text-[10.5px] text-[#15191e]">
              5-Stage Interactive Signal Flow
            </span>
          </div>

          {/* Interactive 5-Node Horizontal Pipeline Graph */}
          <div className="grid grid-cols-1 md:grid-cols-5 gap-2.5">
            {data.pipeline_stages.map((stage, idx) => {
              const selected = activeStage?.stage_id === stage.stage_id;
              return (
                <button
                  key={stage.stage_id}
                  type="button"
                  onClick={() => setSelectedStageId(stage.stage_id)}
                  className={`relative text-left p-3.5 rounded-[12px] border transition-all flex flex-col justify-between gap-2 ${
                    selected
                      ? 'bg-[#000710] text-white border-[#ff3d00] shadow-md'
                      : 'bg-[#fcfcfd] text-[#15191e] border-[#e3e6ed] hover:border-[#ff3d00]/50 hover:bg-white'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span
                      className={`font-mono text-[11px] font-bold px-2 py-0.5 rounded-[6px] ${
                        selected ? 'bg-[#ff3d00] text-white' : 'bg-[#f3f3f7] text-[#15191e]'
                      }`}
                    >
                      STEP {stage.step}
                    </span>
                    <span
                      className={`font-mono text-[9.5px] uppercase tracking-[0.05em] ${
                        selected ? 'text-[#ff7a52]' : 'text-[#6f737b]'
                      }`}
                    >
                      {stage.tag}
                    </span>
                  </div>
                  <div>
                    <div className="text-[13.5px] font-semibold leading-snug">{stage.title}</div>
                    <div className={`text-[11px] mt-1 leading-snug ${selected ? 'text-slate-300' : 'text-[#60646c]'}`}>
                      {stage.subtitle}
                    </div>
                  </div>
                  {idx < data.pipeline_stages.length - 1 && (
                    <span
                      className="hidden md:flex absolute -right-2.5 top-1/2 -translate-y-1/2 z-10 w-5 h-5 rounded-full bg-white border border-[#e3e6ed] items-center justify-center text-[#ff3d00] shadow-xs"
                      aria-hidden="true"
                    >
                      <ArrowRight className="w-3 h-3" />
                    </span>
                  )}
                </button>
              );
            })}
          </div>

          {/* Selected Stage Deep-Dive + Parallel Ensemble Topology Diagram */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
            {/* Active Stage Inspector (5 cols) */}
            {activeStage && (
              <div className="xl:col-span-5 p-4 rounded-[12px] bg-[#f3f3f7]/80 border border-[#e3e6ed] space-y-3.5">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-[10.5px] uppercase tracking-[0.06em] text-[#ff3d00] font-bold">
                    Stage {activeStage.step} Inspector — {activeStage.tag}
                  </span>
                  <span className="px-2 py-0.5 rounded bg-emerald-50 border border-emerald-200 font-mono text-[10px] text-emerald-800">
                    VERIFIED
                  </span>
                </div>
                <div>
                  <h3 className="text-[16px] font-semibold text-[#15191e]">{activeStage.title}</h3>
                  <p className="text-[12.5px] text-[#60646c] mt-1 leading-relaxed">{activeStage.description}</p>
                </div>
                <div className="space-y-1.5">
                  <div className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#6f737b]">
                    Verified Inputs & Components
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {activeStage.inputs.map((inp) => (
                      <span
                        key={inp}
                        className="px-2.5 py-1 rounded-[7px] bg-white border border-[#e3e6ed] text-[11.5px] text-[#15191e] font-medium"
                      >
                        {inp}
                      </span>
                    ))}
                  </div>
                </div>
                <div className="space-y-1.5 pt-2 border-t border-[#e3e6ed]">
                  <div className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#6f737b]">
                    Engineering Guarantees
                  </div>
                  <ul className="space-y-1">
                    {activeStage.guarantees.map((g) => (
                      <li key={g} className="flex items-start gap-2 text-[12px] text-[#15191e]">
                        <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 mt-0.5 flex-shrink-0" />
                        <span>{g}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            )}

            {/* Parallel Ensemble Flow Visual Graph (7 cols — dark fintech intelligence panel) */}
            <div className="xl:col-span-7 p-4 rounded-[12px] bg-[#000710] text-white border border-[#1d2635] space-y-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#ff5900]">
                    Multi-Family Parallel Signal Topology
                  </div>
                  <h3 className="text-[15px] font-medium text-white">
                    How 5 Orthogonal Model Families Converge Into Explainable Triage
                  </h3>
                </div>
                <span className="font-mono text-[10px] px-2 py-0.5 rounded bg-white/10 text-slate-200">
                  11 Base & Stack Models
                </span>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-12 gap-2.5 items-center">
                {/* Left Column: 5 Parallel Learners */}
                <div className="sm:col-span-6 space-y-1.5">
                  {[
                    { name: 'LightGBM ExtraTrees (×4)', sub: '293–331 feats • Neg-regime & liens', color: 'border-[#ff3d00]/60 bg-[#ff3d00]/10' },
                    { name: 'CatBoost GPU Oblivious (×4)', sub: '293–331 feats • Branch EB & peer', color: 'border-sky-400/50 bg-sky-500/10' },
                    { name: 'Pure Graph Challenger (×1)', sub: '143 pure 2-hop CSR feats (0 KYC)', color: 'border-emerald-400/50 bg-emerald-500/10' },
                    { name: 'LightGBM Greedy V2 (×1)', sub: '293 feats • Leaf-wise path-smoothed', color: 'border-teal-400/50 bg-teal-500/10' },
                    { name: 'NFPC v7 Serving Core (×1)', sub: '128 feats • LGB 60% / XGB 35% / CB 5%', color: 'border-amber-400/50 bg-amber-500/10' },
                  ].map((node) => (
                    <div key={node.name} className={`px-3 py-2 rounded-[9px] border ${node.color}`}>
                      <div className="text-[12px] font-medium text-white leading-tight">{node.name}</div>
                      <div className="font-mono text-[10px] text-slate-300 mt-0.5">{node.sub}</div>
                    </div>
                  ))}
                </div>

                {/* Middle Connector */}
                <div className="sm:col-span-1 hidden sm:flex flex-col items-center justify-center text-[#ff5900]">
                  <GitBranch className="w-5 h-5" />
                  <div className="w-[1px] h-14 bg-gradient-to-b from-[#ff5900]/20 via-[#ff5900] to-[#ff5900]/20 my-1" />
                  <ArrowRight className="w-4 h-4" />
                </div>

                {/* Right Column: Meta-Stacker + Explainability + Human Queue */}
                <div className="sm:col-span-5 space-y-2.5">
                  <div className="p-3 rounded-[10px] bg-white/[0.06] border border-[#ff3d00]/50 space-y-1">
                    <div className="font-mono text-[9.5px] uppercase text-[#ff7a52]">Consensus Calibration</div>
                    <div className="text-[13px] font-semibold text-white">Per-Bank Symmetric Meta-Stacker</div>
                    <div className="text-[11px] text-slate-300 leading-snug">
                      Rank-aligned OOF combination enforcing strict Public/Private quarterly window parity across all 5 banks.
                    </div>
                  </div>

                  <div className="p-3 rounded-[10px] bg-white/[0.06] border border-white/15 space-y-1">
                    <div className="font-mono text-[9.5px] uppercase text-emerald-300">Explainability Binding</div>
                    <div className="text-[13px] font-semibold text-white">15 Verifiable Behavioral Patterns</div>
                    <div className="text-[11px] text-slate-300 leading-snug">
                      EvidenceEngine (4 rules) + MotifEngine (6 temporal motifs) + GraphIntelligence (5 multi-hop topologies).
                    </div>
                  </div>

                  <div className="p-2.5 rounded-[10px] bg-[#ff3d00]/15 border border-[#ff3d00]/40 flex items-center justify-between gap-2">
                    <div>
                      <div className="text-[12px] font-semibold text-white">Human Investigator Queue</div>
                      <div className="font-mono text-[10px] text-orange-200">Advisory suspicion • Supervisor sign-off</div>
                    </div>
                    <Network className="w-4 h-4 text-[#ff5900] flex-shrink-0" />
                  </div>
                </div>
              </div>
            </div>
          </div>
        </section>
      )}

      {/* SECTION 2: INDIVIDUAL FEATURE CONTRIBUTIONS & CROSS-MODEL GRAPHS */}
      {showSection('features') && (
        <section className="space-y-4">
          {/* Individual Feature Contribution Explorer */}
          <div className="mulex-card p-5 bg-white space-y-4">
            <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[#e3e6ed] pb-3.5">
              <div>
                <div className="font-mono text-[10.5px] uppercase tracking-[0.06em] text-[#ff3d00]">
                  Individual Feature Attribution (Live Artifact Gain Shares)
                </div>
                <h2 className="text-[20px] heading-tight mt-0.5">
                  How Individual Features Contribute to Each Model
                </h2>
                <p className="text-[12.5px] text-[#60646c] mt-0.5">
                  Select any trained model family below to inspect exact relative feature gain share (%) across its strongest individual engineered signals.
                </p>
              </div>
              <span className="font-mono text-[10.5px] px-2.5 py-1 rounded-[8px] bg-[#f3f3f7] border border-[#e3e6ed] text-[#60646c]">
                Normalized Gain Share (%) • Not an Evaluation Score
              </span>
            </div>

            {/* Interactive Model Switcher */}
            <div className="flex flex-wrap items-center gap-2">
              {data.model_feature_contributions.map((m) => {
                const isSelected = activeModel?.model_id === m.model_id;
                return (
                  <button
                    key={m.model_id}
                    type="button"
                    onClick={() => {
                      setSelectedModelId(m.model_id);
                      setSelectedDomain('ALL');
                    }}
                    className={`px-3 py-2 rounded-[10px] border text-left transition-all ${
                      isSelected
                        ? 'bg-[#15191e] text-white border-[#15191e] shadow-sm'
                        : 'bg-[#fcfcfd] text-[#15191e] border-[#e3e6ed] hover:border-[#ff3d00]/40'
                    }`}
                  >
                    <div className="text-[12.5px] font-medium leading-tight">{m.model_name}</div>
                    <div className={`font-mono text-[10px] mt-0.5 ${isSelected ? 'text-[#ff7a52]' : 'text-[#6f737b]'}`}>
                      {m.feature_count} engineered features
                    </div>
                  </button>
                );
              })}
            </div>

            {/* Active Model Specialization Note + Domain Filter Pills */}
            {activeModel && (
              <div className="p-3.5 rounded-[10px] bg-[#f3f3f7]/80 border border-[#e3e6ed] flex flex-wrap items-center justify-between gap-3">
                <div className="text-[12.5px] text-[#15191e] max-w-3xl">
                  <span className="font-mono text-[10.5px] uppercase text-[#ff3d00] font-bold mr-2">
                    {activeModel.family}:
                  </span>
                  <span>{activeModel.specialization}</span>
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => setSelectedDomain('ALL')}
                    className={`px-2.5 py-1 rounded-[7px] text-[11px] font-medium border transition-colors ${
                      selectedDomain === 'ALL'
                        ? 'bg-[#ff3d00] text-white border-[#ff3d00]'
                        : 'bg-white text-[#60646c] border-[#e3e6ed] hover:text-[#15191e]'
                    }`}
                  >
                    All Domains
                  </button>
                  {availableDomains.map((dom) => (
                    <button
                      key={dom}
                      type="button"
                      onClick={() => setSelectedDomain(dom)}
                      className={`px-2.5 py-1 rounded-[7px] text-[11px] font-medium border transition-colors inline-flex items-center gap-1.5 ${
                        selectedDomain === dom
                          ? 'bg-[#15191e] text-white border-[#15191e]'
                          : 'bg-white text-[#60646c] border-[#e3e6ed] hover:text-[#15191e]'
                      }`}
                    >
                      <span
                        className="w-2 h-2 rounded-full flex-shrink-0"
                        style={{ backgroundColor: DOMAIN_COLORS[dom] ?? '#60646c' }}
                      />
                      <span>{dom}</span>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Chart + Ranked Signal Breakdown Grid */}
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
              {/* Left: Horizontal Contribution Bar Chart (7 cols) */}
              <div className="xl:col-span-7 p-4 rounded-[12px] bg-[#fcfcfd] border border-[#e3e6ed]">
                <div className="flex items-center justify-between mb-2">
                  <span className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#6f737b]">
                    Top Individual Feature Gain Contribution (%) — {activeModel?.model_name}
                  </span>
                  <span className="font-mono text-[10px] text-[#6f737b]">
                    Showing {filteredFeatures.length} features
                  </span>
                </div>
                <div className="h-[430px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={filteredFeatures}
                      layout="vertical"
                      margin={{ top: 6, right: 26, left: 6, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#e3e6ed" horizontal={false} />
                      <XAxis
                        type="number"
                        tick={{ fontSize: 10.5, fill: '#60646c' }}
                        tickFormatter={(v) => `${v}%`}
                      />
                      <YAxis
                        type="category"
                        dataKey="feature"
                        width={215}
                        tick={{ fontSize: 10.5, fill: '#15191e', fontFamily: 'Space Mono' }}
                      />
                      <Tooltip
                        formatter={(val: any) => [`${Number(val).toFixed(2)}% relative gain share`, 'Contribution']}
                        labelFormatter={(label: any) => {
                          const found = filteredFeatures.find((f) => f.feature === label);
                          return found ? `${found.label} (${found.feature})` : String(label);
                        }}
                        contentStyle={{
                          backgroundColor: '#ffffff',
                          borderColor: '#e3e6ed',
                          borderRadius: '10px',
                          fontSize: '12px',
                        }}
                      />
                      <Bar dataKey="contribution_pct" name="Gain Share (%)" radius={[0, 6, 6, 0]}>
                        {filteredFeatures.map((entry) => (
                          <Cell key={entry.feature} fill={DOMAIN_COLORS[entry.domain] ?? '#15191e'} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Right: Plain-English Feature Attribution Table (5 cols) */}
              <div className="xl:col-span-5 rounded-[12px] border border-[#e3e6ed] bg-white overflow-hidden flex flex-col">
                <div className="px-4 py-3 bg-[#f3f3f7] border-b border-[#e3e6ed] flex items-center justify-between">
                  <span className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#60646c]">
                    Ranked Behavioral Signals & Plain-English Meaning
                  </span>
                  <span className="font-mono text-[10px] text-[#ff3d00]">Gain Share</span>
                </div>
                <div className="divide-y divide-[#e3e6ed] overflow-y-auto max-h-[430px]">
                  {filteredFeatures.map((f) => (
                    <div key={f.feature} className="px-3.5 py-2.5 hover:bg-[#fcfcfd] space-y-1">
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-2 min-w-0">
                          <span className="font-mono text-[10px] font-bold text-[#6f737b] w-5">
                            #{String(f.rank).padStart(2, '0')}
                          </span>
                          <span className="text-[12.5px] font-medium text-[#15191e] truncate">{f.label}</span>
                        </div>
                        <span className="font-mono text-[12px] font-bold text-[#ff3d00] flex-shrink-0">
                          {f.contribution_pct.toFixed(2)}%
                        </span>
                      </div>
                      <div className="flex items-center justify-between gap-2 pl-7">
                        <span className="font-mono text-[10px] text-[#6f737b] truncate">{f.feature}</span>
                        <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-[#f3f3f7] text-[10px] text-[#60646c] flex-shrink-0">
                          <span
                            className="w-1.5 h-1.5 rounded-full"
                            style={{ backgroundColor: DOMAIN_COLORS[f.domain] ?? '#60646c' }}
                          />
                          <span>{f.domain}</span>
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* Cross-Model Orthogonality & Feature Domain Comparison Graph */}
          {data.feature_group_matrix.length > 0 && (
            <div className="mulex-card p-5 bg-white space-y-4">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <div className="font-mono text-[10.5px] uppercase tracking-[0.06em] text-[#ff3d00]">
                    Cross-Model Diversity Proof (10 Feature Domains)
                  </div>
                  <h2 className="text-[19px] heading-tight mt-0.5">
                    Why Combining Model Families Strengthens Detection (Domain Gain Share %)
                  </h2>
                  <p className="text-[12.5px] text-[#60646c] mt-0.5">
                    Different architectures specialize in genuinely different financial-crime signals — CatBoost prioritizes branch recruitment & peer baselines, while Pure Graph & LightGBM focus on 2-hop topology, pass-through bursts, and causal liens.
                  </p>
                </div>
              </div>

              <div className="h-[370px] w-full p-3 rounded-[12px] bg-[#fcfcfd] border border-[#e3e6ed]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={data.feature_group_matrix}
                    layout="vertical"
                    margin={{ top: 8, right: 24, left: 10, bottom: 4 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e3e6ed" horizontal={false} />
                    <XAxis type="number" tick={{ fontSize: 10.5, fill: '#60646c' }} tickFormatter={(v) => `${v}%`} />
                    <YAxis
                      type="category"
                      dataKey="group_label"
                      width={210}
                      tick={{ fontSize: 11, fill: '#15191e' }}
                    />
                    <Tooltip
                      formatter={(val: any, name: any) => [`${Number(val).toFixed(2)}% gain share`, String(name)]}
                      contentStyle={{
                        backgroundColor: '#ffffff',
                        borderColor: '#e3e6ed',
                        borderRadius: '10px',
                        fontSize: '12px',
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: '11.5px', paddingTop: '8px' }} />
                    <Bar dataKey="q_lgb_et_v2" name="LightGBM ExtraTrees V2" fill={MODEL_SERIES_COLORS.q_lgb_et_v2} radius={[0, 4, 4, 0]} />
                    <Bar dataKey="q_cb_gpu_v2" name="CatBoost GPU Oblivious V2" fill={MODEL_SERIES_COLORS.q_cb_gpu_v2} radius={[0, 4, 4, 0]} />
                    <Bar dataKey="q_graph_lgb" name="Pure Graph Challenger" fill={MODEL_SERIES_COLORS.q_graph_lgb} radius={[0, 4, 4, 0]} />
                    <Bar dataKey="q_lgb_std_v2" name="LightGBM Greedy V2" fill={MODEL_SERIES_COLORS.q_lgb_std_v2} radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </section>
      )}

      {/* SECTION 3: HOW STRONG THE MODEL IS (Architectural Strength + 5-Fold Leakage Proof) */}
      {showSection('strength') && (
        <section className="space-y-4">
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
            {/* Left: Structural Strength Radar Graph (5 cols) */}
            <div className="xl:col-span-5 mulex-card p-5 bg-white flex flex-col justify-between space-y-3">
              <div>
                <div className="font-mono text-[10.5px] uppercase tracking-[0.06em] text-[#ff3d00]">
                  Architectural Resilience Profile
                </div>
                <h2 className="text-[19px] heading-tight mt-0.5">How Strong the MULE-X Architecture Is</h2>
                <p className="text-[12.5px] text-[#60646c] mt-0.5">
                  Engineering & structural robustness dimensions verified from repository audits (evaluation scores intentionally withheld).
                </p>
              </div>

              <div className="h-[310px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <RadarChart data={radarData} outerRadius="72%">
                    <PolarGrid stroke="#e3e6ed" />
                    <PolarAngleAxis dataKey="axis" tick={{ fontSize: 10.5, fill: '#15191e' }} />
                    <PolarRadiusAxis domain={[0, 100]} tick={false} axisLine={false} />
                    <Radar
                      name="Structural Readiness"
                      dataKey="strength"
                      stroke="#ff3d00"
                      fill="#ff3d00"
                      fillOpacity={0.22}
                      strokeWidth={2}
                    />
                    <Tooltip
                      formatter={(val: any) => [`${val} / 100 structural index`, 'Engineering Readiness']}
                      contentStyle={{
                        backgroundColor: '#ffffff',
                        borderColor: '#e3e6ed',
                        borderRadius: '10px',
                        fontSize: '12px',
                      }}
                    />
                  </RadarChart>
                </ResponsiveContainer>
              </div>

              <div className="p-3 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed] text-[11.5px] text-[#60646c]">
                Structural index reflects engineering guard coverage (leakage isolation, multi-modal breadth, ensemble orthogonality, SHA-256 locks) — not predictive benchmark figures.
              </div>
            </div>

            {/* Right: 6 Engineering Strength Pillars (7 cols) */}
            <div className="xl:col-span-7 mulex-card p-5 bg-white space-y-3.5">
              <div className="flex items-center justify-between">
                <div>
                  <div className="font-mono text-[10.5px] uppercase tracking-[0.06em] text-[#ff3d00]">
                    Six Verifiable Strength Pillars
                  </div>
                  <h2 className="text-[19px] heading-tight mt-0.5">Engineering Proof Behind Model Reliability</h2>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {data.strength_pillars.map((p) => (
                  <div key={p.pillar} className="p-3.5 rounded-[11px] bg-[#fcfcfd] border border-[#e3e6ed] space-y-2">
                    <div className="flex items-start justify-between gap-2">
                      <div className="text-[13.5px] font-semibold text-[#15191e] leading-snug">{p.pillar}</div>
                      <span className="font-mono text-[10px] px-2 py-0.5 rounded bg-[#fff3ef] border border-[#ff3d00]/25 text-[#d93400] flex-shrink-0">
                        {p.metric_badge}
                      </span>
                    </div>
                    <p className="text-[12px] text-[#60646c] leading-relaxed">{p.detail}</p>
                    <div className="flex items-center gap-2 pt-1">
                      <div className="flex-1 h-1.5 rounded-full bg-[#e3e6ed] overflow-hidden">
                        <div
                          className="h-full rounded-full bg-[#15191e]"
                          style={{ width: `${p.radar_index}%` }}
                        />
                      </div>
                      <span className="font-mono text-[10px] text-emerald-700 font-semibold">{p.strength_level}</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* 5-Fold Identity-Cluster Zero-Leakage Audit Table */}
          {data.cv_leakage_audit.length > 0 && (
            <div className="mulex-card overflow-hidden bg-white">
              <div className="px-5 py-4 border-b border-[#e3e6ed] flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="font-mono text-[10.5px] uppercase tracking-[0.06em] text-[#ff3d00]">
                    Validation Hygiene Proof (identity_fold_audit.csv)
                  </div>
                  <h2 className="text-[18px] heading-tight mt-0.5">
                    5-Fold Identity-Cluster Isolation & D5 Deduplication Audit
                  </h2>
                </div>
                <span className="px-2.5 py-1 rounded-[8px] bg-emerald-50 border border-emerald-200 font-mono text-[11px] text-emerald-800">
                  0 Cross-Fold Overlaps • 0 D5 Duplicate Rows
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead className="bg-[#f3f3f7] border-b border-[#e3e6ed] font-mono text-[10px] uppercase text-[#60646c]">
                    <tr>
                      <th className="py-2.5 px-4">Fold</th>
                      <th className="py-2.5 px-3 text-right">D1 Accounts</th>
                      <th className="py-2.5 px-3 text-right">D5 Subset</th>
                      <th className="py-2.5 px-3 text-right">Identity Clusters</th>
                      <th className="py-2.5 px-3 text-center">PAN Overlap</th>
                      <th className="py-2.5 px-3 text-center">Mobile Overlap</th>
                      <th className="py-2.5 px-3 text-center">Aadhaar Overlap</th>
                      <th className="py-2.5 px-3 text-center">D5 Duplicates</th>
                      <th className="py-2.5 px-4 text-right">Audit Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#e3e6ed] text-[12.5px] bg-white">
                    {data.cv_leakage_audit.map((row) => (
                      <tr key={row.fold_id} className="hover:bg-[#f3f3f7]/60">
                        <td className="py-2.5 px-4 font-mono font-bold text-[#15191e]">Fold {row.fold_id}</td>
                        <td className="py-2.5 px-3 font-mono text-right">{row.d1_accounts.toLocaleString()}</td>
                        <td className="py-2.5 px-3 font-mono text-right text-[#60646c]">{row.d5_subset_accounts.toLocaleString()}</td>
                        <td className="py-2.5 px-3 font-mono text-right">{row.identity_clusters.toLocaleString()}</td>
                        <td className="py-2.5 px-3 font-mono text-center text-emerald-700 font-bold">{row.xfold_pan_overlap}</td>
                        <td className="py-2.5 px-3 font-mono text-center text-emerald-700 font-bold">{row.xfold_mobile_overlap}</td>
                        <td className="py-2.5 px-3 font-mono text-center text-emerald-700 font-bold">{row.xfold_aadhaar_overlap}</td>
                        <td className="py-2.5 px-3 font-mono text-center text-emerald-700 font-bold">{row.d1_d5_duplicates_added}</td>
                        <td className="py-2.5 px-4 text-right">
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-[6px] bg-emerald-50 border border-emerald-200 font-mono text-[10px] text-emerald-800">
                            <CheckCircle2 className="w-3 h-3" />
                            <span>{row.status}</span>
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>
      )}

      {/* SECTION 4: MODEL MAINTENANCE, TRACKING & WHAT WE USED */}
      {showSection('maintenance') && (
        <section className="space-y-4">
          {/* A. Model Registry & Maintenance Inventory Table */}
          <div className="mulex-card overflow-hidden bg-white">
            <div className="px-5 py-4 border-b border-[#e3e6ed] flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="font-mono text-[10.5px] uppercase tracking-[0.06em] text-[#ff3d00]">
                  Model Maintenance & Tracking Registry
                </div>
                <h2 className="text-[19px] heading-tight mt-0.5">
                  Active Model Inventory, Feature Suites & Calibration Status
                </h2>
              </div>
              <span className="font-mono text-[11px] px-2.5 py-1 rounded-[8px] bg-[#f3f3f7] border border-[#e3e6ed] text-[#15191e]">
                {stats.total_models} Tracked Models • Zero Unverified Checkpoints
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead className="bg-[#f3f3f7] border-b border-[#e3e6ed] font-mono text-[10px] uppercase text-[#60646c]">
                  <tr>
                    <th className="py-2.5 px-4">Model Identifier</th>
                    <th className="py-2.5 px-3">Family & Engine</th>
                    <th className="py-2.5 px-3">Feature Suite</th>
                    <th className="py-2.5 px-3">Primary Signal Specialization</th>
                    <th className="py-2.5 px-3">Calibration</th>
                    <th className="py-2.5 px-4 text-right">Tracking Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#e3e6ed] text-[12.5px] bg-white">
                  {data.model_inventory.map((m) => (
                    <tr key={m.model_id} className="hover:bg-[#f3f3f7]/60">
                      <td className="py-2.5 px-4 font-mono text-[11.5px] font-bold text-[#15191e]">{m.model_id}</td>
                      <td className="py-2.5 px-3">
                        <div className="font-medium text-[#15191e]">{m.family}</div>
                        <div className="text-[11px] text-[#6f737b]">{m.engine}</div>
                      </td>
                      <td className="py-2.5 px-3 font-mono text-[11px] text-[#15191e]">{m.feature_suite}</td>
                      <td className="py-2.5 px-3 text-[12px] text-[#60646c] max-w-xs">{m.primary_signal}</td>
                      <td className="py-2.5 px-3 text-[11.5px] text-[#15191e]">{m.calibration}</td>
                      <td className="py-2.5 px-4 text-right whitespace-nowrap">
                        <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-[7px] bg-emerald-50 border border-emerald-200 font-mono text-[10px] text-emerald-800">
                          <CheckCircle2 className="w-3 h-3" />
                          <span>{m.maintenance_status}</span>
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* B. Everything We Built & Used ("What and All We Used") */}
          <div className="mulex-card p-5 bg-white space-y-4">
            <div className="border-b border-[#e3e6ed] pb-3">
              <div className="font-mono text-[10.5px] uppercase tracking-[0.06em] text-[#ff3d00]">
                Full System Bill of Materials
              </div>
              <h2 className="text-[19px] heading-tight mt-0.5">
                Models, Graph Engines, Feature Stores & Infrastructure Used
              </h2>
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
              {data.technology_stack.map((cat) => (
                <div key={cat.category} className="p-4 rounded-[12px] bg-[#fcfcfd] border border-[#e3e6ed] space-y-3">
                  <div className="font-mono text-[11px] uppercase tracking-[0.06em] text-[#15191e] font-bold flex items-center justify-between">
                    <span>{cat.category}</span>
                    <span className="text-[#ff3d00]">{cat.items.length} components</span>
                  </div>
                  <div className="space-y-2">
                    {cat.items.map((it) => (
                      <div key={it.name} className="p-2.5 rounded-[9px] bg-white border border-[#e3e6ed] space-y-0.5">
                        <div className="text-[12.5px] font-semibold text-[#15191e]">{it.name}</div>
                        <div className="text-[11.5px] text-[#60646c] leading-snug">{it.purpose}</div>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* C. Live Maintenance Telemetry + Cryptographic SHA-256 Protected Artifact Ledger */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
            {/* Left: Governance Controls & Live Operational Feedback Loop (5 cols) */}
            <div className="xl:col-span-5 mulex-card p-5 bg-white space-y-4">
              <div>
                <div className="font-mono text-[10.5px] uppercase tracking-[0.06em] text-[#ff3d00]">
                  Lifecycle & Governance Controls
                </div>
                <h2 className="text-[18px] heading-tight mt-0.5">Model Tracking & Human Feedback Loop</h2>
              </div>

              {/* Serving Ensemble Weight Mix Bar */}
              <div className="p-3.5 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed] space-y-2">
                <div className="flex items-center justify-between font-mono text-[10.5px]">
                  <span className="text-[#60646c] uppercase">Live Serving Core Composition (v7)</span>
                  <span className="text-[#15191e] font-bold">LGB 60% • XGB 35% • CB 5%</span>
                </div>
                <div className="h-2.5 rounded-full overflow-hidden flex bg-white border border-[#e3e6ed]">
                  <div className="h-full bg-[#ff3d00]" style={{ width: '60%' }} title="LightGBM 60%" />
                  <div className="h-full bg-[#15191e]" style={{ width: '35%' }} title="XGBoost 35%" />
                  <div className="h-full bg-[#0284c7]" style={{ width: '5%' }} title="CatBoost 5%" />
                </div>
                <div className="grid grid-cols-2 gap-2 pt-1 font-mono text-[10px] text-[#60646c]">
                  <div>Snapshot: {data.maintenance_tracking.registry_meta.dataset_snapshot_id}</div>
                  <div className="text-right">
                    Cutoff: {data.maintenance_tracking.observation_cutoff_utc?.slice(0, 10) || '2025-06-30'}
                  </div>
                </div>
              </div>

              {/* Live Human-in-the-Loop Counters */}
              <div className="grid grid-cols-2 gap-2.5">
                <div className="p-3 rounded-[9px] bg-[#fcfcfd] border border-[#e3e6ed]">
                  <div className="text-[11px] text-[#60646c]">Live Serving Indexed</div>
                  <div className="font-mono text-[17px] font-bold text-[#15191e]">
                    {data.live_tracking_telemetry.live_accounts_indexed.toLocaleString()}
                  </div>
                </div>
                <div className="p-3 rounded-[9px] bg-[#fcfcfd] border border-[#e3e6ed]">
                  <div className="text-[11px] text-[#60646c]">Tracked Human Cases</div>
                  <div className="font-mono text-[17px] font-bold text-[#15191e]">
                    {data.live_tracking_telemetry.human_cases_tracked}
                  </div>
                </div>
                <div className="p-3 rounded-[9px] bg-[#fcfcfd] border border-[#e3e6ed]">
                  <div className="text-[11px] text-[#60646c]">Confirmed / Cleared</div>
                  <div className="font-mono text-[17px] font-bold text-[#15191e]">
                    {data.live_tracking_telemetry.human_confirmed_verdicts} / {data.live_tracking_telemetry.human_cleared_verdicts}
                  </div>
                </div>
                <div className="p-3 rounded-[9px] bg-[#fcfcfd] border border-[#e3e6ed]">
                  <div className="text-[11px] text-[#60646c]">Audit Trail Events</div>
                  <div className="font-mono text-[17px] font-bold text-[#15191e]">
                    {data.live_tracking_telemetry.recorded_audit_events}
                  </div>
                </div>
              </div>

              {/* 5 Governance Guards */}
              <div className="space-y-2 pt-2 border-t border-[#e3e6ed]">
                {data.maintenance_tracking.governance_controls.map((gc) => (
                  <div key={gc.control} className="p-2.5 rounded-[9px] bg-[#fcfcfd] border border-[#e3e6ed] flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="text-[12px] font-semibold text-[#15191e]">{gc.control}</div>
                      <div className="text-[11px] text-[#60646c] mt-0.5">{gc.detail}</div>
                    </div>
                    <span className="font-mono text-[9.5px] px-2 py-0.5 rounded bg-emerald-50 border border-emerald-200 text-emerald-800 flex-shrink-0">
                      {gc.status}
                    </span>
                  </div>
                ))}
              </div>
            </div>

            {/* Right: Protected Artifact SHA-256 Integrity Ledger (7 cols) */}
            <div className="xl:col-span-7 mulex-card overflow-hidden bg-white flex flex-col">
              <div className="px-5 py-4 border-b border-[#e3e6ed] flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="font-mono text-[10.5px] uppercase tracking-[0.06em] text-[#ff3d00]">
                    Cryptographic Integrity Ledger
                  </div>
                  <h2 className="text-[18px] heading-tight mt-0.5">
                    Protected Model Weights & Feature Store Verification
                  </h2>
                </div>
                {data.maintenance_tracking.protected_audit_timestamp_utc && (
                  <span className="font-mono text-[10px] text-[#6f737b] inline-flex items-center gap-1">
                    <Activity className="w-3.5 h-3.5 text-emerald-600" />
                    <span>Audited {formatObservedTimestamp(data.maintenance_tracking.protected_audit_timestamp_utc)}</span>
                  </span>
                )}
              </div>

              <div className="overflow-x-auto flex-1">
                <table className="w-full text-left border-collapse">
                  <thead className="bg-[#f3f3f7] border-b border-[#e3e6ed] font-mono text-[10px] uppercase text-[#60646c]">
                    <tr>
                      <th className="py-2.5 px-4">Protected Artifact Path</th>
                      <th className="py-2.5 px-3">Type</th>
                      <th className="py-2.5 px-3 text-right">Size</th>
                      <th className="py-2.5 px-3">SHA-256 Fingerprint</th>
                      <th className="py-2.5 px-4 text-right">Integrity</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#e3e6ed] text-[12px] bg-white">
                    {data.maintenance_tracking.protected_artifacts.map((art) => (
                      <tr key={art.path} className="hover:bg-[#f3f3f7]/60">
                        <td className="py-2 px-4 font-mono text-[11px] font-semibold text-[#15191e]">{art.path}</td>
                        <td className="py-2 px-3 text-[11.5px] text-[#60646c] whitespace-nowrap">{art.category}</td>
                        <td className="py-2 px-3 font-mono text-[11px] text-right text-[#15191e] whitespace-nowrap">
                          {art.size_mb >= 0.01 ? `${art.size_mb.toFixed(2)} MB` : '< 0.01 MB'}
                        </td>
                        <td className="py-2 px-3 font-mono text-[10.5px] text-[#6f737b] whitespace-nowrap">
                          {art.sha256_fingerprint}
                        </td>
                        <td className="py-2 px-4 text-right whitespace-nowrap">
                          <span
                            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-[6px] font-mono text-[10px] ${
                              art.match
                                ? 'bg-emerald-50 border border-emerald-200 text-emerald-800'
                                : 'bg-red-50 border border-red-200 text-red-700'
                            }`}
                          >
                            <CheckCircle2 className="w-3 h-3" />
                            <span>{art.match ? 'MATCH' : 'MISMATCH'}</span>
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </section>
      )}
    </div>
  );
};
