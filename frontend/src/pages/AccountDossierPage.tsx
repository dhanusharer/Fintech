import React, { useState, useEffect } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  FileCheck2,
  Eye,
  ShieldAlert,
  Activity,
  Layers,
  TrendingUp,
  Cpu,
  User,
  Share2,
  FileText,
  AlertTriangle,
  ArrowLeft,
  Scale,
  History,
  Download,
  FileSpreadsheet,
  GitBranch,
  GitMerge,
} from 'lucide-react';
import { apiClient } from '../api/client';
import { useTriageStore } from '../stores/triage-store';
import type {
  MotifEpisode,
  MotifInstance,
  MotifResponse,
  MotifType,
  OffsetPaginationMeta,
  TimelineMotifFocus,
} from '../types';
import { generateDossierPDF } from '../utils/exportPdf';
import { generateEvidenceCSV } from '../utils/exportCsv';
import { AccountHeader } from '../components/dossier/AccountHeader';
import { RiskAssessmentCard } from '../components/dossier/RiskAssessmentCard';
import { AccountStatusCard } from '../components/dossier/AccountStatusCard';
import { AccountProfile } from '../components/dossier/AccountProfile';
import { EvidenceLedgerView } from '../components/dossier/EvidenceLedgerView';
import { ObservabilityProfileView } from '../components/dossier/ObservabilityProfileView';
import { VerificationActionsView } from '../components/dossier/VerificationActionsView';
import { SensitivityLabView } from '../components/dossier/SensitivityLabView';
import { ReplayManifestModal } from '../components/dossier/ReplayManifestModal';
import { FeatureAttributionPanel } from '../components/dossier/FeatureAttributionPanel';
import { ModelProvenancePanel } from '../components/dossier/ModelProvenancePanel';
import { TemporalMotifsView } from '../components/dossier/TemporalMotifsView';
import { TransactionTimeline } from '../components/dossier/TransactionTimeline';
import { NetworkView } from '../components/dossier/NetworkView';
import { CaseNotesView } from '../components/dossier/CaseNotesView';
import { MoneyFlowTab } from '../components/dossier/MoneyFlowTab';

const MOTIF_PAGE_SIZE = 25;

type MotifFetchRequest = {
  mode: 'initial' | 'filter' | 'more-motifs' | 'more-episodes';
  motifsOffset: number;
  episodesOffset: number;
  motifType: MotifType | 'ALL';
};

export const AccountDossierPage: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();

  const [activeTab, setActiveTab] = useState<
    | 'evidence-ledger'
    | 'motifs'
    | 'money-flow'
    | 'observability'
    | 'actions'
    | 'sensitivity'
    | 'timeline'
    | 'attribution'
    | 'overview'
    | 'network'
    | 'profile'
    | 'notes'
  >('evidence-ledger');
  const [dualSensRun, setDualSensRun] = useState<any>(null);
  const [dualSensLoading, setDualSensLoading] = useState<boolean>(false);

  const [showReplayModal, setShowReplayModal] = useState<boolean>(false);
  const [timelineFrequency, setTimelineFrequency] = useState<'daily' | 'weekly'>('daily');
  const [highlightedMotifFocus, setHighlightedMotifFocus] = useState<TimelineMotifFocus | null>(null);
  const [motifFilter, setMotifFilter] = useState<MotifType | 'ALL'>('ALL');
  const [motifFetchReq, setMotifFetchReq] = useState<MotifFetchRequest>({
    mode: 'initial',
    motifsOffset: 0,
    episodesOffset: 0,
    motifType: 'ALL',
  });
  const [loadedMotifs, setLoadedMotifs] = useState<MotifInstance[]>([]);
  const [loadedEpisodes, setLoadedEpisodes] = useState<MotifEpisode[]>([]);
  const [loadedTxRefs, setLoadedTxRefs] = useState<string[]>([]);
  const [motifsPagination, setMotifsPagination] = useState<OffsetPaginationMeta | null>(null);
  const [episodesPagination, setEpisodesPagination] = useState<OffsetPaginationMeta | null>(null);
  const [motifsMeta, setMotifsMeta] = useState<MotifResponse | null>(null);

  // 1. Account Dossier & Customer Profile
  const {
    data: dossier,
    isLoading: dossierLoading,
    isError: dossierError,
    error: dossierErr,
  } = useQuery({
    queryKey: ['account-dossier', id],
    queryFn: ({ signal }) => apiClient.getAccountDossier(id!, signal),
    enabled: !!id,
  });

  // 2. Risk Assessment & Model Inference
  const { data: risk, isLoading: riskLoading } = useQuery({
    queryKey: ['account-risk', id],
    queryFn: ({ signal }) => apiClient.getAccountRisk(id!, signal),
    enabled: !!id,
  });

  // 2b. Account AML Indicators Evidence
  const { data: evidence } = useQuery({
    queryKey: ['account-evidence', id],
    queryFn: ({ signal }) => apiClient.getAccountEvidence(id!, signal),
    enabled: !!id,
  });

  // 3. Strategic Pillar 1: Evidence Manifest (Typed Assertions & Lineage)
  const { data: evidenceManifest, isLoading: manifestLoading } = useQuery({
    queryKey: ['account-evidence-manifest', id],
    queryFn: ({ signal }) => apiClient.getAccountEvidenceManifest(id!, signal),
    enabled: !!id,
  });

  // 4. Strategic Pillar 2: Relationship & Field Observability Profile
  const { data: observability, isLoading: obsLoading } = useQuery({
    queryKey: ['account-observability', id],
    queryFn: ({ signal }) => apiClient.getAccountObservability(id!, signal),
    enabled: !!id,
  });

  // 5. Strategic Pillar 4: Deterministic Next Verification Actions
  const { data: verificationActions, isLoading: actionsLoading } = useQuery({
    queryKey: ['account-verification-actions', id],
    queryFn: ({ signal }) => apiClient.getAccountVerificationActions(id!, signal),
    enabled: !!id,
  });

  // 6. Strategic Pillar 3: Visibility Sensitivity Lab
  const { data: sensitivity, isLoading: sensLoading } = useQuery({
    queryKey: ['account-sensitivity', id],
    queryFn: ({ signal }) => apiClient.getAccountSensitivity(id!, signal),
    enabled: !!id,
  });

  // 7. Strategic Pillar 5: Decision Replay Manifest
  const { data: replayManifest } = useQuery({
    queryKey: ['account-replay-manifest', id],
    queryFn: ({ signal }) => apiClient.getAccountReplayManifest(id!, signal),
    enabled: !!id,
  });

  // 8. Transaction Timeline & Burst Windows
  const { data: timeline, isLoading: timelineLoading } = useQuery({
    queryKey: ['account-timeline', id, timelineFrequency],
    queryFn: ({ signal }) =>
      apiClient.getAccountTimeline(id!, { frequency: timelineFrequency }, signal),
    enabled: !!id,
  });

  // 9. Temporal Motifs Lightweight Summary (mount) & Progressive Paginated Details (tab activation)
  const {
    data: motifSummary,
    isLoading: motifSummaryLoading,
    isError: motifSummaryError,
    error: motifSummaryErr,
    refetch: refetchMotifSummary,
  } = useQuery({
    queryKey: ['account-motif-summary', id],
    queryFn: ({ signal }) => apiClient.getAccountMotifSummary(id!, signal),
    enabled: !!id,
  });

  const {
    data: motifsPage,
    isLoading: motifsLoading,
    isFetching: motifsFetching,
    isError: motifsError,
    error: motifsErr,
    refetch: refetchMotifs,
  } = useQuery({
    queryKey: [
      'account-motifs',
      id,
      motifFetchReq.motifType,
      motifFetchReq.motifsOffset,
      motifFetchReq.episodesOffset,
      motifFetchReq.mode,
    ],
    queryFn: ({ signal }) =>
      apiClient.getAccountMotifs(id!, signal, {
        motifs_offset: motifFetchReq.motifsOffset,
        motifs_limit: motifFetchReq.mode === 'more-episodes' ? 1 : MOTIF_PAGE_SIZE,
        episodes_offset: motifFetchReq.episodesOffset,
        episodes_limit: motifFetchReq.mode === 'more-motifs' ? 1 : MOTIF_PAGE_SIZE,
        ...(motifFetchReq.motifType !== 'ALL' ? { motif_type: motifFetchReq.motifType } : {}),
        deduplicate_transaction_refs: true,
      }),
    enabled: !!id && activeTab === 'motifs',
  });

  // Accumulate paginated motif/episode slices safely without regressing the other pagination state
  useEffect(() => {
    if (!motifsPage || motifsPage.account_id !== id) return;
    if (motifFetchReq.mode === 'initial' || motifFetchReq.mode === 'filter') {
      setLoadedMotifs(motifsPage.motifs || []);
      setLoadedEpisodes(motifsPage.episodes || []);
      setLoadedTxRefs(motifsPage.transaction_refs || []);
      setMotifsPagination(motifsPage.motifs_pagination ?? null);
      setEpisodesPagination(motifsPage.episodes_pagination ?? null);
      setMotifsMeta(motifsPage);
      return;
    }
    if (motifFetchReq.mode === 'more-motifs') {
      setLoadedMotifs((prev) => {
        const seen = new Set(prev.map((m) => m.motif_id));
        const next = (motifsPage.motifs || []).filter((m) => !seen.has(m.motif_id));
        return next.length > 0 ? [...prev, ...next] : prev;
      });
      if (motifsPage.transaction_refs && motifsPage.transaction_refs.length > 0) {
        setLoadedTxRefs((prev) => Array.from(new Set([...prev, ...(motifsPage.transaction_refs || [])])));
      }
      setMotifsPagination(motifsPage.motifs_pagination ?? null);
      setMotifsMeta(motifsPage);
      return;
    }
    if (motifFetchReq.mode === 'more-episodes') {
      setLoadedEpisodes((prev) => {
        const seen = new Set(prev.map((ep) => ep.episode_id));
        const next = (motifsPage.episodes || []).filter((ep) => !seen.has(ep.episode_id));
        return next.length > 0 ? [...prev, ...next] : prev;
      });
      if (motifsPage.transaction_refs && motifsPage.transaction_refs.length > 0) {
        setLoadedTxRefs((prev) => Array.from(new Set([...prev, ...(motifsPage.transaction_refs || [])])));
      }
      setEpisodesPagination(motifsPage.episodes_pagination ?? null);
      setMotifsMeta(motifsPage);
    }
  }, [motifsPage, id, motifFetchReq.mode]);

  // Clear motif timeline highlight and pagination state when switching accounts
  useEffect(() => {
    setHighlightedMotifFocus(null);
    setMotifFilter('ALL');
    setMotifFetchReq({
      mode: 'initial',
      motifsOffset: 0,
      episodesOffset: 0,
      motifType: 'ALL',
    });
    setLoadedMotifs([]);
    setLoadedEpisodes([]);
    setLoadedTxRefs([]);
    setMotifsPagination(null);
    setEpisodesPagination(null);
    setMotifsMeta(null);
  }, [id]);

  // Track recent lookups
  useEffect(() => {
    if (id && dossier) {
      useTriageStore.getState().addRecentAccount(id);
    }
  }, [id, dossier]);

  const isLoading = dossierLoading || riskLoading || manifestLoading;

  if (isLoading) {
    return (
      <div className="max-w-7xl mx-auto px-4 py-24 text-center font-mono text-slate-400">
        <div className="inline-block animate-spin rounded-full h-8 w-8 border-2 border-sky-400 border-t-transparent mr-2" />
        <span className="block mt-2 text-sm">Loading Evidence-Quality Dossier for {id}...</span>
      </div>
    );
  }

  if (dossierError || !dossier || !risk || !evidenceManifest) {
    const errorMsg =
      (dossierErr as any)?.response?.data?.message ||
      (dossierErr as any)?.message ||
      `Account identifier '${id}' was not found in serving analytical records.`;

    return (
      <div className="max-w-7xl mx-auto px-4 py-20 text-center space-y-4 font-mono">
        <div className="w-12 h-12 rounded-full bg-red-500/10 text-red-400 flex items-center justify-center mx-auto border border-red-500/30">
          <AlertTriangle className="w-6 h-6" />
        </div>
        <h2 className="text-xl font-bold text-white">Account Dossier Not Found</h2>
        <p className="text-red-400 text-sm max-w-md mx-auto">{errorMsg}</p>
        <div className="pt-4">
          <button
            onClick={() => navigate('/triage')}
            className="px-5 py-2.5 rounded-lg bg-surface border border-sky-500/40 text-sky-400 text-xs font-bold hover:bg-surface-raised transition-colors inline-flex items-center gap-2"
          >
            <ArrowLeft className="w-4 h-4" />
            <span>Return to Account Triage Queue</span>
          </button>
        </div>
      </div>
    );
  }

  const tabs = [
    {
      key: 'evidence-ledger',
      label: 'Evidence Ledger',
      icon: FileCheck2,
      count: evidenceManifest.total_assertions,
      highlight: true,
    },
    {
      key: 'motifs',
      label: 'Temporal Motifs',
      icon: GitBranch,
      count: motifSummary?.total_motifs ?? motifsMeta?.total_motifs,
      highlight: true,
    },
    {
      key: 'money-flow',
      label: 'Graph & Money Flow',
      icon: GitMerge,
      highlight: true,
    },
    {
      key: 'observability',
      label: 'Observability Profile',
      icon: Eye,
      count:
        observability?.counterparty_resolution.account_formatted_match_rate != null
          ? `${observability.counterparty_resolution.account_formatted_match_rate.toFixed(0)}%`
          : observability
            ? 'N/A'
            : undefined,
      highlight: true,
    },
    {
      key: 'actions',
      label: 'Next Verification',
      icon: ShieldAlert,
      count: verificationActions?.total_recommended_actions,
      highlight: true,
    },
    {
      key: 'sensitivity',
      label: 'Sensitivity Lab',
      icon: Activity,
      count: sensitivity?.scenarios?.length,
    },
    {
      key: 'timeline',
      label: 'Activity Timeline',
      icon: TrendingUp,
      count: timeline?.buckets?.length,
    },
    {
      key: 'attribution',
      label: 'Feature Attribution',
      icon: Cpu,
      count: risk.top_factors?.length,
    },
    {
      key: 'network',
      label: 'Counterparty Network',
      icon: Share2,
    },
    {
      key: 'overview',
      label: 'Lifecycle & Policy',
      icon: Scale,
    },
    {
      key: 'profile',
      label: 'Masked Profile',
      icon: User,
    },
    {
      key: 'notes',
      label: 'Case Notes & Audit',
      icon: FileText,
    },
  ];

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6">
      {/* 1. Account Header Banner */}
      <div className="flex flex-col gap-3">
        <AccountHeader dossier={dossier} risk={risk} />

        {/* Quick Access Action Bar */}
        <div className="flex items-center justify-between text-xs font-mono px-1">
          <div className="flex items-center space-x-2 text-slate-400">
            <span className="w-2 h-2 rounded-full bg-emerald-400" />
            <span>Serving Snapshot: <strong className="text-slate-300">RBIH NFPC Phase 2 (Frozen)</strong></span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={() => generateDossierPDF(dossier, risk, evidence)}
              className="px-2.5 py-1 rounded bg-surface border border-emerald-500/40 text-emerald-400 hover:bg-emerald-500/10 transition-colors flex items-center space-x-1.5"
              title="Download Masked Dossier PDF"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Export PDF Dossier</span>
            </button>

            <button
              onClick={() => generateEvidenceCSV(dossier, risk, evidenceManifest?.assertions || [])}
              className="px-2.5 py-1 rounded bg-surface border border-slate-600 text-slate-300 hover:bg-surface-raised transition-colors flex items-center space-x-1.5"
              title="Download Masked Evidence Assertions CSV"
            >
              <FileSpreadsheet className="w-3.5 h-3.5" />
              <span>Export CSV Evidence</span>
            </button>

            {replayManifest && (
              <button
                onClick={() => setShowReplayModal(true)}
                className="px-2.5 py-1 rounded bg-surface border border-sky-500/40 text-sky-400 hover:bg-sky-500/10 transition-colors flex items-center space-x-1.5"
              >
                <History className="w-3.5 h-3.5" />
                <span>Decision Replay Manifest</span>
              </button>
            )}
          </div>
        </div>
      </div>

      {/* 2. Navigation Tabs */}
      <div className="flex items-center space-x-1 border-b border-border/80 overflow-x-auto pb-px">
        {tabs.map((tab) => {
          const Icon = tab.icon;
          const isActive = activeTab === tab.key;
          return (
            <button
              key={tab.key}
              onClick={() => setActiveTab(tab.key as any)}
              className={`flex items-center space-x-2 px-3.5 py-2.5 text-xs font-mono font-medium rounded-t-lg transition-all border-b-2 whitespace-nowrap ${
                isActive
                  ? 'border-sky-400 text-sky-400 bg-surface-raised/40 font-bold'
                  : tab.highlight
                  ? 'border-transparent text-slate-200 hover:text-white hover:bg-surface/40'
                  : 'border-transparent text-slate-400 hover:text-slate-200 hover:bg-surface/30'
              }`}
            >
              <Icon className={`w-4 h-4 ${tab.highlight && !isActive ? 'text-sky-400' : ''}`} />
              <span>{tab.label}</span>
              {tab.count !== undefined && (
                <span
                  className={`ml-1 px-1.5 py-0.2 rounded-full text-[10px] ${
                    isActive
                      ? 'bg-sky-500/20 text-sky-300'
                      : tab.highlight
                      ? 'bg-sky-500/10 text-sky-400 border border-sky-500/30'
                      : 'bg-slate-800 text-slate-400'
                  }`}
                >
                  {tab.count}
                </span>
              )}
            </button>
          );
        })}
      </div>

      {/* 3. Tab Content */}
      <div className="space-y-6">
        {/* Pillar 1: Evidence Ledger */}
        {activeTab === 'evidence-ledger' && (
          <EvidenceLedgerView manifest={evidenceManifest} />
        )}

        {/* Phase 1B/1C: Temporal Motifs (Progressive Loading) */}
        {activeTab === 'motifs' && (
          <TemporalMotifsView
            summary={motifSummary}
            data={
              motifsMeta
                ? {
                    ...motifsMeta,
                    motifs: loadedMotifs,
                    episodes: loadedEpisodes,
                    motifs_pagination: motifsPagination,
                    episodes_pagination: episodesPagination,
                    transaction_refs:
                      loadedTxRefs.length > 0 ? loadedTxRefs : motifsMeta.transaction_refs ?? null,
                  }
                : null
            }
            isLoading={
              (motifsLoading && !motifsMeta) ||
              (motifSummaryLoading && !motifSummary && !motifsMeta)
            }
            isFiltering={motifsFetching && motifFetchReq.mode === 'filter'}
            isLoadingMoreMotifs={motifsFetching && motifFetchReq.mode === 'more-motifs'}
            isLoadingMoreEpisodes={motifsFetching && motifFetchReq.mode === 'more-episodes'}
            error={motifsError ? motifsErr : motifSummaryError ? motifSummaryErr : null}
            onRetry={() => {
              refetchMotifSummary();
              if (activeTab === 'motifs') {
                refetchMotifs();
              }
            }}
            selectedMotifType={motifFilter}
            onMotifTypeChange={(nextType) => {
              if (nextType === motifFilter) return;
              setMotifFilter(nextType);
              setLoadedMotifs([]);
              setLoadedEpisodes([]);
              setLoadedTxRefs([]);
              setMotifsPagination(null);
              setEpisodesPagination(null);
              setMotifsMeta(null);
              setMotifFetchReq({
                mode: 'filter',
                motifsOffset: 0,
                episodesOffset: 0,
                motifType: nextType,
              });
            }}
            onLoadMoreMotifs={() => {
              if (motifsPagination?.has_more && motifsPagination.next_offset != null) {
                setMotifFetchReq({
                  mode: 'more-motifs',
                  motifsOffset: motifsPagination.next_offset,
                  episodesOffset: 0,
                  motifType: motifFilter,
                });
              }
            }}
            onLoadMoreEpisodes={() => {
              if (episodesPagination?.has_more && episodesPagination.next_offset != null) {
                setMotifFetchReq({
                  mode: 'more-episodes',
                  motifsOffset: 0,
                  episodesOffset: episodesPagination.next_offset,
                  motifType: motifFilter,
                });
              }
            }}
            onInspectWindow={(focus) => {
              setHighlightedMotifFocus(focus);
              setActiveTab('timeline');
            }}
          />
        )}

        {/* Phase 3: Multi-Hop Graph Intelligence, Entity Resolution & Money Flow Tracing */}
        {activeTab === 'money-flow' && <MoneyFlowTab accountId={dossier.account_id} />}

        {/* Pillar 2: Relationship Observability Profile */}
        {activeTab === 'observability' && (
          obsLoading ? (
            <div className="glass-panel p-12 rounded-xl border border-border text-center text-slate-400 font-mono text-sm">
              <div className="inline-block animate-spin rounded-full h-6 w-6 border-2 border-sky-400 border-t-transparent mr-2" />
              Calculating exact counterparty resolution and endpoint mix...
            </div>
          ) : observability ? (
            <ObservabilityProfileView observability={observability} />
          ) : (
            <div className="glass-panel p-12 rounded-xl border border-border text-center text-slate-400 font-mono text-xs">
              No observability profile available for this account.
            </div>
          )
        )}

        {/* Pillar 4: Deterministic Next Verification Actions */}
        {activeTab === 'actions' && (
          actionsLoading ? (
            <div className="glass-panel p-12 rounded-xl border border-border text-center text-slate-400 font-mono text-sm">
              <div className="inline-block animate-spin rounded-full h-6 w-6 border-2 border-sky-400 border-t-transparent mr-2" />
              Evaluating deterministic gap-resolution steps...
            </div>
          ) : verificationActions ? (
            <VerificationActionsView recommendations={verificationActions} />
          ) : (
            <div className="glass-panel p-12 rounded-xl border border-border text-center text-slate-400 font-mono text-xs">
              No verification recommendations generated.
            </div>
          )
        )}

        {/* Pillar 3: Visibility Sensitivity Lab */}
        {activeTab === 'sensitivity' && (
          sensLoading ? (
            <div className="glass-panel p-12 rounded-xl border border-border text-center text-slate-400 font-mono text-sm">
              <div className="inline-block animate-spin rounded-full h-6 w-6 border-2 border-sky-400 border-t-transparent mr-2" />
              Executing controlled missingness scenarios...
            </div>
          ) : sensitivity ? (
            <div className="space-y-4">
              <div className="glass-panel p-4 rounded-xl border border-sky-500/30 bg-sky-500/5 flex flex-wrap items-center justify-between gap-3">
                <div className="text-xs font-mono text-slate-300">
                  <strong className="text-sky-300">Phase 3 Dual Evaluation Mode:</strong> Re-score frozen 5-fold GBDT ensemble under transaction masking (`evaluation_scope`).
                </div>
                <button
                  onClick={() => {
                    setDualSensLoading(true);
                    apiClient
                      .runAccountSensitivityCustom(dossier.account_id, {
                        strategies: ['RANDOM_EDGE_MASKING', 'VOLUME_BIASED_MASKING'],
                        masking_rates: [0.1, 0.2, 0.4],
                        seeds: [42],
                        rescore_ml: true,
                      })
                      .then(setDualSensRun)
                      .finally(() => setDualSensLoading(false));
                  }}
                  disabled={dualSensLoading}
                  className="px-3 py-1.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 font-mono font-bold text-xs"
                >
                  {dualSensLoading ? 'Re-scoring GBDT...' : dualSensRun ? 'Re-run Dual ML Sensitivity' : 'Run Real GBDT Re-Scoring'}
                </button>
              </div>
              <SensitivityLabView sensitivity={dualSensRun ?? sensitivity} />
            </div>
          ) : (
            <div className="glass-panel p-12 rounded-xl border border-border text-center text-slate-400 font-mono text-xs">
              Sensitivity runner output unavailable.
            </div>
          )
        )}

        {/* Activity Timeline */}
        {activeTab === 'timeline' && (
          timelineLoading ? (
            <div className="glass-panel p-12 rounded-xl border border-border text-center text-slate-400 font-mono text-sm">
              <div className="inline-block animate-spin rounded-full h-6 w-6 border-2 border-sky-400 border-t-transparent mr-2" />
              Loading chronological transaction timeline...
            </div>
          ) : timeline ? (
            <TransactionTimeline
              timeline={timeline}
              frequency={timelineFrequency}
              onFrequencyChange={setTimelineFrequency}
              highlightedMotif={highlightedMotifFocus}
              onClearHighlightedMotif={() => setHighlightedMotifFocus(null)}
            />
          ) : (
            <div className="glass-panel p-12 rounded-xl border border-border text-center text-slate-400 font-mono text-xs">
              No timeline data returned for this account.
            </div>
          )
        )}

        {/* Feature Attribution */}
        {activeTab === 'attribution' && <FeatureAttributionPanel risk={risk} />}

        {/* Counterparty Network */}
        {activeTab === 'network' && <NetworkView accountId={dossier.account_id} />}

        {/* Lifecycle & Policy Overview */}
        {activeTab === 'overview' && (
          <div className="space-y-6">
            <RiskAssessmentCard risk={risk} />
            <AccountStatusCard dossier={dossier} />
            <ModelProvenancePanel risk={risk} />
          </div>
        )}

        {/* Masked Profile */}
        {activeTab === 'profile' && (
          <AccountProfile customer={dossier.customer} branch={dossier.branch} />
        )}

        {/* Case Notes & Audit */}
        {activeTab === 'notes' && <CaseNotesView accountId={dossier.account_id} />}
      </div>

      {/* Replay Manifest Modal */}
      {replayManifest && (
        <ReplayManifestModal
          manifest={replayManifest}
          isOpen={showReplayModal}
          onClose={() => setShowReplayModal(false)}
        />
      )}
    </div>
  );
};
