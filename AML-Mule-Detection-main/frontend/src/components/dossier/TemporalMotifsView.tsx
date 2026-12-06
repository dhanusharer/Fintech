import React, { useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock,
  Database,
  FileWarning,
  Filter,
  GitBranch,
  Layers,
  ShieldAlert,
  TrendingUp,
} from 'lucide-react';
import type {
  AccountMotifSummaryResponse,
  CoverageStatus,
  DetectionStatus,
  MotifEpisode,
  MotifInstance,
  MotifResponse,
  MotifRuleEvaluation,
  MotifType,
  RuleStatus,
  TimelineMotifFocus,
} from '../../types';
import { formatINR } from '../../utils/formatters';

export const MOTIF_CLAIM_BOUNDARY_BANNER =
  'Temporal motifs are derived behavioural indicators, not proof of financial crime. Rule execution does not establish criminal intent or trace ownership of funds.';

export interface BadgeStyle {
  label: string;
  bg: string;
  text: string;
  border: string;
}

const RULE_STATUS_STYLES: Record<RuleStatus, BadgeStyle> = {
  POLICY_ALIGNED: {
    label: 'POLICY ALIGNED',
    bg: 'bg-sky-500/15',
    text: 'text-sky-300',
    border: 'border-sky-500/30',
  },
  EXPERIMENTAL: {
    label: 'EXPERIMENTAL',
    bg: 'bg-amber-500/15',
    text: 'text-amber-300',
    border: 'border-amber-500/30',
  },
  INTERNALLY_TESTED: {
    label: 'INTERNALLY TESTED',
    bg: 'bg-indigo-500/15',
    text: 'text-indigo-300',
    border: 'border-indigo-500/30',
  },
  DISABLED: {
    label: 'DISABLED',
    bg: 'bg-slate-500/15',
    text: 'text-slate-400',
    border: 'border-slate-500/30',
  },
};

const DETECTION_STATUS_STYLES: Record<DetectionStatus, BadgeStyle> = {
  DETECTED: {
    label: 'DETECTED',
    bg: 'bg-emerald-500/15',
    text: 'text-emerald-300',
    border: 'border-emerald-500/30',
  },
  NOT_DETECTED: {
    label: 'NOT DETECTED',
    bg: 'bg-slate-500/15',
    text: 'text-slate-300',
    border: 'border-slate-500/30',
  },
  INSUFFICIENT_HISTORY: {
    label: 'INSUFFICIENT HISTORY',
    bg: 'bg-orange-500/15',
    text: 'text-orange-300',
    border: 'border-orange-500/30',
  },
  UNSUPPORTED: {
    label: 'UNSUPPORTED',
    bg: 'bg-red-500/15',
    text: 'text-red-300',
    border: 'border-red-500/30',
  },
  DISABLED: {
    label: 'DISABLED',
    bg: 'bg-slate-700/30',
    text: 'text-slate-400',
    border: 'border-slate-600/40',
  },
};

const COVERAGE_STATUS_STYLES: Record<CoverageStatus, BadgeStyle> = {
  COMPLETE: {
    label: 'COMPLETE',
    bg: 'bg-emerald-500/15',
    text: 'text-emerald-300',
    border: 'border-emerald-500/30',
  },
  PARTIAL: {
    label: 'PARTIAL',
    bg: 'bg-amber-500/15',
    text: 'text-amber-300',
    border: 'border-amber-500/30',
  },
};

const MOTIF_TYPE_LABELS: Record<MotifType, string> = {
  FAN_IN: 'Fan-In Consolidation',
  FAN_OUT: 'Fan-Out Dispersion',
  RAPID_INFLOW_OUTFLOW: 'Rapid Inflow / Outflow',
  BURST_ACTIVITY: 'Burst Activity',
  DORMANT_TO_ACTIVE: 'Dormant-to-Active Shift',
  REPEATED_AMOUNT_PATTERN: 'Repeated Amount Pattern',
};

export function formatRuleStatusBadge(status: RuleStatus): BadgeStyle {
  return (
    RULE_STATUS_STYLES[status] || {
      label: String(status),
      bg: 'bg-slate-500/15',
      text: 'text-slate-300',
      border: 'border-slate-500/30',
    }
  );
}

export function formatDetectionStatusBadge(status: DetectionStatus): BadgeStyle {
  return (
    DETECTION_STATUS_STYLES[status] || {
      label: String(status),
      bg: 'bg-slate-500/15',
      text: 'text-slate-300',
      border: 'border-slate-500/30',
    }
  );
}

export function formatCoverageStatusBadge(status: CoverageStatus): BadgeStyle {
  return COVERAGE_STATUS_STYLES[status] || COVERAGE_STATUS_STYLES.PARTIAL;
}

export function formatMotifTypeLabel(motifType: MotifType | string): string {
  return MOTIF_TYPE_LABELS[motifType as MotifType] || motifType.replace(/_/g, ' ');
}

export function buildMotifSummaryStats(data: MotifResponse | AccountMotifSummaryResponse) {
  const ruleStatusCounts: Record<RuleStatus, number> = {
    EXPERIMENTAL: 0,
    POLICY_ALIGNED: 0,
    INTERNALLY_TESTED: 0,
    DISABLED: 0,
  };
  (data.rule_statuses || []).forEach((rule) => {
    if (rule.rule_status in ruleStatusCounts) {
      ruleStatusCounts[rule.rule_status] += 1;
    }
  });

  const nonDetectedRules = (data.rule_statuses || []).filter(
    (r) =>
      r.detection_status === 'UNSUPPORTED' ||
      r.detection_status === 'INSUFFICIENT_HISTORY' ||
      r.detection_status === 'NOT_DETECTED' ||
      r.detection_status === 'DISABLED'
  );

  const motifsLen = 'motifs' in data && Array.isArray(data.motifs) ? data.motifs.length : 0;
  const episodesLen = 'episodes' in data && Array.isArray(data.episodes) ? data.episodes.length : 0;
  const partitionsExaminedCount =
    'partitions_examined_count' in data
      ? data.partitions_examined_count
      : data.partitions_examined?.length ??
        ('history_coverage' in data ? data.history_coverage?.partitions_examined?.length ?? 0 : 0);

  return {
    totalMotifs: data.total_motifs ?? motifsLen,
    totalEpisodes: data.total_episodes ?? episodesLen,
    ruleStatusCounts,
    nonDetectedRules,
    partitionsExaminedCount,
  };
}

export function resolveEpisodeTransactionIds(
  episode: MotifEpisode,
  motifById: Map<string, MotifInstance>
): string[] {
  const seen = new Set<string>();
  const resolved: string[] = [];
  for (const tid of episode.supporting_transaction_ids || []) {
    if (!seen.has(tid)) {
      seen.add(tid);
      resolved.push(tid);
    }
  }
  for (const mid of episode.supporting_motif_ids || []) {
    const motif = motifById.get(mid);
    if (!motif) continue;
    for (const tid of motif.supporting_transaction_ids || []) {
      if (!seen.has(tid)) {
        seen.add(tid);
        resolved.push(tid);
      }
    }
  }
  return resolved;
}

interface Props {
  summary?: AccountMotifSummaryResponse | null;
  data?: MotifResponse | null;
  isLoading?: boolean;
  isFiltering?: boolean;
  isLoadingMoreMotifs?: boolean;
  isLoadingMoreEpisodes?: boolean;
  error?: unknown;
  onRetry?: () => void;
  selectedMotifType?: MotifType | 'ALL';
  onMotifTypeChange?: (motifType: MotifType | 'ALL') => void;
  onLoadMoreMotifs?: () => void;
  onLoadMoreEpisodes?: () => void;
  onInspectWindow?: (focus: TimelineMotifFocus) => void;
}

export const TemporalMotifsView: React.FC<Props> = ({
  summary = null,
  data,
  isLoading = false,
  isFiltering = false,
  isLoadingMoreMotifs = false,
  isLoadingMoreEpisodes = false,
  error = null,
  onRetry,
  selectedMotifType: controlledMotifType,
  onMotifTypeChange,
  onLoadMoreMotifs,
  onLoadMoreEpisodes,
  onInspectWindow,
}) => {
  const [localMotifType, setLocalMotifType] = useState<MotifType | 'ALL'>('ALL');
  const [expandedEpisodes, setExpandedEpisodes] = useState<Record<string, boolean>>({});
  const [highlightedMotifId, setHighlightedMotifId] = useState<string | null>(null);
  const [jumpNotice, setJumpNotice] = useState<string | null>(null);
  const [showPartitionsList, setShowPartitionsList] = useState<boolean>(false);

  const activeMotifType = controlledMotifType ?? localMotifType;
  const handleSelectMotifType = (nextType: MotifType | 'ALL') => {
    setJumpNotice(null);
    if (onMotifTypeChange) {
      onMotifTypeChange(nextType);
    } else {
      setLocalMotifType(nextType);
    }
  };

  const summaryStats = useMemo(
    () => (data ? buildMotifSummaryStats(data) : summary ? buildMotifSummaryStats(summary) : null),
    [data, summary]
  );

  const motifById = useMemo(() => {
    const map = new Map<string, MotifInstance>();
    (data?.motifs || []).forEach((m) => map.set(m.motif_id, m));
    return map;
  }, [data?.motifs]);

  const availableMotifTypes = useMemo(() => {
    if (!data && !summary) return [];
    const set = new Set<string>();
    Object.keys(data?.motifs_by_type || {}).forEach((t) => set.add(t));
    Object.keys(summary?.motifs_by_type || {}).forEach((t) => set.add(t));
    (data?.motifs || []).forEach((m) => set.add(m.motif_type));
    (data?.rule_statuses || summary?.rule_statuses || []).forEach((r) => set.add(r.motif_type));
    return Array.from(set);
  }, [data, summary]);

  const filteredMotifs = useMemo(() => {
    const list = data?.motifs || [];
    if (activeMotifType === 'ALL') return list;
    if (onMotifTypeChange && data?.motif_type_filter === activeMotifType) return list;
    return list.filter((m) => m.motif_type === activeMotifType);
  }, [data?.motifs, data?.motif_type_filter, activeMotifType, onMotifTypeChange]);

  const filteredEpisodes = useMemo(() => {
    const list = data?.episodes || [];
    if (activeMotifType === 'ALL') return list;
    if (onMotifTypeChange && data?.motif_type_filter === activeMotifType) return list;
    return list.filter((ep) => ep.motif_type === activeMotifType);
  }, [data?.episodes, data?.motif_type_filter, activeMotifType, onMotifTypeChange]);

  if (isLoading && !data) {
    return (
      <div className="space-y-4">
        {summary && (
          <div
            className="glass-panel p-4 rounded-xl border border-border font-mono text-xs flex flex-wrap items-center justify-between gap-3"
            data-testid="motifs-summary-preview"
          >
            <span className="text-slate-300">
              Summary ready: <strong className="text-white">{summary.total_motifs}</strong> motif instances •{' '}
              <strong className="text-sky-400">{summary.total_episodes}</strong> episodes •{' '}
              <strong className="text-emerald-400">{summary.partitions_examined_count}</strong> partitions
            </span>
            <span className="text-slate-400 text-[11px]">Loading paginated details...</span>
          </div>
        )}
        <div
          className="glass-panel p-12 rounded-xl border border-border text-center text-slate-400 font-mono text-sm"
          data-testid="motifs-loading"
        >
          <div className="inline-block animate-spin rounded-full h-6 w-6 border-2 border-sky-400 border-t-transparent mr-2 align-middle" />
          <span>Evaluating temporal motif rules and partition history coverage...</span>
        </div>
      </div>
    );
  }

  if (error) {
    const errorMessage =
      (error as any)?.response?.data?.detail ||
      (error as any)?.response?.data?.message ||
      (error as Error)?.message ||
      'Failed to load temporal motif analysis from the API.';

    return (
      <div
        className="glass-panel p-8 rounded-xl border border-red-500/30 bg-red-500/5 text-center space-y-3 font-mono text-xs"
        data-testid="motifs-error"
      >
        <div className="w-10 h-10 rounded-full bg-red-500/15 border border-red-500/30 text-red-400 flex items-center justify-center mx-auto">
          <AlertTriangle className="w-5 h-5" />
        </div>
        <h3 className="text-sm font-bold text-white uppercase tracking-wider">
          Temporal Motif Analysis Unavailable
        </h3>
        <p className="text-red-300 max-w-lg mx-auto">{errorMessage}</p>
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="px-4 py-1.5 rounded-lg bg-[#080C14] border border-red-500/40 text-red-300 hover:bg-red-500/10 transition-colors font-semibold"
          >
            Retry Motif Query
          </button>
        )}
      </div>
    );
  }

  if (!data || !summaryStats) {
    return (
      <div className="glass-panel p-12 rounded-xl border border-border text-center text-slate-400 font-mono text-xs">
        No temporal motif analysis available for this account.
      </div>
    );
  }

  const coverageBadge = formatCoverageStatusBadge(data.coverage_status);
  const hc = data.history_coverage;
  const partitionsExamined = data.partitions_examined || hc.partitions_examined || [];
  const motifsPagination = data.motifs_pagination ?? null;
  const episodesPagination = data.episodes_pagination ?? null;
  const episodesTotal =
    episodesPagination?.total ?? data.filtered_total_episodes ?? data.total_episodes;
  const motifsTotal = motifsPagination?.total ?? data.filtered_total_motifs ?? data.total_motifs;

  const toggleEpisode = (episodeId: string) => {
    setExpandedEpisodes((prev) => ({ ...prev, [episodeId]: !prev[episodeId] }));
  };

  const handleInspectMotif = (motif: MotifInstance) => {
    onInspectWindow?.({
      sourceType: 'motif',
      sourceId: motif.motif_id,
      motifType: motif.motif_type,
      windowStart: motif.window_start,
      windowEnd: motif.window_end,
      supportingTransactionIds: motif.supporting_transaction_ids || [],
      supportingIdsTruncated: motif.supporting_ids_truncated,
      observationCutoff: motif.observation_cutoff || data.observation_cutoff,
    });
  };

  const handleInspectEpisode = (episode: MotifEpisode) => {
    const resolvedTxIds = resolveEpisodeTransactionIds(episode, motifById);
    onInspectWindow?.({
      sourceType: 'episode',
      sourceId: episode.episode_id,
      motifType: episode.motif_type,
      windowStart: episode.first_observed_at,
      windowEnd: episode.last_observed_at,
      supportingTransactionIds: resolvedTxIds,
      supportingIdsTruncated: episode.supporting_ids_truncated,
      observationCutoff: data.observation_cutoff,
    });
  };

  const handleJumpToMotifCard = (motifId: string) => {
    const loadedMotif = motifById.get(motifId);
    if (!loadedMotif) {
      setJumpNotice(
        `Motif ${motifId} is on a later page. Click "Load More Motifs" below to load and inspect its card.`
      );
      return;
    }
    setJumpNotice(null);
    if (activeMotifType !== 'ALL' && activeMotifType !== loadedMotif.motif_type) {
      handleSelectMotifType('ALL');
    }
    setHighlightedMotifId(motifId);
    const el = document.getElementById(`motif-card-${motifId}`);
    if (el && typeof el.scrollIntoView === 'function') {
      el.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  };

  return (
    <div className="space-y-6" data-testid="temporal-motifs-view">
      {/* E. Claim Boundary Banner (Verbatim) */}
      <div
        className="glass-panel p-4 rounded-xl border border-amber-500/35 bg-amber-500/10 flex items-start gap-3 font-mono text-xs"
        data-testid="motif-claim-boundary-banner"
      >
        <ShieldAlert className="w-5 h-5 text-amber-400 flex-shrink-0 mt-0.5" />
        <div className="space-y-1">
          <span className="text-[10px] font-bold uppercase tracking-wider text-amber-300 block">
            Epistemic Claim Boundary & Non-Adjudicative Notice
          </span>
          <p className="text-amber-100 leading-relaxed">{MOTIF_CLAIM_BOUNDARY_BANNER}</p>
        </div>
      </div>

      {/* A. Motif Summary */}
      <div className="glass-panel p-6 rounded-xl border border-border space-y-5">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 border-b border-border/70 pb-4">
          <div>
            <h3 className="text-sm font-mono font-bold uppercase tracking-wider text-white flex items-center gap-2">
              <GitBranch className="w-4 h-4 text-sky-400" />
              Temporal Motif Summary & Rule Governance
            </h3>
            <p className="text-xs text-slate-400 mt-1 font-mono">
              Catalogue <strong className="text-slate-200">{data.rule_catalogue_version}</strong> • Grouping{' '}
              <strong className="text-slate-200">{data.episode_grouping_rule_version}</strong> • Cutoff{' '}
              <strong className="text-slate-200">{data.observation_cutoff}</strong>
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
            <span
              className={`px-2.5 py-1 rounded-lg border font-bold text-[11px] ${coverageBadge.bg} ${coverageBadge.text} ${coverageBadge.border}`}
              data-testid="coverage-status-badge"
            >
              COVERAGE: {coverageBadge.label}
            </span>
            <span className="px-2.5 py-1 rounded-lg bg-[#080C14] border border-border text-slate-300 text-[11px]">
              Direction Semantics:{' '}
              <strong className={data.direction_semantics_verified ? 'text-emerald-400' : 'text-amber-400'}>
                {data.direction_semantics_verified ? 'VERIFIED' : 'UNVERIFIED'}
              </strong>
            </span>
          </div>
        </div>

        {/* Top KPI Grid */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 font-mono text-xs">
          <div className="p-4 rounded-xl bg-[#080C14] border border-border space-y-1">
            <span className="text-slate-400 text-[10px] uppercase block">Detected Motif Instances</span>
            <span className="text-2xl font-bold text-white block" data-testid="summary-total-motifs">
              {summaryStats.totalMotifs}
            </span>
            <span className="text-slate-500 text-[10px] block">Preserved individual rule windows</span>
          </div>

          <div className="p-4 rounded-xl bg-[#080C14] border border-border space-y-1">
            <span className="text-slate-400 text-[10px] uppercase block">Grouped Episodes</span>
            <span className="text-2xl font-bold text-sky-400 block" data-testid="summary-total-episodes">
              {summaryStats.totalEpisodes}
            </span>
            <span className="text-slate-500 text-[10px] block">
              Near-contiguous window clusters ({data.episode_grouping_rule_version})
            </span>
          </div>

          <div className="p-4 rounded-xl bg-[#080C14] border border-border space-y-1">
            <span className="text-slate-400 text-[10px] uppercase block">Partitions Examined</span>
            <span className="text-2xl font-bold text-emerald-400 block">
              {summaryStats.partitionsExaminedCount}
            </span>
            <span className="text-slate-500 text-[10px] block">
              Of {hc.total_source_partitions} primary partitions
            </span>
          </div>

          <div className="p-4 rounded-xl bg-[#080C14] border border-border space-y-1.5">
            <span className="text-slate-400 text-[10px] uppercase block">Rule Governance Mix</span>
            <div className="flex flex-wrap gap-1.5 pt-0.5">
              {(['POLICY_ALIGNED', 'EXPERIMENTAL', 'INTERNALLY_TESTED', 'DISABLED'] as RuleStatus[]).map((status) => {
                const count = summaryStats.ruleStatusCounts[status];
                if (count === 0 && status === 'INTERNALLY_TESTED') return null;
                const style = formatRuleStatusBadge(status);
                return (
                  <span
                    key={status}
                    className={`px-2 py-0.5 rounded border text-[10px] font-bold ${style.bg} ${style.text} ${style.border}`}
                  >
                    {status}: {count}
                  </span>
                );
              })}
            </div>
          </div>
        </div>

        {/* Distribution by Motif Type */}
        <div className="space-y-2 font-mono text-xs">
          <span className="text-[10px] uppercase tracking-wider text-slate-400 block">
            Distribution by Motif Type
          </span>
          {Object.keys(data.motifs_by_type || {}).length > 0 ? (
            <div className="flex flex-wrap gap-2">
              {Object.entries(data.motifs_by_type).map(([motifType, count]) => {
                const epCount = data.episodes_by_type?.[motifType] ?? 0;
                return (
                  <div
                    key={motifType}
                    className="px-3 py-1.5 rounded-lg bg-[#080C14] border border-border flex items-center gap-2"
                  >
                    <span className="text-slate-200 font-bold">{motifType}</span>
                    <span className="text-sky-400 font-bold">{count} windows</span>
                    <span className="text-slate-500">•</span>
                    <span className="text-indigo-300">{epCount} episodes</span>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="px-3 py-2 rounded-lg bg-[#080C14] border border-border text-slate-400 text-[11px]">
              0 motif instances detected across configured temporal rules.
            </div>
          )}
        </div>
      </div>

      {/* Type Filter Bar */}
      {availableMotifTypes.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
          <span className="text-slate-400 mr-1 flex items-center gap-1">
            <Filter className="w-3.5 h-3.5" /> Motif Filter:
          </span>
          <button
            type="button"
            onClick={() => handleSelectMotifType('ALL')}
            className={`px-3 py-1 rounded-lg border transition-colors ${
              activeMotifType === 'ALL'
                ? 'bg-sky-500/20 text-sky-400 border-sky-500/40 font-bold'
                : 'bg-[#080C14] text-slate-400 border-border hover:text-white'
            }`}
          >
            ALL ({data.total_motifs} motifs / {data.total_episodes} episodes)
          </button>
          {availableMotifTypes.map((type) => (
            <button
              key={type}
              type="button"
              onClick={() => handleSelectMotifType(type as MotifType)}
              className={`px-3 py-1 rounded-lg border transition-colors ${
                activeMotifType === type
                  ? 'bg-sky-500/20 text-sky-400 border-sky-500/40 font-bold'
                  : 'bg-[#080C14] text-slate-400 border-border hover:text-white'
              }`}
            >
              {type}
            </button>
          ))}
          {isFiltering && (
            <span className="text-[11px] text-sky-300 ml-1">Updating filter...</span>
          )}
        </div>
      )}

      {/* C. Episode Explorer (Grouped episodes with expandable supporting_motif_ids; motif instances remain visible below) */}
      <div className="glass-panel p-6 rounded-xl border border-border space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-border/70 pb-3">
          <div>
            <h4 className="text-sm font-mono font-bold uppercase tracking-wider text-white flex items-center gap-2">
              <Layers className="w-4 h-4 text-indigo-400" />
              Episode Explorer ({filteredEpisodes.length} of {episodesTotal})
            </h4>
            <p className="text-xs text-slate-400 mt-0.5 font-mono">
              Contiguous or near-contiguous motif windows grouped without hiding underlying motif instances.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono text-slate-400">
            <span data-testid="episodes-pagination-status">
              Showing {filteredEpisodes.length} of {episodesTotal} •{' '}
              {episodesPagination?.has_more ? 'More available' : 'All loaded'}
            </span>
            <span>• Grouping Rule: {data.episode_grouping_rule_version}</span>
          </div>
        </div>

        {jumpNotice && (
          <div
            className="p-3 rounded-lg bg-sky-500/10 border border-sky-500/30 text-sky-200 font-mono text-[11px]"
            data-testid="motif-jump-notice"
          >
            {jumpNotice}
          </div>
        )}

        {filteredEpisodes.length === 0 ? (
          <div
            className="p-6 rounded-xl bg-[#080C14] border border-border text-center text-slate-400 font-mono text-xs"
            data-testid="empty-episodes-state"
          >
            No grouped motif episodes recorded for the selected filter.
          </div>
        ) : (
          <div className="space-y-3">
            {filteredEpisodes.map((episode) => {
              const ruleBadge = formatRuleStatusBadge(episode.rule_status);
              const isExpanded = !!expandedEpisodes[episode.episode_id];
              const resolvedTxIds = resolveEpisodeTransactionIds(episode, motifById);
              return (
                <div
                  key={episode.episode_id}
                  className="p-4 rounded-xl bg-[#080C14] border border-border space-y-3 font-mono text-xs"
                  data-testid={`episode-card-${episode.episode_id}`}
                >
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 border-b border-border/60 pb-2.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="px-2 py-0.5 rounded bg-surface border border-indigo-500/30 text-indigo-300 font-bold">
                        {episode.episode_id}
                      </span>
                      <span className="text-white font-bold">{episode.motif_type}</span>
                      <span
                        className={`px-2 py-0.5 rounded border text-[10px] font-bold ${ruleBadge.bg} ${ruleBadge.text} ${ruleBadge.border}`}
                      >
                        {ruleBadge.label}
                      </span>
                      <span className="text-slate-400 text-[11px]">
                        {episode.rule_id} ({episode.rule_version})
                      </span>
                    </div>

                    {onInspectWindow && (
                      <button
                        type="button"
                        onClick={() => handleInspectEpisode(episode)}
                        className="px-3 py-1.5 rounded-lg bg-sky-500/15 border border-sky-500/40 text-sky-300 hover:bg-sky-500/25 transition-colors text-[11px] font-bold inline-flex items-center gap-1.5 self-start md:self-auto"
                      >
                        <TrendingUp className="w-3.5 h-3.5" />
                        <span>Inspect Window in Timeline</span>
                      </button>
                    )}
                  </div>

                  <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 text-[11px]">
                    <div>
                      <span className="text-slate-500 uppercase text-[10px] block">First .. Last Observed</span>
                      <span className="text-slate-200 font-semibold block">
                        {episode.first_observed_at} .. {episode.last_observed_at}
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-500 uppercase text-[10px] block">Window Count</span>
                      <span className="text-sky-300 font-bold block">{episode.window_count} windows</span>
                    </div>
                    <div>
                      <span className="text-slate-500 uppercase text-[10px] block">Unique Transactions</span>
                      <span className="text-white font-bold block">
                        {episode.unique_transaction_count} txns
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-500 uppercase text-[10px] block">Max Gap Threshold</span>
                      <span className="text-slate-300 block">{episode.max_gap_hours_applied}h</span>
                    </div>
                  </div>

                  {/* Expandable linked supporting_motif_ids */}
                  <div className="pt-1">
                    <button
                      type="button"
                      onClick={() => toggleEpisode(episode.episode_id)}
                      className="text-[11px] text-sky-400 hover:text-sky-300 flex items-center gap-1 font-semibold"
                      data-testid={`toggle-episode-${episode.episode_id}`}
                    >
                      {isExpanded ? (
                        <ChevronDown className="w-3.5 h-3.5" />
                      ) : (
                        <ChevronRight className="w-3.5 h-3.5" />
                      )}
                      <span>
                        Supporting Motif Windows ({episode.supporting_motif_ids.length}) & Transaction Refs (
                        {resolvedTxIds.length}
                        {episode.supporting_ids_truncated ? '+' : ''})
                      </span>
                    </button>

                    {isExpanded && (
                      <div
                        className="mt-2.5 p-3 rounded-lg bg-surface/60 border border-border space-y-2.5 text-[11px]"
                        data-testid={`episode-details-${episode.episode_id}`}
                      >
                        <div>
                          <span className="text-slate-400 uppercase text-[10px] block mb-1">
                            Supporting Motif IDs (click to locate instance):
                          </span>
                          <div className="flex flex-wrap gap-1.5">
                            {episode.supporting_motif_ids.map((mid) => {
                              const linkedMotif = motifById.get(mid);
                              return (
                                <button
                                  key={mid}
                                  type="button"
                                  onClick={() => handleJumpToMotifCard(mid)}
                                  className="px-2 py-0.5 rounded bg-[#080C14] border border-sky-500/30 text-sky-300 hover:bg-sky-500/15 transition-colors text-[10px]"
                                  title={
                                    linkedMotif
                                      ? `${linkedMotif.window_start} -> ${linkedMotif.window_end}`
                                      : `${mid} (load more motifs if not yet visible)`
                                  }
                                >
                                  {mid}
                                  {!linkedMotif ? ' (later page)' : ''}
                                </button>
                              );
                            })}
                          </div>
                        </div>

                        {resolvedTxIds.length > 0 && (
                          <div>
                            <span className="text-slate-400 uppercase text-[10px] block mb-1">
                              Supporting Transaction IDs
                              {episode.supporting_ids_truncated
                                ? ` (bounded sample; ${episode.unique_transaction_count} unique txns)`
                                : ''}
                              :
                            </span>
                            <div className="flex flex-wrap gap-1.5">
                              {resolvedTxIds.map((txId) => (
                                <span
                                  key={txId}
                                  className="px-2 py-0.5 rounded bg-[#080C14] border border-slate-700 text-slate-300 text-[10px]"
                                >
                                  {txId}
                                </span>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  <div className="text-amber-200/80 text-[11px] flex items-start gap-1.5">
                    <AlertTriangle className="w-3.5 h-3.5 text-amber-400 flex-shrink-0 mt-0.5" />
                    <span>{episode.limitations}</span>
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {episodesPagination?.has_more && onLoadMoreEpisodes && (
          <div className="pt-2 flex justify-center">
            <button
              type="button"
              onClick={onLoadMoreEpisodes}
              disabled={isLoadingMoreEpisodes}
              data-testid="load-more-episodes-btn"
              className="px-4 py-2 rounded-lg bg-indigo-500/15 border border-indigo-500/40 text-indigo-300 hover:bg-indigo-500/25 disabled:opacity-50 transition-colors font-mono text-xs font-bold"
            >
              {isLoadingMoreEpisodes
                ? 'Loading More Episodes...'
                : `Load More Episodes (${filteredEpisodes.length} of ${episodesTotal})`}
            </button>
          </div>
        )}
      </div>

      {/* B. Motif Instance Explorer & Rule Status Table */}
      <div className="glass-panel p-6 rounded-xl border border-border space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-border/70 pb-3">
          <div>
            <h4 className="text-sm font-mono font-bold uppercase tracking-wider text-white flex items-center gap-2">
              <Activity className="w-4 h-4 text-sky-400" />
              Motif Instance Explorer ({filteredMotifs.length} of {motifsTotal})
            </h4>
            <p className="text-xs text-slate-400 mt-0.5 font-mono">
              Every individual motif window with traceable ledger transaction IDs and rule governance status.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono text-slate-400">
            <span data-testid="motifs-pagination-status">
              Showing {filteredMotifs.length} of {motifsTotal} •{' '}
              {motifsPagination?.has_more ? 'More available' : 'All loaded'}
            </span>
            {data.transaction_refs_deduplicated && (
              <span className="px-2 py-0.5 rounded bg-sky-500/10 border border-sky-500/30 text-sky-300 text-[10px]">
                Deduplicated episode refs
              </span>
            )}
          </div>
        </div>

        {filteredMotifs.length === 0 ? (
          <div
            className="p-6 rounded-xl bg-[#080C14] border border-border text-center space-y-1.5 font-mono text-xs"
            data-testid="empty-motifs-state"
          >
            <p className="text-slate-200 font-bold">No Temporal Motif Instances Detected</p>
            <p className="text-slate-400">
              No transaction windows met the configured rule criteria within the observed history up to{' '}
              {data.observation_cutoff}. Check Rule Evaluation Statuses below for NOT_DETECTED,
              INSUFFICIENT_HISTORY, or UNSUPPORTED explanations.
            </p>
          </div>
        ) : (
          <div className="space-y-3">
            {filteredMotifs.map((motif) => {
              const ruleBadge = formatRuleStatusBadge(motif.rule_status);
              const isHighlighted = highlightedMotifId === motif.motif_id;

              return (
                <div
                  key={motif.motif_id}
                  id={`motif-card-${motif.motif_id}`}
                  className={`p-4 rounded-xl bg-[#080C14] border space-y-3 font-mono text-xs transition-colors ${
                    isHighlighted ? 'border-sky-400 ring-1 ring-sky-400/40' : 'border-border'
                  }`}
                  data-testid={`motif-card-${motif.motif_id}`}
                >
                  {/* Top Row */}
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 border-b border-border/60 pb-2.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="px-2 py-0.5 rounded bg-surface border border-border text-sky-400 font-bold">
                        {motif.motif_id}
                      </span>
                      <span className="text-white font-bold">{motif.motif_type}</span>
                      <span className="text-slate-400 text-[11px]">
                        ({formatMotifTypeLabel(motif.motif_type)})
                      </span>
                      <span
                        className={`px-2 py-0.5 rounded border text-[10px] font-bold ${ruleBadge.bg} ${ruleBadge.text} ${ruleBadge.border}`}
                      >
                        {ruleBadge.label}
                      </span>
                      <span className="text-slate-400 text-[11px]">
                        {motif.rule_id} / {motif.rule_version}
                      </span>
                    </div>

                    {onInspectWindow && (
                      <button
                        type="button"
                        onClick={() => handleInspectMotif(motif)}
                        className="px-3 py-1.5 rounded-lg bg-sky-500/15 border border-sky-500/40 text-sky-300 hover:bg-sky-500/25 transition-colors text-[11px] font-bold inline-flex items-center gap-1.5 self-start md:self-auto"
                      >
                        <TrendingUp className="w-3.5 h-3.5" />
                        <span>Inspect Window in Timeline</span>
                      </button>
                    )}
                  </div>

                  {/* Metrics Grid */}
                  <div className="grid grid-cols-2 md:grid-cols-5 gap-3 text-[11px]">
                    <div className="col-span-2 md:col-span-2">
                      <span className="text-slate-500 uppercase text-[10px] block">Window Interval</span>
                      <span className="text-slate-200 font-semibold flex items-center gap-1">
                        <Clock className="w-3 h-3 text-sky-400 flex-shrink-0" />
                        <span>
                          {motif.window_start} -&gt; {motif.window_end}
                        </span>
                      </span>
                    </div>

                    <div>
                      <span className="text-slate-500 uppercase text-[10px] block">Transactions</span>
                      <span className="text-white font-bold block">{motif.transaction_count}</span>
                    </div>

                    {motif.counterparty_count !== null && motif.counterparty_count !== undefined && (
                      <div>
                        <span className="text-slate-500 uppercase text-[10px] block">Counterparties</span>
                        <span className="text-indigo-300 font-bold block">{motif.counterparty_count}</span>
                      </div>
                    )}

                    {motif.total_inflow !== null && motif.total_inflow !== undefined && (
                      <div>
                        <span className="text-slate-500 uppercase text-[10px] block">Window Inflow</span>
                        <span className="text-emerald-400 font-bold block">
                          {formatINR(motif.total_inflow)}
                        </span>
                      </div>
                    )}

                    {motif.total_outflow !== null && motif.total_outflow !== undefined && (
                      <div>
                        <span className="text-slate-500 uppercase text-[10px] block">Window Outflow</span>
                        <span className="text-red-400 font-bold block">
                          {formatINR(motif.total_outflow)}
                        </span>
                      </div>
                    )}
                  </div>

                  {/* Traceable supporting_transaction_ids */}
                  <div className="p-3 rounded-lg bg-surface/60 border border-border/70 space-y-1.5 text-[11px]">
                    <div className="flex items-center justify-between">
                      <span className="text-slate-400 uppercase text-[10px]">
                        Traceable Supporting Transaction IDs ({motif.supporting_transaction_ids.length}
                        {motif.supporting_ids_truncated
                          ? ` of ${motif.total_supporting_events} total`
                          : ''}
                        )
                      </span>
                      {motif.supporting_ids_truncated && (
                        <span className="px-2 py-0.5 rounded bg-amber-500/15 border border-amber-500/30 text-amber-300 text-[10px]">
                          BOUNDED SAMPLE
                        </span>
                      )}
                    </div>
                    {motif.supporting_transaction_ids.length > 0 ? (
                      <div className="flex flex-wrap gap-1.5">
                        {motif.supporting_transaction_ids.map((txId) => (
                          <span
                            key={txId}
                            className="px-2 py-0.5 rounded bg-[#080C14] border border-slate-700 text-slate-300 text-[10px]"
                          >
                            {txId}
                          </span>
                        ))}
                      </div>
                    ) : (
                      <span className="text-slate-500 text-[10px]">No transaction IDs attached.</span>
                    )}
                  </div>

                  {/* Limitations */}
                  <div className="text-amber-200/80 text-[11px] flex items-start gap-1.5">
                    <AlertTriangle className="w-3.5 h-3.5 text-amber-400 flex-shrink-0 mt-0.5" />
                    <span>
                      <strong>Limitation:</strong> {motif.limitations}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {motifsPagination?.has_more && onLoadMoreMotifs && (
          <div className="pt-2 flex justify-center">
            <button
              type="button"
              onClick={onLoadMoreMotifs}
              disabled={isLoadingMoreMotifs}
              data-testid="load-more-motifs-btn"
              className="px-4 py-2 rounded-lg bg-sky-500/15 border border-sky-500/40 text-sky-300 hover:bg-sky-500/25 disabled:opacity-50 transition-colors font-mono text-xs font-bold"
            >
              {isLoadingMoreMotifs
                ? 'Loading More Motifs...'
                : `Load More Motifs (${filteredMotifs.length} of ${motifsTotal})`}
            </button>
          </div>
        )}

        {/* Rule Status Table (UNSUPPORTED / INSUFFICIENT_HISTORY / NOT_DETECTED / DETECTED / DISABLED) */}
        <div className="pt-4 border-t border-border/70 space-y-3" data-testid="rule-status-table-section">
          <div className="flex items-center justify-between">
            <h5 className="text-xs font-mono font-bold uppercase tracking-wider text-slate-200 flex items-center gap-2">
              <FileWarning className="w-4 h-4 text-amber-400" />
              Rule Evaluation Status Table (All Evaluated Rules)
            </h5>
            <span className="text-[11px] font-mono text-slate-400">
              {summaryStats.nonDetectedRules.length} non-detected / unsupported / disabled
            </span>
          </div>

          <div className="overflow-x-auto rounded-xl border border-border bg-[#080C14]">
            <table className="w-full text-left font-mono text-[11px]">
              <thead className="border-b border-border text-[10px] uppercase text-slate-400 bg-surface/60">
                <tr>
                  <th className="py-2.5 px-3">Motif / Rule</th>
                  <th className="py-2.5 px-3">Rule Status</th>
                  <th className="py-2.5 px-3">Detection Status</th>
                  <th className="py-2.5 px-3">Candidates</th>
                  <th className="py-2.5 px-3">Reason & Limitations</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border/60">
                {(data.rule_statuses || []).map((rule: MotifRuleEvaluation) => {
                  const rBadge = formatRuleStatusBadge(rule.rule_status);
                  const dBadge = formatDetectionStatusBadge(rule.detection_status);
                  return (
                    <tr key={`${rule.rule_id}-${rule.motif_type}`} data-testid={`rule-row-${rule.motif_type}`}>
                      <td className="py-2.5 px-3 align-top">
                        <div className="text-white font-bold">{rule.motif_type}</div>
                        <div className="text-slate-400 text-[10px]">
                          {rule.rule_id} • {rule.rule_version}
                        </div>
                      </td>
                      <td className="py-2.5 px-3 align-top">
                        <span
                          className={`inline-block px-2 py-0.5 rounded border text-[10px] font-bold ${rBadge.bg} ${rBadge.text} ${rBadge.border}`}
                        >
                          {rBadge.label}
                        </span>
                      </td>
                      <td className="py-2.5 px-3 align-top">
                        <span
                          className={`inline-block px-2 py-0.5 rounded border text-[10px] font-bold ${dBadge.bg} ${dBadge.text} ${dBadge.border}`}
                        >
                          {rule.detection_status}
                        </span>
                      </td>
                      <td className="py-2.5 px-3 align-top text-slate-200 font-bold">
                        {rule.candidate_count}
                      </td>
                      <td className="py-2.5 px-3 align-top space-y-1 max-w-md">
                        <div className="text-slate-200">{rule.reason}</div>
                        <div className="text-slate-400 text-[10px]">{rule.limitations}</div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* D. Data Coverage Panel */}
      <div className="glass-panel p-6 rounded-xl border border-border space-y-4" data-testid="data-coverage-panel">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-border/70 pb-3">
          <h4 className="text-sm font-mono font-bold uppercase tracking-wider text-white flex items-center gap-2">
            <Database className="w-4 h-4 text-emerald-400" />
            Data Coverage, Partition Pruning & History Integrity
          </h4>
          <span
            className={`px-2.5 py-0.5 rounded border text-[10px] font-mono font-bold ${coverageBadge.bg} ${coverageBadge.text} ${coverageBadge.border}`}
          >
            {data.coverage_status}
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3 font-mono text-xs">
          <div className="p-3.5 rounded-xl bg-[#080C14] border border-border space-y-1">
            <span className="text-slate-400 text-[10px] uppercase block">Available Historical Range</span>
            <span className="text-white font-bold block text-[11px]">
              {hc.earliest_observed_ts || hc.dataset_history_start} -&gt;{' '}
              {hc.latest_observed_ts || hc.observation_cutoff}
            </span>
            <span className="text-slate-500 text-[10px] block">
              Observed span: {hc.observed_span_days} days (Cutoff: {hc.observation_cutoff})
            </span>
          </div>

          <div className="p-3.5 rounded-xl bg-[#080C14] border border-border space-y-1">
            <span className="text-slate-400 text-[10px] uppercase block">Partitions Examined</span>
            <span className="text-sky-400 font-bold block text-base">
              {partitionsExamined.length} examined
            </span>
            <span className="text-slate-500 text-[10px] block">
              Matched: {hc.candidate_partitions_matched} / {hc.total_source_partitions} source • Non-empty:{' '}
              {hc.partitions_with_rows?.length ?? 0}
            </span>
          </div>

          <div className="p-3.5 rounded-xl bg-[#080C14] border border-border space-y-1">
            <span className="text-slate-400 text-[10px] uppercase block">Events Scanned -&gt; Retained</span>
            <span className="text-emerald-400 font-bold block text-base">
              {data.raw_events_scanned.toLocaleString()} -&gt; {data.valid_events_retained.toLocaleString()}
            </span>
            <span className="text-slate-500 text-[10px] block">
              Excluded: {data.excluded_events} • Dupes removed: {data.duplicate_ids_removed}
            </span>
          </div>

          <div className="p-3.5 rounded-xl bg-[#080C14] border border-border space-y-1">
            <span className="text-slate-400 text-[10px] uppercase block">Negative Postings Isolated</span>
            <span className="text-amber-300 font-bold block text-base">
              {data.negative_postings_isolated}
            </span>
            <span className="text-slate-500 text-[10px] block">
              Reversal/adjustment delta: {formatINR(hc.negative_postings_total_delta)}
            </span>
          </div>
        </div>

        {/* Censoring, Truncation & Enrichment Status Flags */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 font-mono text-[11px]">
          <div className="p-3 rounded-lg bg-[#080C14] border border-border flex items-start justify-between gap-2">
            <div>
              <span className="text-slate-400 uppercase text-[10px] block">Left-Censored History</span>
              <span className={hc.left_censored ? 'text-amber-300 font-bold' : 'text-emerald-400 font-bold'}>
                {hc.left_censored ? 'YES (LEFT-CENSORED)' : 'NO'}
              </span>
              {hc.left_censoring_note && (
                <p className="text-slate-400 text-[10px] mt-1">{hc.left_censoring_note}</p>
              )}
            </div>
          </div>

          <div className="p-3 rounded-lg bg-[#080C14] border border-border flex items-start justify-between gap-2">
            <div>
              <span className="text-slate-400 uppercase text-[10px] block">History Truncation</span>
              <span className={data.history_truncated ? 'text-amber-300 font-bold' : 'text-emerald-400 font-bold'}>
                {data.history_truncated
                  ? `TRUNCATED${hc.truncation_limit ? ` (cap ${hc.truncation_limit})` : ''}`
                  : 'NOT TRUNCATED'}
              </span>
              <p className="text-slate-400 text-[10px] mt-1">
                Post-cutoff excluded: {hc.post_cutoff_excluded} • Missing ts: {hc.missing_timestamp_excluded}
              </p>
            </div>
          </div>

          <div className="p-3 rounded-lg bg-[#080C14] border border-border flex items-start justify-between gap-2">
            <div>
              <span className="text-slate-400 uppercase text-[10px] block">Additional Enrichment</span>
              <span
                className={
                  hc.additional_enrichment_available === true
                    ? 'text-emerald-400 font-bold'
                    : hc.additional_enrichment_available === false
                    ? 'text-amber-300 font-bold'
                    : 'text-slate-300 font-bold'
                }
              >
                {hc.additional_enrichment_available === true
                  ? 'AVAILABLE'
                  : hc.additional_enrichment_available === false
                  ? 'PARTIAL / MISSING'
                  : 'NOT VERIFIED'}
              </span>
              {hc.additional_enrichment_note && (
                <p className="text-slate-400 text-[10px] mt-1">{hc.additional_enrichment_note}</p>
              )}
            </div>
          </div>
        </div>

        {/* Examined Partitions Toggle */}
        {partitionsExamined.length > 0 && (
          <div className="font-mono text-[11px]">
            <button
              type="button"
              onClick={() => setShowPartitionsList((v) => !v)}
              className="text-sky-400 hover:text-sky-300 flex items-center gap-1 font-semibold"
            >
              {showPartitionsList ? (
                <ChevronDown className="w-3.5 h-3.5" />
              ) : (
                <ChevronRight className="w-3.5 h-3.5" />
              )}
              <span>Examined Partition Paths ({partitionsExamined.length})</span>
            </button>
            {showPartitionsList && (
              <div className="mt-2 flex flex-wrap gap-1.5">
                {partitionsExamined.map((part) => (
                  <span
                    key={part}
                    className="px-2 py-0.5 rounded bg-[#080C14] border border-border text-slate-300 text-[10px]"
                  >
                    {part}
                  </span>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Coverage Notes & Limitations */}
        {((data.limitations && data.limitations.length > 0) ||
          (hc.coverage_notes && hc.coverage_notes.length > 0)) && (
          <div className="p-3.5 rounded-xl bg-[#080C14] border border-border space-y-2 font-mono text-[11px]">
            <span className="text-slate-400 uppercase text-[10px] font-bold block">
              Coverage & Partition Limitations
            </span>
            <ul className="space-y-1 text-slate-300 list-disc list-inside">
              {(data.limitations || []).map((note, idx) => (
                <li key={`lim-${idx}`}>{note}</li>
              ))}
              {(hc.coverage_notes || []).map((note, idx) => (
                <li key={`cov-${idx}`}>{note}</li>
              ))}
            </ul>
          </div>
        )}

        {/* Footer Disclaimer echo */}
        <div className="p-3 rounded-lg bg-slate-800/40 border border-slate-700/60 text-[11px] font-mono text-slate-300 flex items-start gap-2">
          <CheckCircle2 className="w-4 h-4 text-sky-400 flex-shrink-0 mt-0.5" />
          <span>{data.disclaimer || MOTIF_CLAIM_BOUNDARY_BANNER}</span>
        </div>
      </div>
    </div>
  );
};
