// @vitest-environment jsdom
import React from 'react';
import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, fireEvent, cleanup, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import '@testing-library/jest-dom/vitest';
import { api, apiClient } from '../api/client';
import { AccountDossierPage } from '../pages/AccountDossierPage';
import {
  TemporalMotifsView,
  MOTIF_CLAIM_BOUNDARY_BANNER,
  formatRuleStatusBadge,
  formatDetectionStatusBadge,
  buildMotifSummaryStats,
  resolveEpisodeTransactionIds,
} from '../components/dossier/TemporalMotifsView';
import {
  TransactionTimeline,
  resolveHighlightBucketBounds,
} from '../components/dossier/TransactionTimeline';
import { mockDossier, mockRisk, mockEvidence } from './dossier.test';
import type {
  AccountMotifSummaryResponse,
  EvidenceManifestResponse,
  MotifResponse,
  TimelineMotifFocus,
  TimelineResponse,
} from '../types';

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

if (typeof globalThis.ResizeObserver === 'undefined') {
  globalThis.ResizeObserver = class ResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  };
}

const mockMotifAnalysis: MotifResponse = {
  account_id: 'ACCT_156301',
  rule_catalogue_version: 'motif_rules_v1.0',
  episode_grouping_rule_version: 'episode_v1.0',
  observation_cutoff: '2025-06-30T23:59:59Z',
  direction_semantics_verified: true,
  coverage_status: 'PARTIAL',
  partitions_examined: ['batch-4/part_0308.parquet', 'batch-4/part_0396.parquet'],
  raw_events_scanned: 532,
  valid_events_retained: 519,
  excluded_events: 13,
  negative_postings_isolated: 2,
  duplicate_ids_removed: 1,
  history_truncated: false,
  history_coverage: {
    account_opening_date: '2022-10-27',
    dataset_history_start: '2020-07-01T00:00:00Z',
    observation_cutoff: '2025-06-30T23:59:59Z',
    coverage_status: 'PARTIAL',
    total_source_partitions: 396,
    candidate_partitions_matched: 2,
    partitions_examined: ['batch-4/part_0308.parquet', 'batch-4/part_0396.parquet'],
    partitions_with_rows: ['batch-4/part_0308.parquet', 'batch-4/part_0396.parquet'],
    failed_partitions: [],
    left_censored: true,
    left_censoring_note: 'Account history starts after dataset window baseline or has pre-extract activity.',
    earliest_observed_ts: '2023-02-01T10:15:00Z',
    latest_observed_ts: '2025-06-29T18:45:00Z',
    observed_span_days: 879,
    raw_events_scanned: 532,
    valid_events_retained: 519,
    excluded_events_total: 13,
    positive_inflow_count: 260,
    positive_outflow_count: 259,
    post_cutoff_excluded: 10,
    missing_timestamp_excluded: 0,
    duplicate_ids_removed: 1,
    negative_postings_isolated: 2,
    negative_postings_total_delta: -1250.5,
    ambiguous_direction_count: 0,
    missing_counterparty_count: 0,
    system_counterparty_count: 0,
    history_truncated: false,
    truncation_limit: null,
    additional_enrichment_available: false,
    additional_enrichment_note: 'transactions_additional missing for 85/396 partitions (batch-4 part_0311..0396).',
    coverage_notes: ['Footer min/max pruning matched 2 of 396 partitions.'],
  },
  total_motifs: 2,
  total_episodes: 1,
  motif_type_filter: null,
  filtered_total_motifs: 2,
  filtered_total_episodes: 1,
  motifs_pagination: {
    offset: 0,
    limit: 25,
    total: 2,
    returned: 2,
    has_more: false,
    next_offset: null,
  },
  episodes_pagination: {
    offset: 0,
    limit: 25,
    total: 1,
    returned: 1,
    has_more: false,
    next_offset: null,
  },
  transaction_refs_deduplicated: false,
  transaction_refs: null,
  motifs_by_type: {
    BURST_ACTIVITY: 1,
    FAN_IN: 1,
  },
  episodes_by_type: {
    BURST_ACTIVITY: 1,
  },
  motifs: [
    {
      motif_id: 'MOTIF-BURST-001',
      account_id: 'ACCT_156301',
      motif_type: 'BURST_ACTIVITY',
      rule_id: 'RULE_BURST_V1',
      rule_version: '1.0.0',
      rule_status: 'POLICY_ALIGNED',
      window_start: '2025-06-27T00:00:00Z',
      window_end: '2025-06-28T00:00:00Z',
      transaction_count: 14,
      counterparty_count: null,
      total_inflow: 85000.0,
      total_outflow: 72000.0,
      supporting_transaction_ids: ['TXN_1001', 'TXN_1002', 'TXN_1003'],
      total_supporting_events: 14,
      supporting_ids_truncated: true,
      observation_cutoff: '2025-06-30T23:59:59Z',
      detection_status: 'DETECTED',
      limitations: 'Window spike reflects event clustering; does not prove structuring or illicit intent.',
      evidence_metadata: {},
      generated_at: '2026-11-25T16:00:00Z',
    },
    {
      motif_id: 'MOTIF-FANIN-002',
      account_id: 'ACCT_156301',
      motif_type: 'FAN_IN',
      rule_id: 'RULE_FANIN_V1',
      rule_version: '1.0.0',
      rule_status: 'EXPERIMENTAL',
      window_start: '2025-06-28T06:00:00Z',
      window_end: '2025-06-29T06:00:00Z',
      transaction_count: 9,
      counterparty_count: 6,
      total_inflow: 120000.0,
      total_outflow: null,
      supporting_transaction_ids: ['TXN_2001', 'TXN_2002'],
      total_supporting_events: 2,
      supporting_ids_truncated: false,
      observation_cutoff: '2025-06-30T23:59:59Z',
      detection_status: 'DETECTED',
      limitations: 'Many-to-one credit clustering may reflect legitimate collections or merchant inflows.',
      evidence_metadata: {},
      generated_at: '2026-11-25T16:00:00Z',
    },
  ],
  episodes: [
    {
      episode_id: 'EP-abc123def456',
      account_id: 'ACCT_156301',
      motif_type: 'BURST_ACTIVITY',
      rule_id: 'RULE_BURST_V1',
      rule_version: '1.0.0',
      rule_status: 'POLICY_ALIGNED',
      first_observed_at: '2025-06-27T00:00:00Z',
      last_observed_at: '2025-06-28T00:00:00Z',
      window_count: 1,
      unique_transaction_count: 14,
      supporting_motif_ids: ['MOTIF-BURST-001'],
      supporting_transaction_ids: ['TXN_1001', 'TXN_1002', 'TXN_1003'],
      supporting_ids_truncated: true,
      max_gap_hours_applied: 72,
      episode_grouping_rule_version: 'episode_v1.0',
      limitations: 'Episode merges temporally adjacent burst windows under 72h gap threshold.',
    },
  ],
  rule_statuses: [
    {
      rule_id: 'RULE_BURST_V1',
      rule_version: '1.0.0',
      motif_type: 'BURST_ACTIVITY',
      rule_status: 'POLICY_ALIGNED',
      detection_status: 'DETECTED',
      candidate_count: 1,
      reason: '1 burst activity window exceeded baseline density.',
      limitations: 'Policy-aligned heuristic threshold; not validated on held-out mule outcomes.',
    },
    {
      rule_id: 'RULE_FANIN_V1',
      rule_version: '1.0.0',
      motif_type: 'FAN_IN',
      rule_status: 'EXPERIMENTAL',
      detection_status: 'DETECTED',
      candidate_count: 1,
      reason: '1 fan-in window matched experimental threshold.',
      limitations: 'Experimental rule without out-of-sample precision validation.',
    },
    {
      rule_id: 'RULE_DORMANT_V1',
      rule_version: '1.0.0',
      motif_type: 'DORMANT_TO_ACTIVE',
      rule_status: 'POLICY_ALIGNED',
      detection_status: 'NOT_DETECTED',
      candidate_count: 0,
      reason: 'No post-dormancy reactivation exceeded minimum threshold.',
      limitations: 'Inactivity window subject to extract horizon.',
    },
    {
      rule_id: 'RULE_REPEATED_V1',
      rule_version: '1.0.0',
      motif_type: 'REPEATED_AMOUNT_PATTERN',
      rule_status: 'EXPERIMENTAL',
      detection_status: 'UNSUPPORTED',
      candidate_count: 0,
      reason: 'Required transaction channel enrichment missing in examined batch-4 partition.',
      limitations: 'Cannot evaluate channel-specific repeated amounts where additional enrichment is absent.',
    },
    {
      rule_id: 'RULE_FANOUT_V1',
      rule_version: '1.0.0',
      motif_type: 'FAN_OUT',
      rule_status: 'DISABLED',
      detection_status: 'DISABLED',
      candidate_count: 0,
      reason: 'Disabled in current catalogue configuration.',
      limitations: 'Rule intentionally inactive.',
    },
  ],
  limitations: [
    'transactions_additional enrichment unavailable for batch-4 part_0308 and part_0396.',
  ],
  disclaimer: MOTIF_CLAIM_BOUNDARY_BANNER,
  generated_at: '2026-11-25T16:00:00Z',
};

const mockTimeline: TimelineResponse = {
  account_id: 'ACCT_156301',
  bucket_frequency: 'daily',
  total_buckets: 4,
  earliest_transaction: '2025-06-26',
  latest_transaction: '2025-06-29',
  buckets: [
    {
      date: '2025-06-29',
      credit_amount: 10000,
      debit_amount: 4000,
      credit_count: 2,
      debit_count: 1,
      net_flow: 6000,
      end_of_period_balance: null,
    },
    {
      date: '2025-06-26',
      credit_amount: 5000,
      debit_amount: 2000,
      credit_count: 1,
      debit_count: 1,
      net_flow: 3000,
      end_of_period_balance: null,
    },
    {
      date: '2025-06-28',
      credit_amount: 50000,
      debit_amount: 48000,
      credit_count: 6,
      debit_count: 5,
      net_flow: 2000,
      end_of_period_balance: null,
    },
    {
      date: '2025-06-27',
      credit_amount: 35000,
      debit_amount: 24000,
      credit_count: 8,
      debit_count: 4,
      net_flow: 11000,
      end_of_period_balance: null,
    },
  ],
  candidate_window: null,
};

describe('Phase 1B Temporal Motifs API Client & Helpers', () => {
  it('calls /motifs and /motif-summary endpoints cleanly with AbortSignal', async () => {
    const controller = new AbortController();
    const spy = vi
      .spyOn(api, 'get')
      .mockResolvedValueOnce({ data: mockMotifAnalysis })
      .mockResolvedValueOnce({
        data: {
          account_id: 'ACCT_156301',
          total_motifs: 2,
          total_episodes: 1,
        } as Partial<AccountMotifSummaryResponse>,
      });

    const fullRes = await apiClient.getAccountMotifs('ACCT_156301', controller.signal);
    const summaryRes = await apiClient.getAccountMotifSummary('ACCT_156301', controller.signal);

    expect(fullRes.account_id).toBe('ACCT_156301');
    expect(summaryRes.total_motifs).toBe(2);
    expect(spy).toHaveBeenNthCalledWith(1, '/accounts/ACCT_156301/motifs', {
      signal: controller.signal,
    });
    expect(spy).toHaveBeenNthCalledWith(2, '/accounts/ACCT_156301/motif-summary', {
      signal: controller.signal,
    });
  });

  it('passes bounded pagination, motif_type filter, and deduplicate_transaction_refs query params cleanly', async () => {
    const controller = new AbortController();
    const spy = vi.spyOn(api, 'get').mockResolvedValueOnce({ data: mockMotifAnalysis });

    await apiClient.getAccountMotifs('ACCT_119961', controller.signal, {
      motifs_offset: 25,
      motifs_limit: 25,
      episodes_offset: 0,
      episodes_limit: 25,
      motif_type: 'FAN_OUT',
      deduplicate_transaction_refs: true,
    });

    expect(spy).toHaveBeenCalledWith('/accounts/ACCT_119961/motifs', {
      params: {
        motifs_offset: 25,
        motifs_limit: 25,
        episodes_offset: 0,
        episodes_limit: 25,
        motif_type: 'FAN_OUT',
        deduplicate_transaction_refs: true,
      },
      signal: controller.signal,
    });
  });

  it('formats rule status and detection status badges truthfully without validated/confidence fabrication', () => {
    expect(formatRuleStatusBadge('EXPERIMENTAL').label).toBe('EXPERIMENTAL');
    expect(formatRuleStatusBadge('POLICY_ALIGNED').label).toBe('POLICY ALIGNED');
    expect(formatRuleStatusBadge('INTERNALLY_TESTED').label).toBe('INTERNALLY TESTED');
    expect(formatRuleStatusBadge('DISABLED').label).toBe('DISABLED');

    expect(formatDetectionStatusBadge('UNSUPPORTED').label).toBe('UNSUPPORTED');
    expect(formatDetectionStatusBadge('INSUFFICIENT_HISTORY').label).toBe('INSUFFICIENT HISTORY');
    expect(formatDetectionStatusBadge('NOT_DETECTED').label).toBe('NOT DETECTED');
  });

  it('computes motif summary stats accurately', () => {
    const stats = buildMotifSummaryStats(mockMotifAnalysis);
    expect(stats.totalMotifs).toBe(2);
    expect(stats.totalEpisodes).toBe(1);
    expect(stats.partitionsExaminedCount).toBe(2);
    expect(stats.ruleStatusCounts.POLICY_ALIGNED).toBe(2);
    expect(stats.ruleStatusCounts.EXPERIMENTAL).toBe(2);
    expect(stats.ruleStatusCounts.DISABLED).toBe(1);
    expect(stats.nonDetectedRules.map((r) => r.detection_status)).toEqual([
      'NOT_DETECTED',
      'UNSUPPORTED',
      'DISABLED',
    ]);
  });
});

describe('TemporalMotifsView Rendering, Episodes, Coverage & States', () => {
  it('renders summary, verbatim claim boundary banner, rule badges, non-null metrics, and coverage panel', () => {
    render(React.createElement(TemporalMotifsView, { data: mockMotifAnalysis }));

    // Verbatim claim boundary banner
    expect(screen.getByTestId('motif-claim-boundary-banner')).toHaveTextContent(
      MOTIF_CLAIM_BOUNDARY_BANNER
    );

    // Summary KPIs & coverage badge
    expect(screen.getByTestId('summary-total-motifs')).toHaveTextContent('2');
    expect(screen.getByTestId('summary-total-episodes')).toHaveTextContent('1');
    expect(screen.getByTestId('coverage-status-badge')).toHaveTextContent('PARTIAL');

    // Motif instances preserved & non-null counterparty_count / inflow / outflow rendered conditionally
    const burstCard = screen.getByTestId('motif-card-MOTIF-BURST-001');
    expect(burstCard).toHaveTextContent('TXN_1001');
    expect(burstCard).toHaveTextContent('BOUNDED SAMPLE');
    expect(burstCard).not.toHaveTextContent('Counterparties'); // counterparty_count is null

    const fanInCard = screen.getByTestId('motif-card-MOTIF-FANIN-002');
    expect(fanInCard).toHaveTextContent('Counterparties');
    expect(fanInCard).toHaveTextContent('6');
    expect(fanInCard).not.toHaveTextContent('Window Outflow'); // total_outflow is null

    // Data coverage panel metrics
    const coveragePanel = screen.getByTestId('data-coverage-panel');
    expect(coveragePanel).toHaveTextContent('2 examined');
    expect(coveragePanel).toHaveTextContent('532 -> 519');
    expect(coveragePanel).toHaveTextContent('YES (LEFT-CENSORED)');
    expect(coveragePanel).toHaveTextContent('NOT TRUNCATED');
    expect(coveragePanel).toHaveTextContent('transactions_additional missing for 85/396 partitions');
  });

  it('displays grouped episodes with expandable supporting_motif_ids while keeping motif instances visible', () => {
    render(React.createElement(TemporalMotifsView, { data: mockMotifAnalysis }));

    const episodeCard = screen.getByTestId('episode-card-EP-abc123def456');
    expect(episodeCard).toHaveTextContent('1 windows');
    expect(episodeCard).toHaveTextContent('14 txns');
    expect(episodeCard).toHaveTextContent('2025-06-27T00:00:00Z .. 2025-06-28T00:00:00Z');

    // Expand episode to view supporting_motif_ids & supporting_transaction_ids
    fireEvent.click(screen.getByTestId('toggle-episode-EP-abc123def456'));
    const details = screen.getByTestId('episode-details-EP-abc123def456');
    expect(details).toHaveTextContent('MOTIF-BURST-001');
    expect(details).toHaveTextContent('TXN_1001');

    // Both underlying motif instances remain visible simultaneously
    expect(screen.getByTestId('motif-card-MOTIF-BURST-001')).toBeInTheDocument();
    expect(screen.getByTestId('motif-card-MOTIF-FANIN-002')).toBeInTheDocument();
  });

  it('displays UNSUPPORTED, INSUFFICIENT_HISTORY, and NOT_DETECTED statuses in rule evaluation table', () => {
    render(React.createElement(TemporalMotifsView, { data: mockMotifAnalysis }));

    const unsupportedRow = screen.getByTestId('rule-row-REPEATED_AMOUNT_PATTERN');
    expect(unsupportedRow).toHaveTextContent('UNSUPPORTED');
    expect(unsupportedRow).toHaveTextContent('Required transaction channel enrichment missing');

    const notDetectedRow = screen.getByTestId('rule-row-DORMANT_TO_ACTIVE');
    expect(notDetectedRow).toHaveTextContent('NOT_DETECTED');
  });

  it('handles empty motif and episode results cleanly while keeping rule table and coverage', () => {
    const emptyMotifResponse: MotifResponse = {
      ...mockMotifAnalysis,
      coverage_status: 'COMPLETE',
      total_motifs: 0,
      total_episodes: 0,
      filtered_total_motifs: 0,
      filtered_total_episodes: 0,
      motifs_pagination: {
        offset: 0,
        limit: 25,
        total: 0,
        returned: 0,
        has_more: false,
        next_offset: null,
      },
      episodes_pagination: {
        offset: 0,
        limit: 25,
        total: 0,
        returned: 0,
        has_more: false,
        next_offset: null,
      },
      motifs_by_type: {},
      episodes_by_type: {},
      motifs: [],
      episodes: [],
    };

    render(React.createElement(TemporalMotifsView, { data: emptyMotifResponse }));

    expect(screen.getByTestId('empty-motifs-state')).toHaveTextContent('No Temporal Motif Instances Detected');
    expect(screen.getByTestId('empty-episodes-state')).toBeInTheDocument();
    expect(screen.getByTestId('coverage-status-badge')).toHaveTextContent('COMPLETE');
    expect(screen.getByTestId('rule-status-table-section')).toBeInTheDocument();
  });

  it('triggers onInspectWindow callback with window bounds and supporting_transaction_ids from motif and episode', () => {
    const onInspectWindow = vi.fn();
    render(React.createElement(TemporalMotifsView, { data: mockMotifAnalysis, onInspectWindow }));

    const inspectButtons = screen.getAllByRole('button', { name: /Inspect Window in Timeline/i });
    expect(inspectButtons).toHaveLength(3); // 1 episode + 2 motif instances

    // Click episode inspect button
    fireEvent.click(inspectButtons[0]);
    expect(onInspectWindow).toHaveBeenNthCalledWith(1, {
      sourceType: 'episode',
      sourceId: 'EP-abc123def456',
      motifType: 'BURST_ACTIVITY',
      windowStart: '2025-06-27T00:00:00Z',
      windowEnd: '2025-06-28T00:00:00Z',
      supportingTransactionIds: ['TXN_1001', 'TXN_1002', 'TXN_1003'],
      supportingIdsTruncated: true,
      observationCutoff: '2025-06-30T23:59:59Z',
    });

    // Click second motif inspect button (FAN_IN)
    fireEvent.click(inspectButtons[2]);
    expect(onInspectWindow).toHaveBeenNthCalledWith(2, {
      sourceType: 'motif',
      sourceId: 'MOTIF-FANIN-002',
      motifType: 'FAN_IN',
      windowStart: '2025-06-28T06:00:00Z',
      windowEnd: '2025-06-29T06:00:00Z',
      supportingTransactionIds: ['TXN_2001', 'TXN_2002'],
      supportingIdsTruncated: false,
      observationCutoff: '2025-06-30T23:59:59Z',
    });
  });

  it('renders loading and API error states with retry support', () => {
    const { rerender } = render(React.createElement(TemporalMotifsView, { isLoading: true }));
    expect(screen.getByTestId('motifs-loading')).toHaveTextContent('Evaluating temporal motif rules');

    const onRetry = vi.fn();
    rerender(
      React.createElement(TemporalMotifsView, {
        isLoading: false,
        error: new Error('Backend 503 service unavailable'),
        onRetry,
      })
    );
    expect(screen.getByTestId('motifs-error')).toHaveTextContent('Backend 503 service unavailable');
    fireEvent.click(screen.getByRole('button', { name: /Retry Motif Query/i }));
    expect(onRetry).toHaveBeenCalledTimes(1);
  });
});

describe('TransactionTimeline Motif Highlight Integration', () => {
  it('resolves highlight bucket bounds strictly in chronological order', () => {
    const sortedBuckets = [...mockTimeline.buckets!].sort(
      (a, b) => new Date(a.date).getTime() - new Date(b.date).getTime()
    );
    const bounds = resolveHighlightBucketBounds(
      sortedBuckets,
      '2025-06-27T00:00:00Z',
      '2025-06-28T23:59:59Z'
    );
    expect(bounds).toEqual({ startStr: '2025-06-27', endStr: '2025-06-28' });
  });

  it('renders highlighted motif banner in TransactionTimeline with cutoff, single-txn note, and clear action', () => {
    const focus: TimelineMotifFocus = {
      sourceType: 'motif',
      sourceId: 'MOTIF-BURST-001',
      motifType: 'BURST_ACTIVITY',
      windowStart: '2025-06-27T00:00:00Z',
      windowEnd: '2025-06-28T00:00:00Z',
      supportingTransactionIds: ['TXN_1001', 'TXN_1002'],
      supportingIdsTruncated: false,
      observationCutoff: '2025-06-30T23:59:59Z',
    };
    const onClear = vi.fn();

    render(
      React.createElement(TransactionTimeline, {
        timeline: mockTimeline,
        highlightedMotif: focus,
        onClearHighlightedMotif: onClear,
      })
    );

    const banner = screen.getByTestId('timeline-highlighted-motif-banner');
    expect(banner).toHaveTextContent('MOTIF-BURST-001');
    expect(banner).toHaveTextContent('2025-06-30T23:59:59Z');
    expect(banner).toHaveTextContent('TXN_1001');
    expect(banner).toHaveTextContent('single posted transaction');

    fireEvent.click(screen.getByRole('button', { name: /Clear Highlight/i }));
    expect(onClear).toHaveBeenCalledTimes(1);
  });
});

const mockManifestForDossier: EvidenceManifestResponse = {
  account_id: 'ACCT_156301',
  total_assertions: 1,
  assertions: [
    {
      assertion_id: 'EV-FACT-01',
      account_id: 'ACCT_156301',
      assertion_type: 'OBSERVED_FACT',
      claim_code: 'ACCOUNT_STATUS_FROZEN',
      title: 'Account Ledger Status',
      description: 'Core banking status recorded as frozen at extract cutoff.',
      value: 'frozen',
      observation_window: '2022-10-27 to 2025-06-30',
      source_refs: ['accounts.parquet:account_id=ACCT_156301'],
      transformation_id: 'identity_raw',
      identity_resolution_status: 'VERIFIED_INTERNAL',
      limitations: 'Single-institution core banking extract.',
      created_at: '2025-06-30T00:00:00Z',
      snapshot_id: 'RBIH_NFPC_PHASE2_20250630',
    },
  ],
  observed_facts_count: 1,
  derived_indicators_count: 0,
  model_inferences_count: 0,
  unknowns_count: 0,
  data_gaps_count: 0,
  disclaimer: 'Evidence manifest reflects bounded analytical records.',
};

const mockMotifSummaryForDossier: AccountMotifSummaryResponse = {
  account_id: 'ACCT_156301',
  rule_catalogue_version: 'motif_rules_v1.0',
  episode_grouping_rule_version: 'episode_v1.0',
  observation_cutoff: '2025-06-30T23:59:59Z',
  direction_semantics_verified: true,
  coverage_status: 'PARTIAL',
  partitions_examined_count: 2,
  partitions_examined: ['batch-4/part_0308.parquet', 'batch-4/part_0396.parquet'],
  raw_events_scanned: 532,
  valid_events_retained: 519,
  excluded_events: 13,
  negative_postings_isolated: 2,
  duplicate_ids_removed: 1,
  history_truncated: false,
  observed_span_days: 879,
  earliest_observed_ts: '2023-02-01T10:15:00Z',
  latest_observed_ts: '2025-06-29T18:45:00Z',
  left_censored: true,
  total_motifs: 42,
  total_episodes: 30,
  motifs_by_type: { BURST_ACTIVITY: 30, FAN_IN: 12 },
  episodes_by_type: { BURST_ACTIVITY: 25, FAN_IN: 5 },
  rule_statuses: mockMotifAnalysis.rule_statuses,
  limitations: mockMotifAnalysis.limitations,
  disclaimer: MOTIF_CLAIM_BOUNDARY_BANNER,
  generated_at: '2026-11-25T16:00:00Z',
};

function renderAccountDossierPage(accountId = 'ACCT_156301') {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
    },
  });
  return render(
    React.createElement(
      QueryClientProvider,
      { client: queryClient },
      React.createElement(
        MemoryRouter,
        { initialEntries: [`/accounts/${accountId}`] },
        React.createElement(
          Routes,
          null,
          React.createElement(Route, {
            path: '/accounts/:id',
            element: React.createElement(AccountDossierPage),
          })
        )
      )
    )
  );
}

function setupDossierMountSpies() {
  vi.spyOn(apiClient, 'getAccountDossier').mockResolvedValue(mockDossier);
  vi.spyOn(apiClient, 'getAccountRisk').mockResolvedValue(mockRisk);
  vi.spyOn(apiClient, 'getAccountEvidence').mockResolvedValue(mockEvidence);
  vi.spyOn(apiClient, 'getAccountEvidenceManifest').mockResolvedValue(mockManifestForDossier);
  vi.spyOn(apiClient, 'getAccountObservability').mockResolvedValue({
    account_id: 'ACCT_156301',
    counterparty_resolution: {
      total_distinct_counterparties: 10,
      verified_internal_count: 5,
      verified_internal_share: 50,
      unresolved_account_count: 1,
      unresolved_account_share: 10,
      domestic_external_count: 3,
      domestic_external_share: 30,
      foreign_count: 1,
      foreign_share: 10,
      account_formatted_match_rate: 83.3,
    },
    transaction_weighted_mix: {
      total_transactions_with_counterparty: 100,
      total_volume_with_counterparty: 500000,
      internal_txn_count_share: 50,
      internal_txn_amount_share: 50,
      unresolved_txn_count_share: 10,
      unresolved_txn_amount_share: 10,
      external_txn_count_share: 40,
      external_txn_amount_share: 40,
    },
    field_coverage: {
      pan_available: true,
      aadhaar_available: false,
      mobile_update_date_available: true,
      freeze_history_available: true,
      counterparty_id_null_rate: 0,
      transaction_enrichment_coverage: 0.8,
    },
    temporal_coverage: {
      earliest_observed_txn: '2023-02-01T10:15:00Z',
      latest_observed_txn: '2025-06-29T18:45:00Z',
      observation_span_days: 879,
    },
    evidence_source_reference_rate: 100,
    dataset_snapshot: 'RBIH_NFPC_PHASE2_20250630',
    observability_caveat: 'Single-institution extract.',
  });
  vi.spyOn(apiClient, 'getAccountVerificationActions').mockResolvedValue({
    account_id: 'ACCT_156301',
    total_recommended_actions: 0,
    actions: [],
    disclaimer: 'Advisory verification steps.',
  });
  vi.spyOn(apiClient, 'getAccountSensitivity').mockResolvedValue({
    run_id: 'SENS-01',
    account_id: 'ACCT_156301',
    timestamp: '2026-11-25T16:00:00Z',
    baseline_risk_score: 0.97,
    scenarios: [],
    overall_robustness: 'STRUCTURAL_STABILITY_ONLY',
    ml_model_rescored: false,
    evaluation_scope: 'STRUCTURAL_NETWORK_ONLY',
    stability_scope_note: 'Structural edge masking only; ML model not re-scored.',
    spearman_rank_correlation_est: 0.99,
    top_k_stability_score: 1.0,
    limitations_disclaimer: 'Structural edge masking only; ML model not re-scored.',
  });
  vi.spyOn(apiClient, 'getAccountReplayManifest').mockResolvedValue(null as any);
  vi.spyOn(apiClient, 'getAccountTimeline').mockResolvedValue(mockTimeline);
}

describe('Phase 1C Progressive Loading, Pagination & Deduplicated Refs', () => {
  it('resolves deduplicated episode transaction refs via supporting_motif_ids without data loss', () => {
    const dedupResponse: MotifResponse = {
      ...mockMotifAnalysis,
      transaction_refs_deduplicated: true,
      total_motifs: 15,
      total_episodes: 8,
      filtered_total_motifs: 15,
      filtered_total_episodes: 8,
      motifs_pagination: {
        offset: 0,
        limit: 25,
        total: 15,
        returned: 2,
        has_more: true,
        next_offset: 2,
      },
      episodes_pagination: {
        offset: 0,
        limit: 25,
        total: 8,
        returned: 1,
        has_more: true,
        next_offset: 1,
      },
      episodes: [
        {
          ...mockMotifAnalysis.episodes[0],
          supporting_transaction_ids: [],
        },
      ],
    };

    const motifMap = new Map(dedupResponse.motifs.map((m) => [m.motif_id, m]));
    expect(resolveEpisodeTransactionIds(dedupResponse.episodes[0], motifMap)).toEqual([
      'TXN_1001',
      'TXN_1002',
      'TXN_1003',
    ]);

    const onInspectWindow = vi.fn();
    render(
      React.createElement(TemporalMotifsView, {
        data: dedupResponse,
        onInspectWindow,
      })
    );

    expect(screen.getByText(/ALL \(15 motifs \/ 8 episodes\)/i)).toBeInTheDocument();
    expect(screen.getByTestId('episodes-pagination-status')).toHaveTextContent(
      'Showing 1 of 8 • More available'
    );
    expect(screen.getByTestId('motifs-pagination-status')).toHaveTextContent(
      'Showing 2 of 15 • More available'
    );

    // Expanded episode shows resolved transaction refs even though episode.supporting_transaction_ids is []
    fireEvent.click(screen.getByTestId('toggle-episode-EP-abc123def456'));
    expect(screen.getByTestId('episode-details-EP-abc123def456')).toHaveTextContent('TXN_1001');

    // Inspect window forwards resolved refs
    const inspectButtons = screen.getAllByRole('button', { name: /Inspect Window in Timeline/i });
    fireEvent.click(inspectButtons[0]);
    expect(onInspectWindow).toHaveBeenCalledWith(
      expect.objectContaining({
        sourceId: 'EP-abc123def456',
        supportingTransactionIds: ['TXN_1001', 'TXN_1002', 'TXN_1003'],
      })
    );
  });

  it('handles jump to a motif card located on a later page gracefully without crashing', () => {
    const partialPageResponse: MotifResponse = {
      ...mockMotifAnalysis,
      episodes: [
        {
          ...mockMotifAnalysis.episodes[0],
          supporting_motif_ids: ['MOTIF-LATER-999'],
        },
      ],
    };
    render(React.createElement(TemporalMotifsView, { data: partialPageResponse }));
    fireEvent.click(screen.getByTestId('toggle-episode-EP-abc123def456'));
    fireEvent.click(screen.getByRole('button', { name: /MOTIF-LATER-999/i }));
    expect(screen.getByTestId('motif-jump-notice')).toHaveTextContent('MOTIF-LATER-999');
  });

  it('fetches /motif-summary on mount, defers /motifs until tab activation, accumulates Load More pages, and filters server-side with zero PII', async () => {
    setupDossierMountSpies();
    const summarySpy = vi
      .spyOn(apiClient, 'getAccountMotifSummary')
      .mockResolvedValue(mockMotifSummaryForDossier);

    const page1: MotifResponse = {
      ...mockMotifAnalysis,
      total_motifs: 42,
      total_episodes: 30,
      filtered_total_motifs: 42,
      filtered_total_episodes: 30,
      transaction_refs_deduplicated: true,
      motifs_pagination: {
        offset: 0,
        limit: 25,
        total: 42,
        returned: 2,
        has_more: true,
        next_offset: 25,
      },
      episodes_pagination: {
        offset: 0,
        limit: 25,
        total: 30,
        returned: 1,
        has_more: true,
        next_offset: 25,
      },
    };

    const page2Motifs: MotifResponse = {
      ...page1,
      motifs: [
        {
          ...mockMotifAnalysis.motifs[0],
          motif_id: 'MOTIF-PAGE2-003',
          motif_type: 'BURST_ACTIVITY',
          supporting_transaction_ids: ['TXN_3001'],
        },
      ],
      motifs_pagination: {
        offset: 25,
        limit: 25,
        total: 42,
        returned: 1,
        has_more: false,
        next_offset: null,
      },
    };

    const page2Episodes: MotifResponse = {
      ...page1,
      motifs: [mockMotifAnalysis.motifs[0]],
      episodes: [
        {
          ...mockMotifAnalysis.episodes[0],
          episode_id: 'EP-page2-999',
          supporting_motif_ids: ['MOTIF-BURST-001'],
          supporting_transaction_ids: [],
        },
      ],
      episodes_pagination: {
        offset: 25,
        limit: 25,
        total: 30,
        returned: 1,
        has_more: false,
        next_offset: null,
      },
    };

    const filteredFanIn: MotifResponse = {
      ...mockMotifAnalysis,
      total_motifs: 42,
      total_episodes: 30,
      motif_type_filter: 'FAN_IN',
      filtered_total_motifs: 1,
      filtered_total_episodes: 0,
      motifs: [mockMotifAnalysis.motifs[1]],
      episodes: [],
      motifs_pagination: {
        offset: 0,
        limit: 25,
        total: 1,
        returned: 1,
        has_more: false,
        next_offset: null,
      },
      episodes_pagination: {
        offset: 0,
        limit: 25,
        total: 0,
        returned: 0,
        has_more: false,
        next_offset: null,
      },
      transaction_refs_deduplicated: true,
    };

    const motifsSpy = vi
      .spyOn(apiClient, 'getAccountMotifs')
      .mockResolvedValueOnce(page1)
      .mockResolvedValueOnce(page2Motifs)
      .mockResolvedValueOnce(page2Episodes)
      .mockResolvedValueOnce(filteredFanIn);

    const { container } = renderAccountDossierPage('ACCT_156301');

    // On initial Evidence Ledger tab mount: /motif-summary called once; /motifs NOT called
    await waitFor(() => {
      expect(summarySpy).toHaveBeenCalledTimes(1);
      expect(screen.getByRole('button', { name: /Temporal Motifs/i })).toHaveTextContent('42');
    });
    expect(motifsSpy).not.toHaveBeenCalled();

    // Activate Temporal Motifs tab -> triggers initial bounded /motifs query
    fireEvent.click(screen.getByRole('button', { name: /Temporal Motifs/i }));

    await waitFor(() => {
      expect(motifsSpy).toHaveBeenNthCalledWith(1, 'ACCT_156301', expect.any(AbortSignal), {
        motifs_offset: 0,
        motifs_limit: 25,
        episodes_offset: 0,
        episodes_limit: 25,
        deduplicate_transaction_refs: true,
      });
      expect(screen.getByTestId('motif-card-MOTIF-BURST-001')).toBeInTheDocument();
      expect(screen.getByTestId('load-more-motifs-btn')).toBeInTheDocument();
      expect(screen.getByTestId('load-more-episodes-btn')).toBeInTheDocument();
    });

    // Load More Motifs -> accumulates page 2 without duplicating page 1 or regressing episodes
    fireEvent.click(screen.getByTestId('load-more-motifs-btn'));

    await waitFor(() => {
      expect(motifsSpy).toHaveBeenNthCalledWith(2, 'ACCT_156301', expect.any(AbortSignal), {
        motifs_offset: 25,
        motifs_limit: 25,
        episodes_offset: 0,
        episodes_limit: 1,
        deduplicate_transaction_refs: true,
      });
      expect(screen.getByTestId('motif-card-MOTIF-PAGE2-003')).toBeInTheDocument();
      expect(screen.getAllByTestId('motif-card-MOTIF-BURST-001')).toHaveLength(1);
    });
    expect(screen.getByTestId('load-more-episodes-btn')).toBeInTheDocument();

    // Load More Episodes -> accumulates page 2 episodes independently
    fireEvent.click(screen.getByTestId('load-more-episodes-btn'));

    await waitFor(() => {
      expect(motifsSpy).toHaveBeenNthCalledWith(3, 'ACCT_156301', expect.any(AbortSignal), {
        motifs_offset: 0,
        motifs_limit: 1,
        episodes_offset: 25,
        episodes_limit: 25,
        deduplicate_transaction_refs: true,
      });
      expect(screen.getByTestId('episode-card-EP-page2-999')).toBeInTheDocument();
      expect(screen.getByTestId('episode-card-EP-abc123def456')).toBeInTheDocument();
    });

    // Server-side motif_type filter resets offsets to 0 and sends motif_type='FAN_IN'
    fireEvent.click(screen.getByRole('button', { name: 'FAN_IN' }));

    await waitFor(() => {
      expect(motifsSpy).toHaveBeenNthCalledWith(4, 'ACCT_156301', expect.any(AbortSignal), {
        motifs_offset: 0,
        motifs_limit: 25,
        episodes_offset: 0,
        episodes_limit: 25,
        motif_type: 'FAN_IN',
        deduplicate_transaction_refs: true,
      });
      expect(screen.getByTestId('motif-card-MOTIF-FANIN-002')).toBeInTheDocument();
      expect(screen.queryByTestId('motif-card-MOTIF-BURST-001')).not.toBeInTheDocument();
    });

    // Zero PII / label exposure in TemporalMotifsView DOM
    const motifViewText = container.querySelector('[data-testid="temporal-motifs-view"]')?.textContent || '';
    for (const forbidden of ['masked_name', 'masked_phone', 'masked_address', 'pan_number', 'aadhaar', 'is_mule']) {
      expect(motifViewText).not.toContain(forbidden);
    }
  });
});
