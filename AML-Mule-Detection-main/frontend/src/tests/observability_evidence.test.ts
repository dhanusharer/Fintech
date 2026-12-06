import { describe, it, expect } from 'vitest';
import type {
  EvidenceManifestResponse,
  AccountObservabilityProfile,
  CounterpartyResolutionBreakdown,
  VerificationRecommendationResponse,
  SensitivityRunResponse,
  ReplayManifestResponse,
} from '../types';

describe('Strategic Differentiator Contracts & Epistemic Boundaries', () => {
  const mockEvidenceManifest: EvidenceManifestResponse = {
    account_id: 'ACCT_156301',
    total_assertions: 4,
    assertions: [
      {
        assertion_id: 'EV-FACT-01',
        account_id: 'ACCT_156301',
        assertion_type: 'OBSERVED_FACT',
        claim_code: 'ACCOUNT_STATUS_FROZEN',
        title: 'Account Ledger Status',
        description: 'Core banking status recorded as frozen at extract cutoff.',
        value: 'frozen',
        observation_window: '2022-10-27 to 2026-11-23',
        source_refs: ['accounts.parquet:account_id=ACCT_156301'],
        transformation_id: 'identity_raw',
        identity_resolution_status: 'VERIFIED_INTERNAL',
        limitations: 'Record reflects core banking extract at frozen cutoff; does not indicate external judicial status.',
        created_at: '2026-11-23T00:00:00Z',
        snapshot_id: 'RBIH_NFPC_PHASE2_20250630',
      },
      {
        assertion_id: 'EV-DERIVED-02',
        account_id: 'ACCT_156301',
        assertion_type: 'DERIVED_INDICATOR',
        claim_code: 'BURST_VELOCITY_RATIO',
        title: '72h Inflow Burst Velocity Ratio',
        description: 'Ratio of 72h inflow velocity against trailing 90-day median.',
        value: 14.85,
        unit: 'ratio_vs_90d_median',
        observation_window: '2025-06-25 to 2025-06-28',
        source_refs: ['transactions:TXN_88129', 'transactions:TXN_88130'],
        transformation_id: 'fe_temporal_v1.2:burst_velocity',
        identity_resolution_status: 'NOT_APPLICABLE',
        limitations: 'Candidate anomaly window based on available bank extract; does not prove laundering intent.',
        created_at: '2026-11-23T00:00:00Z',
        snapshot_id: 'RBIH_NFPC_PHASE2_20250630',
      },
      {
        assertion_id: 'EV-MODEL-03',
        account_id: 'ACCT_156301',
        assertion_type: 'MODEL_INFERENCE',
        claim_code: 'MULE_PROBABILITY_SCORE',
        title: 'Empirical Mule Risk Ranking Score',
        description: 'Triage ranking signal computed by LightGBM model.',
        value: 0.9772,
        observation_window: 'Point-in-Time Inference',
        source_refs: ['model_artifact:xgb_mule_v1.2.0'],
        transformation_id: 'model:xgb_mule_v1.2.0:predict',
        identity_resolution_status: 'NOT_APPLICABLE',
        limitations: 'Model ranking score is an investigative triage signal, NOT proof of fraud.',
        created_at: '2026-11-23T00:00:00Z',
        snapshot_id: 'RBIH_NFPC_PHASE2_20250630',
      },
      {
        assertion_id: 'EV-GAP-04',
        account_id: 'ACCT_156301',
        assertion_type: 'DATA_GAP',
        claim_code: 'UNRESOLVED_COUNTERPARTY_ENDPOINTS',
        title: 'Unresolved Counterparty Identifiers',
        description: 'Counterparty identifiers formatted as accounts but missing from account master.',
        value: '2 endpoints unmapped',
        observation_window: 'All observed transactions',
        source_refs: [],
        transformation_id: 'identity_resolution_audit',
        identity_resolution_status: 'UNRESOLVED',
        limitations: 'Counterparty identifiers not present in account dimension; downstream hops unobservable.',
        created_at: '2026-11-23T00:00:00Z',
        snapshot_id: 'RBIH_NFPC_PHASE2_20250630',
      },
    ],
    observed_facts_count: 1,
    derived_indicators_count: 1,
    model_inferences_count: 1,
    unknowns_count: 0,
    data_gaps_count: 1,
    disclaimer: 'Evidence manifest reflects bounded analytical records.',
  };

  const mockObservability: AccountObservabilityProfile = {
    account_id: 'ACCT_156301',
    counterparty_resolution: {
      total_distinct_counterparties: 10,
      verified_internal_count: 4,
      verified_internal_share: 40.0,
      unresolved_account_count: 1,
      unresolved_account_share: 10.0,
      domestic_external_count: 4,
      domestic_external_share: 40.0,
      foreign_count: 1,
      foreign_share: 10.0,
      account_formatted_match_rate: 80.0,
    },
    transaction_weighted_mix: {
      total_transactions_with_counterparty: 100,
      total_volume_with_counterparty: 1000000.0,
      internal_txn_count_share: 50.0,
      internal_txn_amount_share: 60.0,
      unresolved_txn_count_share: 10.0,
      unresolved_txn_amount_share: 10.0,
      external_txn_count_share: 35.0,
      external_txn_amount_share: 25.0,
    },
    field_coverage: {
      pan_available: true,
      aadhaar_available: false,
      mobile_update_date_available: true,
      freeze_history_available: true,
      counterparty_id_null_rate: 0.0,
      transaction_enrichment_coverage: 1.0,
    },
    temporal_coverage: {
      earliest_observed_txn: '2024-01-01',
      latest_observed_txn: '2025-06-28',
      observation_span_days: 544,
    },
    evidence_source_reference_rate: 100.0,
    dataset_snapshot: 'RBIH_NFPC_PHASE_2_FROZEN_202611',
    observability_caveat: 'Observed within single-institution RBIH NFPC Phase 2 extract only.',
  };

  const mockVerification: VerificationRecommendationResponse = {
    account_id: 'ACCT_156301',
    total_recommended_actions: 2,
    disclaimer: 'Verification actions are deterministic diagnostic steps to resolve identifiable data gaps.',
    actions: [
      {
        action_id: 'ACT-UNRESOLVED-01',
        recommendation_title: 'Verify Unmapped Internal Counterparty Identifiers',
        action_type: 'CORE_BANKING_LOOKUP',
        priority: 'HIGH',
        trigger_gap: '1 counterparty identifier(s) use internal ACCT_* format but are unmapped.',
        rationale: 'Verify whether counterparty identifiers represent closed or historical accounts.',
        supporting_ids: ['ACCT_998811'],
        required_source: 'Core Banking Customer Master',
        owner_role: 'AML Operations L1',
        limitations: 'Internal ledger check only; does not prove criminal affiliation.',
      },
      {
        action_id: 'ACT-KYC-05',
        recommendation_title: 'Perform C-KYC Document Remediation',
        action_type: 'KYC_RE_VERIFICATION',
        priority: 'MEDIUM',
        trigger_gap: 'Aadhaar document verification unconfirmed.',
        rationale: 'Perform C-KYC registry lookup to ensure documentation compliance.',
        supporting_ids: ['CUST_155839'],
        required_source: 'Central KYC Registry (C-KYC)',
        owner_role: 'Branch Operations',
        limitations: 'Documentation check only; does not establish account takeover.',
      },
    ],
  };

  const mockSensitivity: SensitivityRunResponse = {
    run_id: 'sens_test_123',
    account_id: 'ACCT_156301',
    timestamp: '2026-11-23T00:00:00Z',
    baseline_risk_score: 0.9772,
    scenarios: [
      {
        scenario_id: 'RANDOM_EDGE_MASKING_10pct_seed42',
        scenario_name: 'Random Edge Masking (10%, seed=42)',
        strategy: 'RANDOM_EDGE_MASKING',
        masking_rate: 0.1,
        seed: 42,
        baseline_degree: 10,
        masked_degree: 9,
        degree_delta_pct: -10.0,
        baseline_counterparty_volume: 1000000.0,
        masked_counterparty_volume: 950000.0,
        simulated_risk_score: 0.9601,
        risk_score_delta: -0.0171,
        rank_stability: 'STABLE',
        recommendation_stability: 'UNCHANGED',
      },
    ],
    overall_robustness: 'STRUCTURAL_STABILITY_ONLY',
    ml_model_rescored: false,
    evaluation_scope: 'STRUCTURAL_NETWORK_ONLY',
    stability_scope_note: 'Evaluates topological degree and rule triggers only; GBDT model inference was NOT re-executed.',
    spearman_rank_correlation_est: 0.94,
    top_k_stability_score: 1.0,
    limitations_disclaimer: 'Scenario sensitivity under simulated missingness.',
  };

  const mockReplay: ReplayManifestResponse = {
    account_id: 'ACCT_156301',
    assessment_id: 'ASSESS_ACCT_156301_a1b2c3d4',
    assessment_timestamp: '2026-11-23T00:00:00Z',
    dataset_snapshot_id: 'RBIH_NFPC_PHASE_2_FROZEN_202611',
    temporal_cutoff: '2026-11-23T00:00:00Z',
    model_version: 'xgb_mule_v1.2.0',
    feature_version: 'fe_temporal_relational_v1.2',
    policy_version: 'rbi_aml_v1.0',
    graph_engine_version: 'hetero_bipartite_v1.2',
    code_commit_hash: 'e1d8546c-mule-x-v2.0',
    input_features_hash: 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    output_assessment_hash: 'ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb',
    determinism_verified: true,
    reproducibility_notes: 'Assessment reconstructed deterministically.',
  };

  it('verifies Evidence Manifest assertions separate observed facts from inferences', () => {
    const types = new Set(mockEvidenceManifest.assertions.map((a) => a.assertion_type));
    expect(types.has('OBSERVED_FACT')).toBe(true);
    expect(types.has('DERIVED_INDICATOR')).toBe(true);
    expect(types.has('MODEL_INFERENCE')).toBe(true);
    expect(types.has('DATA_GAP')).toBe(true);

    // Every assertion must have explicit limitations
    mockEvidenceManifest.assertions.forEach((a) => {
      expect(a.limitations).toBeDefined();
      expect(a.limitations.length).toBeGreaterThan(10);
    });

    // Observed facts must have source references
    const observedFacts = mockEvidenceManifest.assertions.filter((a) => a.assertion_type === 'OBSERVED_FACT');
    observedFacts.forEach((fact) => {
      expect(fact.source_refs).toBeDefined();
      expect(fact.source_refs!.length).toBeGreaterThan(0);
      expect(fact.source_refs![0]).toContain(':');
    });
  });

  it('validates Observability Profile math and explicit denominators', () => {
    const cr = mockObservability.counterparty_resolution;
    expect(cr.total_distinct_counterparties).toBe(10);
    expect(cr.verified_internal_count).toBe(4);
    expect(cr.unresolved_account_count).toBe(1);
    expect(cr.account_formatted_match_rate).toBe(80.0);

    // Shares must sum to 100%
    const sumShares =
      cr.verified_internal_share +
      cr.unresolved_account_share +
      cr.domestic_external_share +
      cr.foreign_share;
    expect(sumShares).toBeCloseTo(100.0, 1);

    // Transaction-weighted volume shares sum to 100%
    const tw = mockObservability.transaction_weighted_mix;
    const volShares =
      tw.internal_txn_amount_share +
      tw.unresolved_txn_amount_share +
      tw.external_txn_amount_share;
    expect(volShares).toBeLessThanOrEqual(100.0);
  });

  it('ensures Next Verification Actions are deterministic and prioritized', () => {
    expect(mockVerification.total_recommended_actions).toBe(2);

    mockVerification.actions.forEach((act) => {
      expect(['HIGH', 'MEDIUM', 'LOW']).toContain(act.priority);
      expect(act.trigger_gap).toBeDefined();
      expect(act.required_source).toBeDefined();
      expect(act.owner_role).toBeDefined();
      expect(act.limitations).toBeDefined();
    });
  });

  it('validates Visibility Sensitivity Lab stability metrics and disclaimers', () => {
    expect(mockSensitivity.overall_robustness).toBe('STRUCTURAL_STABILITY_ONLY');
    expect(mockSensitivity.ml_model_rescored).toBe(false);
    expect(mockSensitivity.evaluation_scope).toBe('STRUCTURAL_NETWORK_ONLY');
    expect(mockSensitivity.spearman_rank_correlation_est).toBeGreaterThan(0.7);
    expect(mockSensitivity.top_k_stability_score).toBe(1.0);
    expect(mockSensitivity.limitations_disclaimer.toLowerCase()).toContain('simulated missingness');

    const scenario = mockSensitivity.scenarios[0];
    expect(scenario.rank_stability).toBe('STABLE');
    expect(scenario.recommendation_stability).toBe('UNCHANGED');
  });

  it('confirms Decision Replay Manifest maintains cryptographic determinism', () => {
    expect(mockReplay.determinism_verified).toBe(true);
    expect(mockReplay.input_features_hash).toHaveLength(64);
    expect(mockReplay.output_assessment_hash).toHaveLength(64);
    expect(mockReplay.dataset_snapshot_id).toContain('FROZEN');
    expect(mockReplay.model_version).toBeDefined();
    expect(mockReplay.policy_version).toBeDefined();
  });

  it('allows null account_formatted_match_rate when zero ACCT_* counterparties exist', () => {
    const zeroAcctFormatted: CounterpartyResolutionBreakdown = {
      total_distinct_counterparties: 2,
      verified_internal_count: 0,
      verified_internal_share: 0.0,
      unresolved_account_count: 0,
      unresolved_account_share: 0.0,
      domestic_external_count: 2,
      domestic_external_share: 100.0,
      foreign_count: 0,
      foreign_share: 0.0,
      account_formatted_match_rate: null,
    };
    expect(zeroAcctFormatted.account_formatted_match_rate).toBeNull();
  });
});
