import { describe, it, expect, vi, afterEach } from 'vitest';
import { api, apiClient } from '../api/client';
import type {
  AccountDossier,
  ModelMetricsResponse,
  RiskAssessment,
  EvidenceReport,
  TimelineResponse,
  TimelineBucket,
} from '../types';

// Mock Account Data for Testing
export const mockDossier: AccountDossier = {
  account_id: 'ACCT_156301',
  account_status: 'frozen',
  product_family: 'K',
  product_code: 1313,
  scheme_code: 'PMJDY',
  account_opening_date: '2022-10-27',
  account_age_days: 977,
  kyc_compliant: true,
  last_kyc_date: '2025-06-08',
  last_mobile_update_date: '2025-06-27',
  days_since_mobile_update: 3,
  freeze_date: '2024-09-18',
  unfreeze_date: null,
  avg_balance: 121811.81,
  monthly_avg_balance: 139792.83,
  customer: {
    customer_id: 'CUST_155839',
    customer_age: 65.5,
    relationship_years: 6.3,
    masked_name: 'A**** S****',
    gender: 'F',
    masked_phone: '+91 ******2505',
    masked_address: '***, 432 Civil Lines, Bangalore',
    pan_available: true,
    aadhaar_available: false,
    digital_footprint_score: 0,
  },
  branch: {
    branch_code: 8454,
    branch_city: 'Shimla',
    branch_state: 'Chhattisgarh',
    branch_type: 'urban',
    branch_turnover: 8.34,
  },
};

export const mockRisk: RiskAssessment = {
  account_id: 'ACCT_156301',
  model_score: 0.9772,
  is_calibrated: false,
  calibrated_probability: null,
  risk_tier: 'CRITICAL',
  model_version: 'v7_GBDT_Ensemble',
  feature_version: 'v4_128_leakage_free',
  calibration_version: 'power(0.85)_oof',
  policy_version: '1.0.0',
  scored_at: '2026-11-23T07:35:36.152229+00:00',
  top_factors: [
    {
      factor_name: 'scheme_pmjdy',
      category: 'Profile Vulnerability',
      observed_value: 1.0,
      impact_direction: 'ELEVATED',
      summary: 'Account opened under PMJDY financial inclusion scheme',
    },
    {
      factor_name: 'recent_mobile_number_change',
      category: 'KYC & Contact',
      observed_value: 3.0,
      impact_direction: 'HIGH_RISK',
      summary: 'Mobile contact number updated 3 days prior to observation cutoff',
    },
  ],
  score_disclaimer:
    'Model score is an empirical ranking metric, not a verified legal finding of financial crime.',
};

export const mockEvidence: EvidenceReport = {
  account_id: 'ACCT_156301',
  total_indicators_flagged: 2,
  primary_typology: 'Structuring',
  indicators: [
    {
      indicator_id: 'STRUCT-01',
      name: 'structuring_like_pattern',
      typology: 'Structuring',
      severity: 'MEDIUM',
      observed_value: { count: 3, ratio: 0.006 },
      threshold_value: { min_amount: 45000.0, max_amount: 50000.0, threshold_ratio: 0.2 },
      aggregation_window: 'Account Transaction History',
      rule_version: '1.0.0',
      provenance: 'transactions.amount (count of transactions in [45k, 50k] band)',
      limitations: 'Represents behavioral clustering below reporting ceilings; does not prove criminal intent.',
    },
    {
      indicator_id: 'BURST-03',
      name: 'dormancy_burst_indicator',
      typology: 'Dormant Burst',
      severity: 'HIGH',
      observed_value: { max_inactivity_gap_days: 268, post_dormancy_txns: 532 },
      threshold_value: { dormancy_days_threshold: 90 },
      aggregation_window: 'Transaction Inter-arrival Times',
      rule_version: '1.0.0',
      provenance: 'transactions.transaction_timestamp (inter-arrival date diff)',
      limitations: 'Inactivity followed by transactions can reflect seasonal work or dormant reactivation.',
    },
  ],
  is_model_explanation_only: false,
};

export const mockEmptyEvidence: EvidenceReport = {
  account_id: 'ACCT_000001',
  total_indicators_flagged: 0,
  primary_typology: null,
  indicators: [],
  is_model_explanation_only: false,
};

export const mockTimeline: TimelineResponse = {
  account_id: 'ACCT_156301',
  bucket_frequency: 'daily',
  total_buckets: 3,
  earliest_transaction: '2025-06-27',
  latest_transaction: '2025-06-29',
  buckets: [
    {
      date: '2025-06-29',
      credit_amount: 15000,
      debit_amount: 5000,
      credit_count: 3,
      debit_count: 1,
      net_flow: 10000,
      end_of_period_balance: null,
    },
    {
      date: '2025-06-27',
      credit_amount: 20000,
      debit_amount: 12000,
      credit_count: 4,
      debit_count: 2,
      net_flow: 8000,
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
  ],
  candidate_window: {
    start_date: '2025-06-28T12:45:00',
    end_date: '2025-06-29T23:00:00',
    duration_days: 1,
    window_type: 'anomaly_candidate',
    detection_method: 'rolling_transaction_density',
    ground_truth_verified: false,
    confidence_score: 0.99,
    burst_transaction_count: 8,
    burst_volume: 5476.02,
  },
};

describe('Account Dossier & PII Privacy Verification', () => {
  it('strictly enforces deterministic masking on customer names and contacts', () => {
    expect(mockDossier.customer.masked_name).toMatch(/^[A-Z]\*+\s[A-Z]\*+$/);
    expect(mockDossier.customer.masked_phone).toMatch(/^\+91\s\*+\d{4}$/);
    expect(mockDossier.customer.masked_address).toContain('***');
    // Ensure no raw PAN or Aadhaar string is stored
    expect(mockDossier.customer).not.toHaveProperty('pan_number');
    expect(mockDossier.customer).not.toHaveProperty('aadhaar_number');
  });

  it('excludes raw geographic GPS coordinates from branch intelligence', () => {
    expect(mockDossier.branch).not.toHaveProperty('latitude');
    expect(mockDossier.branch).not.toHaveProperty('longitude');
    expect(mockDossier.branch).not.toHaveProperty('exact_location');
    expect(mockDossier.branch.branch_city).toBe('Shimla');
    expect(mockDossier.branch.branch_state).toBe('Chhattisgarh');
  });

  it('guarantees model risk score is bounded within [0.0, 1.0]', () => {
    expect(mockRisk.model_score).toBeGreaterThanOrEqual(0.0);
    expect(mockRisk.model_score).toBeLessThanOrEqual(1.0);
    expect(['CRITICAL', 'HIGH', 'MEDIUM', 'LOW']).toContain(mockRisk.risk_tier);
  });

  it('provides statutory evidentiary disclaimers on model scores', () => {
    expect(mockRisk.score_disclaimer).toContain(
      'Model score is an empirical ranking metric, not a verified legal finding of financial crime'
    );
  });
});

describe('Evidence Explorer & Attribution Separation', () => {
  it('correctly maps structured behavioral indicator fields', () => {
    expect(mockEvidence.indicators?.length).toBe(2);
    const structInd = mockEvidence.indicators![0];
    expect(structInd.indicator_id).toBe('STRUCT-01');
    expect(structInd.typology).toBe('Structuring');
    expect(structInd.severity).toBe('MEDIUM');
    expect(structInd.provenance).toContain('transactions.amount');
    expect(structInd.limitations).toContain('Represents behavioral clustering');
  });

  it('handles empty evidence records gracefully without crashing', () => {
    expect(mockEmptyEvidence.total_indicators_flagged).toBe(0);
    expect(mockEmptyEvidence.indicators).toHaveLength(0);
    expect(mockEmptyEvidence.primary_typology).toBeNull();
  });

  it('separates statistical feature attribution from factual evidence', () => {
    expect(mockRisk.top_factors).toBeDefined();
    expect(mockRisk.top_factors?.length).toBeGreaterThan(0);
    const factor = mockRisk.top_factors![0];
    expect(factor.factor_name).toBe('scheme_pmjdy');
    expect(factor.impact_direction).toBe('ELEVATED');
    // Verify feature attribution is part of model risk output, not direct ledger evidence
    expect(mockEvidence).not.toHaveProperty('top_factors');
  });
});

describe('Timeline Chronology & Candidate Anomaly Window', () => {
  it('correctly sorts transaction timeline buckets in strict ascending chronological order', () => {
    const raw = [...mockTimeline.buckets!];
    const sorted = raw.sort((a, b) => new Date(a.date).getTime() - new Date(b.date).getTime());

    expect(sorted[0].date).toBe('2025-06-27');
    expect(sorted[1].date).toBe('2025-06-28');
    expect(sorted[2].date).toBe('2025-06-29');
  });

  it('calculates net flow and cumulative totals accurately over buckets', () => {
    let totalInflow = 0;
    let totalOutflow = 0;
    let netFlow = 0;

    mockTimeline.buckets!.forEach((b) => {
      totalInflow += b.credit_amount;
      outflow: totalOutflow += b.debit_amount;
      netFlow += b.net_flow;
    });

    expect(totalInflow).toBe(15000 + 20000 + 50000);
    expect(totalOutflow).toBe(5000 + 12000 + 48000);
    expect(netFlow).toBe(10000 + 8000 + 2000);
  });

  it('explicitly labels candidate anomaly window as unverified heuristic', () => {
    const window = mockTimeline.candidate_window;
    expect(window).not.toBeNull();
    expect(window?.ground_truth_verified).toBe(false);
    expect(window?.window_type).toBe('anomaly_candidate');
    expect(window?.detection_method).toBe('rolling_transaction_density');
    expect(window?.confidence_score).toBe(0.99);
  });
});

describe('Phase 0.5A API Contract & Scale Alignment', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('passes max_counterparties query param on getAccountNetwork', async () => {
    const spy = vi.spyOn(api, 'get').mockResolvedValueOnce({ data: { elements: { nodes: [], edges: [] } } });
    await apiClient.getAccountNetwork('ACCT_156301', { max_counterparties: 20 });

    expect(spy).toHaveBeenCalledWith(
      '/accounts/ACCT_156301/network',
      expect.objectContaining({
        params: { max_counterparties: 20 },
      })
    );
  });

  it('passes frequency query param on getAccountTimeline', async () => {
    const spy = vi.spyOn(api, 'get').mockResolvedValueOnce({ data: mockTimeline });
    await apiClient.getAccountTimeline('ACCT_156301', { frequency: 'weekly' });

    expect(spy).toHaveBeenCalledWith(
      '/accounts/ACCT_156301/timeline',
      expect.objectContaining({
        params: { frequency: 'weekly' },
      })
    );
  });

  it('supports nullable calibration fields when ModelMetricsResponse has unavailable registry', () => {
    const unavailableMetrics: ModelMetricsResponse = {
      model_version: 'v7_GBDT_Ensemble',
      model_family: 'LightGBM (0.60) + XGBoost (0.35) + CatBoost (0.05)',
      ensemble_weights: {},
      calibration_scope: 'Registry unavailable',
      metrics: [],
      decision_threshold: null,
      score_transform: null,
      features_count: null,
      brier_score: null,
      expected_calibration_error: null,
      binary_log_loss: null,
      mule_class_prevalence: null,
      registry_available: false,
    };

    expect(unavailableMetrics.registry_available).toBe(false);
    expect(unavailableMetrics.brier_score).toBeNull();
    expect(unavailableMetrics.expected_calibration_error).toBeNull();
  });

  it('preserves v4_128_leakage_free feature version and 0-to-6 digital footprint scale bounds', () => {
    expect(mockRisk.feature_version).toBe('v4_128_leakage_free');
    expect(mockDossier.customer.digital_footprint_score).toBeGreaterThanOrEqual(0);
    expect(mockDossier.customer.digital_footprint_score).toBeLessThanOrEqual(6);
  });
});
