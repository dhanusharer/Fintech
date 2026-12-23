import { describe, it, expect } from 'vitest';
import { buildEvidenceCSVString } from '../utils/exportCsv';
import type { AccountDossier, RiskAssessment, EvidenceAssertion } from '../types';

describe('Export Utilities & PII Preservation', () => {
  const mockDossier: AccountDossier = {
    account_id: 'ACCT_156301',
    account_status: 'ACTIVE',
    product_family: 'SAVINGS',
    product_code: 1313,
    scheme_code: 'PMJDY',
    account_opening_date: '2022-10-27',
    account_age_days: 977,
    kyc_compliant: true,
    last_kyc_date: '2024-01-15',
    last_mobile_update_date: '2024-05-10',
    days_since_mobile_update: 51,
    freeze_date: null,
    unfreeze_date: null,
    avg_balance: 1420.5,
    monthly_avg_balance: 1850.0,
    customer: {
      customer_id: 'CUST_882194',
      masked_name: 'A*** B***',
      masked_phone: '+91 ******1234',
      masked_address: 'Flat ***, Sector ***, City',
      customer_age: 26,
      relationship_years: 2.5,
      pan_available: true,
      aadhaar_available: true,
      digital_footprint_score: 0.72,
    },
    branch: {
      branch_code: 4102,
      branch_city: 'New Delhi',
      branch_state: 'Delhi',
      branch_type: 'METRO',
      branch_turnover: 125000000,
    },
  };

  const mockRisk: RiskAssessment = {
    account_id: 'ACCT_156301',
    model_score: 0.9653,
    is_calibrated: false,
    calibrated_probability: 0.9653,
    risk_tier: 'CRITICAL',
    model_version: 'v7_GBDT_Ensemble',
    feature_version: 'v4_128_leakage_free',
    calibration_version: 'power_0.85',
    policy_version: '1.0.0',
    scored_at: '2026-11-24T00:00:00Z',
    top_factors: [],
    score_disclaimer: 'Investigative score only',
  };

  const mockAssertions: EvidenceAssertion[] = [
    {
      assertion_id: 'ASSERT-ACCT_156301-01',
      account_id: 'ACCT_156301',
      assertion_type: 'OBSERVED_FACT',
      claim_code: 'FACT_ACCOUNT_OPENING_SCHEME',
      title: 'Account Opening Date & Scheme Classification',
      description: 'Account opened under PMJDY scheme.',
      value: { scheme_code: 'PMJDY', opening_date: '2022-10-27' },
      unit: 'calendar_date',
      observation_window: '2022-10-27 to 2025-06-30',
      source_refs: ['accounts.parquet:account_id=ACCT_156301'],
      transformation_id: 'core_banking_v1',
      identity_resolution_status: 'VERIFIED_INTERNAL',
      limitations: 'Scheme tier does not imply illicit purpose by itself.',
      created_at: '2026-11-24T07:20:00Z',
      snapshot_id: 'RBIH_NFPC_PHASE2_20250630',
    },
  ];

  it('generates CSV string with masked identity fields and does not leak unmasked PII', () => {
    const csv = buildEvidenceCSVString(mockDossier, mockRisk, mockAssertions);

    expect(csv).toContain('A*** B***');
    expect(csv).toContain('ACCT_156301');
    expect(csv).toContain('FACT_ACCOUNT_OPENING_SCHEME');
    expect(csv).toContain('0.9653');
    expect(csv).toContain('CRITICAL');
    expect(csv).not.toContain('AadhaarNumber');
    expect(csv).not.toContain('PANNumber');
  });

  it('neutralizes CSV formula injection on values starting with =, +, -, @', () => {
    const maliciousAssertions: EvidenceAssertion[] = [
      {
        assertion_id: 'ASSERT-MALICIOUS-01',
        account_id: 'ACCT_156301',
        assertion_type: 'OBSERVED_FACT',
        claim_code: '=cmd|"/c calc"!A0',
        title: '+2+5+cmd',
        description: '-@SUM(1+1)*cmd',
        value: '@malicious_payload',
        unit: 'count',
        observation_window: '2022-10-27 to 2025-06-30',
        source_refs: ['=injection_ref'],
        transformation_id: 'v1',
        identity_resolution_status: 'VERIFIED_INTERNAL',
        limitations: 'none',
        created_at: '2026-11-24T07:20:00Z',
        snapshot_id: 'RBIH_NFPC_PHASE2_20250630',
      },
    ];

    const csv = buildEvidenceCSVString(mockDossier, mockRisk, maliciousAssertions);

    // Confirms formula-triggering characters are neutralized with leading quote
    expect(csv).toContain("\"'=cmd|\"\"/c calc\"\"!A0\"");
    expect(csv).toContain("\"'+2+5+cmd\"");
    expect(csv).toContain("\"'-@SUM(1+1)*cmd\"");
    expect(csv).toContain("\"'@malicious_payload\"");
  });
});
