// @vitest-environment jsdom
import React from 'react';
import { describe, it, expect, afterEach } from 'vitest';
import { render, screen, fireEvent, cleanup } from '@testing-library/react';
import '@testing-library/jest-dom/vitest';
import { EvidenceLedgerView, DEFAULT_VISIBLE_SOURCE_REFS } from '../components/dossier/EvidenceLedgerView';
import type { EvidenceManifestResponse } from '../types';

afterEach(() => {
  cleanup();
});

describe('EvidenceLedgerView progressive source_refs disclosure', () => {
  it('collapses source_refs > 12 per card and toggles cleanly without truncating underlying data', () => {
    const smallRefs = Array.from({ length: 5 }, (_, i) => `transactions:transaction_id=TX_S_${i}`);
    const largeRefs = Array.from({ length: 30 }, (_, i) => `transactions:transaction_id=TX_L_${i}`);

    const manifest: EvidenceManifestResponse = {
      account_id: 'ACCT_TEST_UI',
      total_assertions: 2,
      observed_facts_count: 1,
      derived_indicators_count: 1,
      model_inferences_count: 0,
      unknowns_count: 0,
      data_gaps_count: 0,
      disclaimer: 'Behavioral indicators only.',
      assertions: [
        {
          assertion_id: 'ASSERT-SMALL',
          account_id: 'ACCT_TEST_UI',
          assertion_type: 'OBSERVED_FACT',
          claim_code: 'FACT_SMALL',
          title: 'Small Refs Fact',
          description: 'Has <= 12 refs.',
          value: {},
          observation_window: '2025-01-01 to 2025-06-30',
          source_refs: smallRefs,
          transformation_id: 't1',
          identity_resolution_status: 'VERIFIED_INTERNAL',
          limitations: 'Observation only.',
          created_at: '2026-11-27T00:00:00Z',
          snapshot_id: 'RBIH_NFPC_PHASE2_20250630',
        },
        {
          assertion_id: 'ASSERT-LARGE',
          account_id: 'ACCT_TEST_UI',
          assertion_type: 'DERIVED_INDICATOR',
          claim_code: 'MOTIF_INDICATOR_FAN_OUT_EP_EP-1',
          title: 'Large Refs Episode',
          description: 'Has 30 lossless refs.',
          value: { episode_id: 'EP-1', total_supporting_transaction_count: 30 },
          observation_window: '2025-05-01 to 2025-05-02',
          source_refs: largeRefs,
          transformation_id: 'MOTIF_FAN_OUT:1.0.0',
          identity_resolution_status: 'NOT_APPLICABLE',
          limitations: 'Derived behavioral indicator, not proof of crime.',
          created_at: '2026-11-27T00:00:00Z',
          snapshot_id: 'RBIH_NFPC_PHASE2_20250630',
        },
      ],
    };

    render(React.createElement(EvidenceLedgerView, { manifest }));

    expect(DEFAULT_VISIBLE_SOURCE_REFS).toBe(12);
    // Small card shows all 5 refs
    expect(screen.getByText('transactions:transaction_id=TX_S_4')).toBeInTheDocument();
    // Large card initially shows first 12 (0..11) and hides 12..29
    expect(screen.getByText('transactions:transaction_id=TX_L_11')).toBeInTheDocument();
    expect(screen.queryByText('transactions:transaction_id=TX_L_12')).not.toBeInTheDocument();

    const expandBtn = screen.getByRole('button', { name: 'Show all 30 source references' });
    fireEvent.click(expandBtn);

    expect(screen.getByText('transactions:transaction_id=TX_L_29')).toBeInTheDocument();
    const collapseBtn = screen.getByRole('button', { name: 'Show fewer' });
    fireEvent.click(collapseBtn);

    expect(screen.queryByText('transactions:transaction_id=TX_L_12')).not.toBeInTheDocument();
  });
});
