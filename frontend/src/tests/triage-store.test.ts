import { describe, it, expect, beforeEach } from 'vitest';
import { useTriageStore } from '../stores/triage-store';

describe('Triage Zustand Store', () => {
  beforeEach(() => {
    useTriageStore.getState().resetFilters();
  });

  it('initializes with default filter states', () => {
    const state = useTriageStore.getState();
    expect(state.search).toBe('');
    expect(state.riskTier).toBe('ALL');
    expect(state.page).toBe(1);
    expect(state.pageSize).toBe(25);
  });

  it('updates search and resets page to 1', () => {
    useTriageStore.getState().setPage(5);
    expect(useTriageStore.getState().page).toBe(5);

    useTriageStore.getState().setSearch('ACCT_156');
    expect(useTriageStore.getState().search).toBe('ACCT_156');
    expect(useTriageStore.getState().page).toBe(1);
  });

  it('updates risk tier and resets page to 1', () => {
    useTriageStore.getState().setPage(3);
    useTriageStore.getState().setRiskTier('CRITICAL');
    expect(useTriageStore.getState().riskTier).toBe('CRITICAL');
    expect(useTriageStore.getState().page).toBe(1);
  });

  it('resets filters cleanly', () => {
    useTriageStore.getState().setSearch('ACCT_999');
    useTriageStore.getState().setRiskTier('HIGH');
    useTriageStore.getState().setPage(4);

    useTriageStore.getState().resetFilters();
    const state = useTriageStore.getState();
    expect(state.search).toBe('');
    expect(state.riskTier).toBe('ALL');
    expect(state.page).toBe(1);
  });

  it('manages recent accounts queue bounded to 5 items', () => {
    const store = useTriageStore.getState();
    store.addRecentAccount('ACCT_001');
    store.addRecentAccount('ACCT_002');
    store.addRecentAccount('ACCT_003');
    store.addRecentAccount('ACCT_004');
    store.addRecentAccount('ACCT_005');
    store.addRecentAccount('ACCT_006');

    const recent = useTriageStore.getState().recentAccounts;
    expect(recent.length).toBe(5);
    expect(recent[0]).toBe('ACCT_006');
    expect(recent).not.toContain('ACCT_001');
  });
});
