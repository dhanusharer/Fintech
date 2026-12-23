import React, { useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  AlertCircle,
  ArrowLeft,
  ArrowLeftRight,
  Briefcase,
  Building2,
  CheckCircle2,
  Clock,
  FileCheck2,
  GitBranch,
  Lock,
  Network,
  ShieldAlert,
  User,
} from 'lucide-react';
import { operationsApi } from '../services/operationsApi';
import { useAuthStore } from '../stores/auth-store';
import { useWorkspaceStore } from '../stores/workspace-store';
import {
  formatINR,
  formatObservedTimestamp,
  getStatusBadgeClasses,
  mapTierToOperationalStatus,
  maskAccountReference,
  sanitizeOperationalText,
} from '../utils/confidentiality';
import { PanelSkeleton } from '../components/common/ErrorBoundary';

export const AccountDossierViewPage: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const { user } = useAuthStore();
  const { setActiveAccountId, pushToast } = useWorkspaceStore();
  const accountId = id || 'ACCT_097111';

  const [caseNote, setCaseNote] = useState('');
  const [priorityChoice, setPriorityChoice] = useState('P1_IMMEDIATE');

  useEffect(() => {
    setActiveAccountId(accountId);
  }, [accountId, setActiveAccountId]);

  const { data: dossier, isLoading: loadingDossier, error: dossierError } = useQuery({
    queryKey: ['dossier', accountId],
    queryFn: ({ signal }) => operationsApi.getAccountDossier(accountId, signal),
    enabled: Boolean(accountId),
  });

  const { data: evidence } = useQuery({
    queryKey: ['account-evidence', accountId],
    queryFn: ({ signal }) => operationsApi.getAccountEvidence(accountId, signal),
    enabled: Boolean(accountId),
  });

  const { data: manifest } = useQuery({
    queryKey: ['account-evidence-manifest', accountId],
    queryFn: ({ signal }) => operationsApi.getAccountEvidenceManifest(accountId, signal),
    enabled: Boolean(accountId && dossier),
  });

  const { data: observability } = useQuery({
    queryKey: ['account-observability', accountId],
    queryFn: ({ signal }) => operationsApi.getAccountObservability(accountId, signal),
    enabled: Boolean(accountId),
  });

  const { data: entities } = useQuery({
    queryKey: ['account-context-entities', accountId],
    queryFn: ({ signal }) => operationsApi.getAccountContextEntities(accountId, signal),
    enabled: Boolean(accountId),
  });

  const { data: entityRes } = useQuery({
    queryKey: ['account-entity-resolution', accountId],
    queryFn: ({ signal }) => operationsApi.getAccountEntityResolution(accountId, 16, signal),
    enabled: Boolean(accountId),
  });

  const { data: verifActions } = useQuery({
    queryKey: ['account-verif-actions', accountId],
    queryFn: ({ signal }) => operationsApi.getAccountVerificationActions(accountId, signal),
    enabled: Boolean(accountId),
  });

  const { data: motifSummary } = useQuery({
    queryKey: ['account-motif-summary', accountId],
    queryFn: ({ signal }) => operationsApi.getAccountMotifSummary(accountId, signal, { max_events: 5000 }),
    enabled: Boolean(accountId && dossier),
  });

  const { data: flowSummary } = useQuery({
    queryKey: ['account-flow-summary', accountId],
    queryFn: ({ signal }) =>
      operationsApi.getAccountMoneyFlows(accountId, { direction: 'both', max_hops: 2, window_hours: 72, min_amount: 0 }, signal),
    enabled: Boolean(accountId),
  });

  const { data: existingCases } = useQuery({
    queryKey: ['account-existing-cases', accountId],
    queryFn: () => operationsApi.listCases({ account_id: accountId, page: 1, page_size: 5 }),
    enabled: Boolean(user && accountId),
  });

  const openCaseMutation = useMutation({
    mutationFn: () =>
      operationsApi.createCase({
        account_id: accountId,
        priority_tier: priorityChoice,
        summary: `Formal investigation initiated for ${accountId} based on behavioral indicators and transaction evidence.`,
        initial_note:
          caseNote.trim() ||
          `Opened from Account Dossier for evidence review (${evidence?.primary_typology || 'Observed network & flow patterns'}).`,
      }),
    onSuccess: (created) => {
      qc.invalidateQueries({ queryKey: ['account-existing-cases', accountId] });
      qc.invalidateQueries({ queryKey: ['cases-list'] });
      qc.invalidateQueries({ queryKey: ['operations-overview'] });
      pushToast({
        tone: 'success',
        title: 'Investigation case opened',
        detail: `Persistent case ${created.case_id} created with full audit trail.`,
      });
      navigate(`/cases/${created.case_id}`);
    },
    onError: (err: any) => {
      pushToast({
        tone: 'error',
        title: 'Unable to open case',
        detail: err?.response?.data?.detail || 'Sign in with an investigator or supervisor account first.',
      });
    },
  });

  if (loadingDossier) {
    return (
      <div className="w-full space-y-4">
        <PanelSkeleton rows={3} />
        <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
          <PanelSkeleton rows={5} />
          <PanelSkeleton rows={5} className="xl:col-span-2" />
        </div>
      </div>
    );
  }

  if (dossierError || !dossier) {
    return (
      <div className="mulex-card p-8 bg-white text-center space-y-3">
        <AlertCircle className="w-7 h-7 text-[#ff3d00] mx-auto" />
        <h2 className="text-[18px] heading-tight">Account {accountId} not found in serving index</h2>
        <p className="text-[13px] text-[#60646c]">Verify the account identifier or select an account from the review queue.</p>
        <Link to="/accounts" className="mulex-btn-primary h-9 px-4 text-[13px]">
          Return to Mule Accounts Queue
        </Link>
      </div>
    );
  }

  const activeCase = existingCases?.items?.[0] || null;
  const operationalStatus = mapTierToOperationalStatus(
    entities?.operational_status === 'Investigation required' ? 'CRITICAL' : 'HIGH',
    activeCase?.case_status,
    activeCase?.disposition
  );
  const displayStatus = activeCase
    ? operationalStatus
    : entities?.operational_status || 'Flagged for review';

  // Strictly filter assertions to factual/observed/derived evidence & data gaps only
  const factualAssertions = (manifest?.assertions || []).filter(
    (a) => a.assertion_type !== 'MODEL_INFERENCE'
  );

  return (
    <div className="w-full space-y-4">
      {/* Top Dossier Header */}
      <div className="mulex-card p-5 bg-white space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <Link
              to="/accounts"
              className="p-2 rounded-[9px] bg-[#f3f3f7] border border-[#e3e6ed] text-[#60646c] hover:text-[#15191e]"
              title="Back to Mule Accounts"
            >
              <ArrowLeft className="w-4 h-4" />
            </Link>
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="mono-id text-[22px] font-bold text-[#15191e]">{dossier.account_id}</h1>
                <span className="font-mono text-[11px] text-[#6f737b]">
                  ({maskAccountReference(dossier.account_id)})
                </span>
                <span
                  className={`inline-flex items-center px-2.5 py-0.5 rounded-[7px] text-[12px] font-medium ${getStatusBadgeClasses(
                    displayStatus
                  )}`}
                >
                  {displayStatus}
                </span>
                <span className="px-2 py-0.5 rounded-[7px] bg-[#f3f3f7] border border-[#e3e6ed] font-mono text-[10.5px] text-[#60646c]">
                  {activeCase && activeCase.case_status === 'CLOSED'
                    ? 'Investigator-confirmed finding'
                    : 'Model-generated suspicion'}
                </span>
              </div>
              <p className="text-[13px] text-[#60646c] mt-1">
                Branch {dossier.branch.branch_code} ({dossier.branch.branch_city || '—'}, {dossier.branch.branch_state || '—'}) •
                Product Family <span className="font-mono text-[#15191e]">{dossier.product_family}</span> • Scheme{' '}
                <span className="font-mono text-[#15191e]">{dossier.scheme_code || 'STANDARD'}</span> • Account Status:{' '}
                <span className="capitalize font-medium text-[#15191e]">{dossier.account_status}</span>
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Link to={`/graph/${accountId}`} className="mulex-btn-primary h-9 px-3.5 text-[12.5px]">
              <Network className="w-4 h-4" />
              <span>Network Graph</span>
            </Link>
            <Link to={`/money-flow/${accountId}`} className="mulex-btn-secondary h-9 px-3.5 text-[12.5px]">
              <GitBranch className="w-4 h-4 text-[#ff3d00]" />
              <span>Money Flow</span>
            </Link>
            <Link to={`/timeline/${accountId}`} className="mulex-btn-secondary h-9 px-3.5 text-[12.5px]">
              <Clock className="w-4 h-4" />
              <span>Evidence Timeline</span>
            </Link>
            <Link to={`/transactions?account_id=${accountId}`} className="mulex-btn-secondary h-9 px-3.5 text-[12.5px]">
              <ArrowLeftRight className="w-4 h-4" />
              <span>Transactions</span>
            </Link>
          </div>
        </div>

        {/* Distinction Banner */}
        <div className="p-3 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed] flex items-start gap-2.5 text-[12.5px] text-[#60646c]">
          <ShieldAlert className="w-4 h-4 text-[#ff3d00] flex-shrink-0 mt-0.5" />
          <div>
            <strong className="text-[#15191e] font-medium">Evidence-first decision support:</strong> Deterministic
            transaction patterns and network links below explain why this account was surfaced for review. No unverified
            automated signal constitutes a confirmed mule finding until approved by an investigator.
          </div>
        </div>
      </div>

      {/* Main 3-Column Investigation Grid */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {/* LEFT COLUMN (4 cols): Account Profile, Customer KYC & Behavioral Summary */}
        <div className="xl:col-span-4 space-y-4">
          {/* Account & Customer Profile */}
          <section className="mulex-card p-5 bg-white space-y-3.5">
            <div className="flex items-center justify-between">
              <h2 className="text-[15.5px] heading-tight flex items-center gap-2">
                <User className="w-4 h-4 text-[#ff3d00]" />
                <span>Account & Customer Profile</span>
              </h2>
              <span className="font-mono text-[10px] uppercase text-[#6f737b]">PII Masked</span>
            </div>

            <div className="divide-y divide-[#e3e6ed] text-[12.5px]">
              {[
                ['Customer Reference', dossier.customer.customer_id],
                ['Account Holder', dossier.customer.masked_name],
                ['Masked Phone', dossier.customer.masked_phone || '—'],
                ['Masked Address', dossier.customer.masked_address || '—'],
                ['Opened Date', formatObservedTimestamp(dossier.account_opening_date)],
                ['Account Tenure', dossier.account_age_days != null ? `${dossier.account_age_days} days` : '—'],
                ['KYC / PAN / Aadhaar', `${dossier.kyc_compliant ? 'Compliant' : 'Pending'} • PAN: ${dossier.customer.pan_available ? 'Yes' : 'No'} • Aadhaar: ${dossier.customer.aadhaar_available ? 'Yes' : 'No'}`],
                ['Branch Institution', `Branch ${dossier.branch.branch_code} (${dossier.branch.branch_type || 'Core'})`],
                ['Source Dataset', 'data/serving/account_dimension.parquet'],
              ].map(([k, v]) => (
                <div key={k} className="py-2 flex items-start justify-between gap-3">
                  <span className="text-[#60646c] flex-shrink-0">{k}</span>
                  <span className="font-mono text-[11.5px] text-[#15191e] text-right break-all">{v}</span>
                </div>
              ))}
            </div>
          </section>

          {/* Behavioural Transaction Summary */}
          <section className="mulex-card p-5 bg-white space-y-3.5">
            <h2 className="text-[15.5px] heading-tight">Behavioural Activity Summary</h2>
            <div className="grid grid-cols-2 gap-2.5">
              <div className="p-3 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed]">
                <div className="text-[11px] text-[#60646c]">Observed Gross Inflow</div>
                <div className="font-mono text-[14px] font-bold text-[#15191e] mt-0.5">
                  {formatINR(flowSummary?.reconciliation.total_gross_inflow)}
                </div>
              </div>
              <div className="p-3 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed]">
                <div className="text-[11px] text-[#60646c]">Observed Gross Outflow</div>
                <div className="font-mono text-[14px] font-bold text-[#ff3d00] mt-0.5">
                  {formatINR(flowSummary?.reconciliation.total_gross_outflow)}
                </div>
              </div>
              <div className="p-3 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed]">
                <div className="text-[11px] text-[#60646c]">Average Balance</div>
                <div className="font-mono text-[14px] font-bold text-[#15191e] mt-0.5">
                  {formatINR(dossier.avg_balance)}
                </div>
              </div>
              <div className="p-3 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed]">
                <div className="text-[11px] text-[#60646c]">Unique Counterparties</div>
                <div className="font-mono text-[14px] font-bold text-[#15191e] mt-0.5">
                  {entityRes?.total_counterparties ?? observability?.counterparty_resolution.total_distinct_counterparties ?? '—'}
                </div>
              </div>
              <div className="p-3 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed]">
                <div className="text-[11px] text-[#60646c]">Multi-Hop Paths</div>
                <div className="font-mono text-[14px] font-bold text-[#15191e] mt-0.5">
                  {flowSummary?.paths.length ?? 0}
                </div>
              </div>
              <div className="p-3 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed]">
                <div className="text-[11px] text-[#60646c]">Temporal Motifs</div>
                <div className="font-mono text-[14px] font-bold text-[#15191e] mt-0.5">
                  {motifSummary?.total_motifs ?? 0}
                </div>
              </div>
            </div>

            {observability && (
              <div className="p-3 rounded-[10px] border border-[#e3e6ed] space-y-1 text-[12px]">
                <div className="font-mono text-[10px] uppercase text-[#6f737b]">
                  Data Observability & Coverage
                </div>
                <div className="flex justify-between">
                  <span className="text-[#60646c]">Resolved Internal Counterparties</span>
                  <span className="font-mono text-[#15191e]">
                    {observability.counterparty_resolution.verified_internal_count}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#60646c]">External Counterparties</span>
                  <span className="font-mono text-[#15191e]">
                    {observability.counterparty_resolution.domestic_external_count +
                      observability.counterparty_resolution.foreign_count}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#60646c]">Unresolved Endpoints</span>
                  <span className="font-mono text-[#15191e]">
                    {observability.counterparty_resolution.unresolved_account_count}
                  </span>
                </div>
              </div>
            )}
          </section>

          {/* Related Entities Card */}
          <section className="mulex-card p-5 bg-white space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-[15.5px] heading-tight">Related Entities</h2>
              <Link to={`/graph/${accountId}`} className="text-[12px] text-[#ff3d00] font-medium hover:underline">
                View in Graph →
              </Link>
            </div>

            <div className="space-y-2">
              {entities?.customer && (
                <Link
                  to={`/graph/${accountId}`}
                  className="flex items-center justify-between p-2.5 rounded-[9px] bg-[#f3f3f7] border border-[#e3e6ed] hover:border-[#ff3d00]/40"
                >
                  <div className="flex items-center gap-2 min-w-0">
                    <User className="w-4 h-4 text-sky-600 flex-shrink-0" />
                    <div className="min-w-0">
                      <div className="text-[12.5px] font-medium text-[#15191e] truncate">{entities.customer.label}</div>
                      <div className="font-mono text-[10px] text-[#60646c]">PERSON • OWNS</div>
                    </div>
                  </div>
                  <span className="font-mono text-[10.5px] text-[#6f737b]">{entities.customer.entity_id}</span>
                </Link>
              )}

              {entities?.branch && (
                <Link
                  to={`/graph/${accountId}`}
                  className="flex items-center justify-between p-2.5 rounded-[9px] bg-[#f3f3f7] border border-[#e3e6ed] hover:border-[#ff3d00]/40"
                >
                  <div className="flex items-center gap-2 min-w-0">
                    <Building2 className="w-4 h-4 text-amber-600 flex-shrink-0" />
                    <div className="min-w-0">
                      <div className="text-[12.5px] font-medium text-[#15191e]">{entities.branch.label}</div>
                      <div className="font-mono text-[10px] text-[#60646c]">
                        BRANCH • {entities.branch.city || '—'}, {entities.branch.state || '—'}
                      </div>
                    </div>
                  </div>
                  <span className="font-mono text-[10.5px] text-[#6f737b]">REGISTERED</span>
                </Link>
              )}

              {(entities?.sibling_accounts || []).map((sib) => (
                <Link
                  key={sib.account_id}
                  to={`/accounts/${sib.account_id}`}
                  className="flex items-center justify-between p-2.5 rounded-[9px] bg-[#fff3ef] border border-[#ff3d00]/25 hover:border-[#ff3d00]"
                >
                  <div>
                    <div className="mono-id font-bold text-[#15191e]">{sib.account_id}</div>
                    <div className="font-mono text-[10px] text-[#d93400]">SHARES_CUSTOMER_IDENTITY</div>
                  </div>
                  <span className="text-[11px] font-medium text-[#d93400]">{sib.operational_status}</span>
                </Link>
              ))}

              {/* Top Linked Counterparties */}
              {(entityRes?.entities || []).slice(0, 6).map((cp) => (
                <Link
                  key={cp.counterparty_id}
                  to={`/graph/${accountId}`}
                  className="flex items-center justify-between p-2.5 rounded-[9px] bg-white border border-[#e3e6ed] hover:bg-[#f3f3f7] transition-colors"
                >
                  <div className="min-w-0">
                    <div className="mono-id font-bold text-[#15191e] truncate">{cp.counterparty_id}</div>
                    <div className="font-mono text-[10px] text-[#60646c]">
                      {cp.classification.replace(/_/g, ' ')} • {cp.gross_txn_count} txns
                    </div>
                  </div>
                  <div className="text-right flex-shrink-0 ml-2">
                    <div className="font-mono text-[11.5px] font-bold text-[#15191e]">{formatINR(cp.gross_amount)}</div>
                    {cp.shared_internal_accounts_count > 1 && (
                      <div className="font-mono text-[10px] text-[#ff3d00]">
                        {cp.shared_internal_accounts_count} shared accts
                      </div>
                    )}
                  </div>
                </Link>
              ))}
            </div>
          </section>
        </div>

        {/* CENTER + RIGHT (8 cols): WHY WAS THIS ACCOUNT FLAGGED? + HUMAN INVESTIGATION ACTIONS */}
        <div className="xl:col-span-8 space-y-4">
          {/* DEDICATED SECTION: WHY WAS THIS ACCOUNT FLAGGED? */}
          <section className="mulex-card p-5 bg-white space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-[#e3e6ed]">
              <div>
                <div className="font-mono text-[10.5px] uppercase tracking-[0.06em] text-[#ff3d00]">
                  Explainable Investigation Evidence
                </div>
                <h2 className="text-[20px] heading-tight mt-0.5">WHY WAS THIS ACCOUNT FLAGGED?</h2>
              </div>
              <span className="px-2.5 py-1 rounded-[8px] bg-[#f3f3f7] border border-[#e3e6ed] font-mono text-[11px] text-[#15191e]">
                {evidence?.total_indicators_flagged ?? 0} Deterministic Indicator(s) • {factualAssertions.length}{' '}
                Verified Assertion(s)
              </span>
            </div>

            {/* Deterministic Behavioral Indicators from EvidenceEngine */}
            <div className="space-y-2.5">
              <div className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#6f737b]">
                Observed Behavioral Rules (EvidenceEngine)
              </div>
              {(evidence?.indicators?.length ?? 0) === 0 ? (
                <div className="p-3.5 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed] text-[12.5px] text-[#60646c]">
                  No standalone heuristic rule fired on static thresholds; review the structured evidence assertions,
                  multi-hop graph topology, and temporal motifs below.
                </div>
              ) : (
                (evidence?.indicators || []).map((ind) => (
                  <div
                    key={ind.indicator_id}
                    className="p-4 rounded-[10px] border border-[#e3e6ed] bg-[#fcfcfd] space-y-2"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="mono-id px-2 py-0.5 rounded bg-[#15191e] text-white text-[10.5px]">
                          {ind.indicator_id}
                        </span>
                        <span className="text-[14px] font-medium text-[#15191e]">{ind.typology}</span>
                      </div>
                      <span
                        className={`px-2 py-0.5 rounded-[6px] font-mono text-[10.5px] ${
                          ind.severity === 'HIGH'
                            ? 'bg-[#fff3ef] text-[#d93400] border border-[#ff3d00]/25'
                            : 'bg-amber-50 text-amber-800 border border-amber-200'
                        }`}
                      >
                        {ind.severity} PRIORITY EVIDENCE
                      </span>
                    </div>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-[12px]">
                      <div className="p-2.5 rounded-[8px] bg-white border border-[#e3e6ed]">
                        <span className="font-mono text-[10px] uppercase text-[#6f737b] block">Observed Measurements</span>
                        <span className="font-mono text-[11.5px] text-[#15191e] break-words">
                          {Object.entries(ind.observed_value || {})
                            .map(([k, v]) => `${k}: ${v}`)
                            .join(' • ')}
                        </span>
                      </div>
                      <div className="p-2.5 rounded-[8px] bg-white border border-[#e3e6ed]">
                        <span className="font-mono text-[10px] uppercase text-[#6f737b] block">Window & Source Provenance</span>
                        <span className="text-[12px] text-[#15191e]">{ind.aggregation_window}</span>
                        <span className="block font-mono text-[10.5px] text-[#60646c] mt-0.5">{ind.provenance}</span>
                      </div>
                    </div>
                    <div className="text-[12px] text-[#60646c]">
                      <strong className="text-[#15191e] font-medium">Limitation / Context:</strong> {ind.limitations}
                    </div>
                  </div>
                ))
              )}
            </div>

            {/* Structured Evidence Ledger Assertions (Observed Facts vs Derived Indicators vs Data Gaps) */}
            {factualAssertions.length > 0 && (
              <div className="space-y-2 pt-2 border-t border-[#e3e6ed]">
                <div className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#6f737b]">
                  Structured Evidence Ledger (Facts, Derived Signals & Visibility Gaps)
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                  {factualAssertions.map((a) => (
                    <div key={a.assertion_id} className="p-3.5 rounded-[10px] border border-[#e3e6ed] bg-white space-y-1.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="mono-id text-[10.5px] text-[#6f737b]">{a.assertion_id}</span>
                        <span
                          className={`px-2 py-0.5 rounded-[6px] font-mono text-[9.5px] ${
                            a.assertion_type === 'DATA_GAP'
                              ? 'bg-amber-50 text-amber-800 border border-amber-200'
                              : a.assertion_type === 'OBSERVED_FACT'
                              ? 'bg-emerald-50 text-emerald-800 border border-emerald-200'
                              : 'bg-[#f3f3f7] text-[#15191e] border border-[#e3e6ed]'
                          }`}
                        >
                          {a.assertion_type.replace(/_/g, ' ')}
                        </span>
                      </div>
                      <div className="text-[13px] font-medium text-[#15191e]">
                        {sanitizeOperationalText(a.title)}
                      </div>
                      <div className="text-[12px] text-[#60646c]">{sanitizeOperationalText(a.description)}</div>
                      {a.limitations && (
                        <div className="text-[11.5px] text-[#6f737b]">{sanitizeOperationalText(a.limitations)}</div>
                      )}
                      <div className="font-mono text-[10px] text-[#6f737b]">
                        Sources: {(a.source_refs || []).slice(0, 2).join(', ') || 'serving_ledger'} • Window:{' '}
                        {a.observation_window}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Required Human Verification Checklist */}
            {(verifActions?.actions?.length ?? 0) > 0 && (
              <div className="space-y-2 pt-2 border-t border-[#e3e6ed]">
                <div className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#6f737b]">
                  Deterministic Investigator Verification Checklist
                </div>
                <div className="space-y-1.5">
                  {verifActions!.actions.map((act) => (
                    <div
                      key={act.action_id}
                      className="p-3 rounded-[9px] bg-[#f3f3f7] border border-[#e3e6ed] flex items-start justify-between gap-3"
                    >
                      <div className="space-y-0.5">
                        <div className="text-[13px] font-medium text-[#15191e] flex items-center gap-2">
                          <FileCheck2 className="w-4 h-4 text-[#ff3d00]" />
                          <span>{act.recommendation_title}</span>
                        </div>
                        <div className="text-[12px] text-[#60646c]">{sanitizeOperationalText(act.rationale)}</div>
                      </div>
                      <span className="font-mono text-[10px] uppercase px-2 py-0.5 rounded bg-white border border-[#e3e6ed] text-[#60646c] flex-shrink-0">
                        {act.owner_role}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </section>

          {/* HUMAN-IN-THE-LOOP INVESTIGATION ACTIONS */}
          <section className="mulex-card p-5 bg-white space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="font-mono text-[10.5px] uppercase tracking-[0.06em] text-[#6f737b]">
                  Human-in-the-Loop Case Disposition
                </div>
                <h2 className="text-[17px] heading-tight">Account Investigation Actions</h2>
              </div>
              {user && (
                <span className="font-mono text-[11px] px-2.5 py-1 rounded-[8px] bg-[#f3f3f7] border border-[#e3e6ed] text-[#15191e]">
                  Actor: {user.username} ({user.role})
                </span>
              )}
            </div>

            {activeCase ? (
              <div className="p-4 rounded-[10px] bg-[#fff3ef] border border-[#ff3d00]/25 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div className="space-y-1">
                  <div className="flex items-center gap-2">
                    <CheckCircle2 className="w-4 h-4 text-[#ff3d00]" />
                    <span className="mono-id font-bold text-[#15191e]">{activeCase.case_id}</span>
                    <span
                      className={`px-2 py-0.5 rounded-[6px] text-[11px] font-medium ${getStatusBadgeClasses(
                        mapTierToOperationalStatus(null, activeCase.case_status, activeCase.disposition)
                      )}`}
                    >
                      {mapTierToOperationalStatus(null, activeCase.case_status, activeCase.disposition)}
                    </span>
                  </div>
                  <div className="text-[12.5px] text-[#60646c]">
                    {sanitizeOperationalText(activeCase.summary, 'Active audited investigation case.')}
                  </div>
                </div>
                <Link to={`/cases/${activeCase.case_id}`} className="mulex-btn-primary h-9 px-4 text-[12.5px] flex-shrink-0">
                  <Briefcase className="w-4 h-4" />
                  <span>Manage Case & Approval</span>
                </Link>
              </div>
            ) : !user ? (
              <div className="p-4 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div className="flex items-center gap-2.5 text-[13px] text-[#60646c]">
                  <Lock className="w-4 h-4 text-[#15191e]" />
                  <span>Sign in with your Investigator or Supervisor credentials to open a persistent audited case.</span>
                </div>
                <Link to="/login" className="mulex-btn-primary h-9 px-4 text-[12.5px] flex-shrink-0">
                  Sign In to Act
                </Link>
              </div>
            ) : (
              <div className="space-y-3">
                <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                  <div>
                    <label className="block font-mono text-[10.5px] uppercase text-[#60646c] mb-1">
                      Operational Priority
                    </label>
                    <select
                      value={priorityChoice}
                      onChange={(e) => setPriorityChoice(e.target.value)}
                      className="w-full h-[38px] px-3 rounded-[9px] bg-white border border-[#e3e6ed] text-[13px] text-[#15191e]"
                    >
                      <option value="P1_IMMEDIATE">Immediate Investigation</option>
                      <option value="P2_PRIORITY">Priority Review</option>
                      <option value="P3_STANDARD">Standard Verification</option>
                    </select>
                  </div>
                  <div className="md:col-span-2">
                    <label className="block font-mono text-[10.5px] uppercase text-[#60646c] mb-1">
                      Initial Investigator Note (Recorded in Append-Only Audit Log)
                    </label>
                    <input
                      type="text"
                      value={caseNote}
                      onChange={(e) => setCaseNote(e.target.value)}
                      placeholder="Document initial observations or evidence references..."
                      className="w-full h-[38px] px-3 rounded-[9px] bg-white border border-[#e3e6ed] text-[13px] text-[#15191e] focus:outline-none focus:border-[#ff3d00]"
                    />
                  </div>
                </div>
                <div className="flex items-center justify-end">
                  <button
                    type="button"
                    disabled={openCaseMutation.isPending}
                    onClick={() => openCaseMutation.mutate()}
                    className="mulex-btn-primary h-10 px-5 text-[13px] disabled:opacity-50"
                  >
                    <Briefcase className="w-4 h-4" />
                    <span>{openCaseMutation.isPending ? 'Creating Audited Case...' : 'Open Formal Investigation Case'}</span>
                  </button>
                </div>
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
};
