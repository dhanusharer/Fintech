import type { components } from './api';

// Derived directly from live backend OpenAPI specification
export type AccountSummary = components['schemas']['AccountSummary'];
export type AccountDossier = components['schemas']['AccountDossier'];
export type CustomerProfile = components['schemas']['CustomerProfile'];
export type BranchInfo = components['schemas']['BranchInfo'];
export type RiskAssessment = components['schemas']['RiskAssessment'];
export type EvidenceReport = components['schemas']['EvidenceReport'];
export type InvestigativeIndicator = components['schemas']['InvestigativeIndicator'];
export type ExplanatoryFactor = components['schemas']['ExplanatoryFactor'];
export type ModelMetricsResponse = components['schemas']['ModelMetricsResponse'];
export type HealthResponse = components['schemas']['HealthResponse'];
export type TimelineResponse = components['schemas']['TimelineResponse'];
export type TimelineBucket = components['schemas']['TimelineBucket'];
export type AnomalyCandidateWindow = components['schemas']['AnomalyCandidateWindow'];
export type CytoscapeGraphResponse = components['schemas']['CytoscapeGraphResponse'];

// Differentiator: Observability & Evidence Assertion & Verification Types
export type AccountObservabilityProfile = components['schemas']['AccountObservabilityProfile'];
export type CounterpartyResolutionBreakdown = components['schemas']['CounterpartyResolutionBreakdown'];
export type TransactionWeightedEndpointMix = components['schemas']['TransactionWeightedEndpointMix'];
export type FieldCoverageProfile = components['schemas']['FieldCoverageProfile'];
export type TemporalCoverageProfile = components['schemas']['TemporalCoverageProfile'];
export type EvidenceManifestResponse = components['schemas']['EvidenceManifestResponse'];
export type EvidenceAssertion = components['schemas']['EvidenceAssertion'];
export type AssertionType = components['schemas']['AssertionType'];
export type IdentityResolutionStatus = components['schemas']['IdentityResolutionStatus'];
export type VerificationRecommendationResponse = components['schemas']['VerificationRecommendationResponse'];
export type VerificationAction = components['schemas']['VerificationAction'];
export type VerificationActionType = components['schemas']['VerificationActionType'];
export type VerificationPriority = components['schemas']['VerificationPriority'];

// Differentiator: Visibility Sensitivity & Replay Manifest Types
export type SensitivityRunResponse = components['schemas']['SensitivityRunResponse'];
export type SensitivityScenarioResult = components['schemas']['SensitivityScenarioResult'];
export type MaskingStrategy = components['schemas']['MaskingStrategy'];
export type ReplayManifestResponse = components['schemas']['ReplayManifestResponse'];

// Phase 1B: Temporal Motif Intelligence Types
export type MotifResponse = components['schemas']['AccountMotifAnalysisResponse'];
export type AccountMotifAnalysisResponse = components['schemas']['AccountMotifAnalysisResponse'];
export type AccountMotifSummaryResponse = components['schemas']['AccountMotifSummaryResponse'];
export type MotifInstance = components['schemas']['MotifInstanceResponse'];
export type MotifInstanceResponse = components['schemas']['MotifInstanceResponse'];
export type MotifEpisode = components['schemas']['MotifEpisode'];
export type MotifRuleEvaluation = components['schemas']['MotifRuleEvaluation'];
export type HistoryCoverage = components['schemas']['HistoryCoverageReport'];
export type HistoryCoverageReport = components['schemas']['HistoryCoverageReport'];
export type MotifType = components['schemas']['MotifType'];
export type RuleStatus = components['schemas']['RuleStatus'];
export type CoverageStatus = components['schemas']['CoverageStatus'];
export type DetectionStatus = components['schemas']['DetectionStatus'];
export type OffsetPaginationMeta = components['schemas']['OffsetPaginationMeta'];

export interface MotifQueryParams {
  max_events?: number;
  motifs_offset?: number;
  motifs_limit?: number;
  episodes_offset?: number;
  episodes_limit?: number;
  motif_type?: MotifType | null;
  deduplicate_transaction_refs?: boolean;
}

export interface TimelineMotifFocus {
  sourceType: 'motif' | 'episode';
  sourceId: string;
  motifType: MotifType;
  windowStart: string;
  windowEnd: string;
  supportingTransactionIds: string[];
  supportingIdsTruncated?: boolean;
  observationCutoff?: string;
}

// Type Aliases & Helpers
export type RiskTier = 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW';
export type NodeType = 'ACCOUNT' | 'EXTERNAL_COUNTERPARTY' | 'FOREIGN_COUNTERPARTY' | 'UNRESOLVED_ACCOUNT_ENDPOINT';

export * from './phase3';

export interface PaginatedResponse<T> {
  items: T[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

// Backward compatibility alias
export type AccountEvidence = EvidenceReport;
export type AMLIndicator = InvestigativeIndicator;

// Graph & UI Models
export interface CytoscapeNodeData {
  id: string;
  label: string;
  node_type: NodeType;
  is_seed_account?: boolean;
  risk_score?: number;
  risk_tier?: string;
  status?: string;
  total_inflow?: number;
  total_outflow?: number;
  [key: string]: any;
}

export interface CytoscapeEdgeData {
  id: string;
  source: string;
  target: string;
  total_amount: number;
  transaction_count: number;
  direction?: 'inflow' | 'outflow';
  [key: string]: any;
}

export interface TriageFilters {
  search: string;
  riskTier: string;
  page: number;
  pageSize: number;
}

export interface CaseNote {
  id: string;
  accountId?: string;
  account_id?: string;
  author?: string;
  role?: string;
  status: 'PENDING_REVIEW' | 'UNDER_INVESTIGATION' | 'ESCALATED_FIU_IND' | 'FALSE_POSITIVE' | 'CLEARED';
  notes: string;
  investigator: string;
  timestamp: string;
}

export interface CaseDraft {
  accountId: string;
  status: 'PENDING_REVIEW' | 'ESCALATED_FIU_IND' | 'FALSE_POSITIVE' | 'CLEARED';
  notes: string;
  updatedAt: string;
  analyst: string;
}
