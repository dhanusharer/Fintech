import axios from 'axios';
import type {
  AccountDossier,
  AccountMotifSummaryResponse,
  AccountObservabilityProfile,
  AccountSummary,
  CytoscapeGraphResponse,
  EvidenceManifestResponse,
  EvidenceReport,
  HealthResponse,
  ModelMetricsResponse,
  MotifQueryParams,
  MotifResponse,
  PaginatedResponse,
  RiskAssessment,
  TimelineResponse,
  VerificationRecommendationResponse,
  SensitivityRunResponse,
  ReplayManifestResponse,
  AuthTokenResponse,
  AuthUser,
  GraphIntelligenceResponse,
  AccountEntityResolutionResponse,
  MoneyFlowTraceResponse,
  InvestigationPackageResponse,
  CaseDetail,
  CaseSummary,
  CaseStatus,
  CaseDisposition,
  MonitoringObservatoryResponse,
} from '../types';

export const api = axios.create({
  baseURL: '/api/v1',
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  },
});

api.interceptors.request.use((config) => {
  try {
    const token = localStorage.getItem('mulex_auth_token');
    if (token) {
      config.headers = config.headers ?? {};
      config.headers.Authorization = `Bearer ${token}`;
    }
  } catch {
    // Ignore storage read errors
  }
  return config;
});

export const apiClient = {
  // Health & Readiness Probes
  checkHealthLive: async (signal?: AbortSignal) => {
    const res = await axios.get('/health/live', { signal });
    return res.data;
  },

  checkHealthReady: async (signal?: AbortSignal): Promise<HealthResponse> => {
    const res = await axios.get('/health/ready', { signal });
    return res.data;
  },

  // Accounts & Triage
  getAccounts: async (
    params?: {
      page?: number;
      page_size?: number;
      risk_tier?: string;
      search?: string;
      split?: string;
    },
    signal?: AbortSignal
  ): Promise<PaginatedResponse<AccountSummary>> => {
    const cleanParams: Record<string, any> = {};
    if (params?.page) cleanParams.page = params.page;
    if (params?.page_size) cleanParams.page_size = params.page_size;
    if (params?.risk_tier && params.risk_tier !== 'ALL') cleanParams.risk_tier = params.risk_tier;
    if (params?.search && params.search.trim()) {
      cleanParams.search = params.search.trim();
      cleanParams.query = params.search.trim();
    }
    if (params?.split) cleanParams.split = params.split;

    const res = await api.get('/accounts', { params: cleanParams, signal });
    return res.data;
  },

  getAccountDossier: async (accountId: string, signal?: AbortSignal): Promise<AccountDossier> => {
    const res = await api.get(`/accounts/${accountId}`, { signal });
    return res.data;
  },

  getAccountRisk: async (accountId: string, signal?: AbortSignal): Promise<RiskAssessment> => {
    const res = await api.get(`/accounts/${accountId}/risk`, { signal });
    return res.data;
  },

  getAccountEvidence: async (accountId: string, signal?: AbortSignal): Promise<EvidenceReport> => {
    const res = await api.get(`/accounts/${accountId}/evidence`, { signal });
    return res.data;
  },

  getAccountTimeline: async (
    accountId: string,
    params?: {
      frequency?: 'daily' | 'weekly';
      start_date?: string;
      end_date?: string;
    },
    signal?: AbortSignal
  ): Promise<TimelineResponse> => {
    const res = await api.get(`/accounts/${accountId}/timeline`, {
      params,
      signal,
    });
    return res.data;
  },

  getAccountNetwork: async (
    accountId: string,
    params?: {
      max_counterparties?: number;
    },
    signal?: AbortSignal
  ): Promise<CytoscapeGraphResponse> => {
    const res = await api.get(`/accounts/${accountId}/network`, {
      params,
      signal,
    });
    return res.data;
  },

  // Strategic Differentiator Endpoints
  getAccountObservability: async (
    accountId: string,
    signal?: AbortSignal
  ): Promise<AccountObservabilityProfile> => {
    const res = await api.get(`/accounts/${accountId}/observability`, { signal });
    return res.data;
  },

  getAccountEvidenceManifest: async (
    accountId: string,
    signal?: AbortSignal
  ): Promise<EvidenceManifestResponse> => {
    const res = await api.get(`/accounts/${accountId}/evidence-manifest`, { signal });
    return res.data;
  },

  getAccountVerificationActions: async (
    accountId: string,
    signal?: AbortSignal
  ): Promise<VerificationRecommendationResponse> => {
    const res = await api.get(`/accounts/${accountId}/verification-actions`, { signal });
    return res.data;
  },

  getAccountSensitivity: async (
    accountId: string,
    signal?: AbortSignal
  ): Promise<SensitivityRunResponse> => {
    const res = await api.get(`/accounts/${accountId}/sensitivity-runs`, { signal });
    return res.data;
  },

  getAccountReplayManifest: async (
    accountId: string,
    signal?: AbortSignal
  ): Promise<ReplayManifestResponse> => {
    const res = await api.get(`/accounts/${accountId}/replay-manifest`, { signal });
    return res.data;
  },

  getAccountMotifs: async (
    accountId: string,
    signal?: AbortSignal,
    params?: MotifQueryParams
  ): Promise<MotifResponse> => {
    const cleanParams: Record<string, number | string | boolean> = {};
    if (params?.max_events !== undefined) {
      cleanParams.max_events = params.max_events;
    }
    if (params?.motifs_offset !== undefined) {
      cleanParams.motifs_offset = params.motifs_offset;
    }
    if (params?.motifs_limit !== undefined) {
      cleanParams.motifs_limit = params.motifs_limit;
    }
    if (params?.episodes_offset !== undefined) {
      cleanParams.episodes_offset = params.episodes_offset;
    }
    if (params?.episodes_limit !== undefined) {
      cleanParams.episodes_limit = params.episodes_limit;
    }
    if (params?.motif_type) {
      cleanParams.motif_type = params.motif_type;
    }
    if (params?.deduplicate_transaction_refs !== undefined) {
      cleanParams.deduplicate_transaction_refs = params.deduplicate_transaction_refs;
    }
    const res = await api.get(`/accounts/${accountId}/motifs`, {
      ...(Object.keys(cleanParams).length > 0 ? { params: cleanParams } : {}),
      signal,
    });
    return res.data;
  },

  getAccountMotifSummary: async (
    accountId: string,
    signal?: AbortSignal,
    params?: { max_events?: number }
  ): Promise<AccountMotifSummaryResponse> => {
    const cleanParams: Record<string, number> = {};
    if (params?.max_events !== undefined) {
      cleanParams.max_events = params.max_events;
    }
    const res = await api.get(`/accounts/${accountId}/motif-summary`, {
      ...(Object.keys(cleanParams).length > 0 ? { params: cleanParams } : {}),
      signal,
    });
    return res.data;
  },

  // Model & Audit Metrics
  getModelMetrics: async (signal?: AbortSignal): Promise<ModelMetricsResponse> => {
    const res = await api.get('/model-metrics', { signal });
    return res.data;
  },

  // Phase 3: Auth & RBAC
  login: async (username: string, password: string): Promise<AuthTokenResponse> => {
    const res = await api.post('/auth/login', { username, password });
    return res.data;
  },

  getMe: async (): Promise<AuthUser> => {
    const res = await api.get('/auth/me');
    return res.data;
  },

  // Phase 3: Policy, Graph, Entity Resolution, Money Flow, Investigation Package
  getLivePolicy: async (signal?: AbortSignal) => {
    const res = await api.get('/policy', { signal });
    return res.data;
  },

  getPrioritizedQueue: async (params?: {
    page?: number;
    page_size?: number;
    priority_tier?: string;
    risk_tier?: string;
    search?: string;
  }, signal?: AbortSignal) => {
    const res = await api.get('/investigations/queue', { params, signal });
    return res.data;
  },

  getAccountGraphIntelligence: async (
    accountId: string,
    params?: { hops?: number; max_nodes?: number; start_ts?: string; end_ts?: string },
    signal?: AbortSignal
  ): Promise<GraphIntelligenceResponse> => {
    const res = await api.get(`/accounts/${accountId}/graph-intelligence`, { params, signal });
    return res.data;
  },

  getAccountEntityResolution: async (
    accountId: string,
    limit = 50,
    signal?: AbortSignal
  ): Promise<AccountEntityResolutionResponse> => {
    const res = await api.get(`/accounts/${accountId}/counterparties/resolution`, { params: { limit }, signal });
    return res.data;
  },

  getAccountMoneyFlows: async (
    accountId: string,
    params?: { direction?: string; max_hops?: number; window_hours?: number; min_amount?: number },
    signal?: AbortSignal
  ): Promise<MoneyFlowTraceResponse> => {
    const res = await api.get(`/accounts/${accountId}/money-flows`, { params, signal });
    return res.data;
  },

  getAccountInvestigationPackage: async (
    accountId: string,
    signal?: AbortSignal
  ): Promise<InvestigationPackageResponse> => {
    const res = await api.get(`/accounts/${accountId}/investigation-package`, { signal });
    return res.data;
  },

  runAccountSensitivityCustom: async (
    accountId: string,
    body: { strategies?: string[]; masking_rates?: number[]; seeds?: number[]; rescore_ml: boolean }
  ): Promise<SensitivityRunResponse> => {
    const res = await api.post(`/accounts/${accountId}/sensitivity-runs`, body);
    return res.data;
  },

  // Phase 3: Persistent Case Management & Replay
  listCases: async (params?: { case_status?: string; priority_tier?: string; account_id?: string; page?: number; page_size?: number }): Promise<{ items: CaseSummary[]; total: number }> => {
    const res = await api.get('/cases', { params });
    return res.data;
  },

  createCase: async (payload: { account_id: string; priority_tier?: string; summary?: string; initial_note?: string }): Promise<CaseDetail> => {
    const res = await api.post('/cases', payload);
    return res.data;
  },

  getCaseDetail: async (caseId: string): Promise<CaseDetail> => {
    const res = await api.get(`/cases/${caseId}`);
    return res.data;
  },

  updateCase: async (
    caseId: string,
    payload: { case_status?: CaseStatus; disposition?: CaseDisposition; priority_tier?: string; justification_note?: string }
  ): Promise<CaseDetail> => {
    const res = await api.patch(`/cases/${caseId}`, payload);
    return res.data;
  },

  addCaseNote: async (caseId: string, content: string, evidence_refs: string[] = []) => {
    const res = await api.post(`/cases/${caseId}/notes`, { content, note_type: 'OBSERVATION', evidence_refs });
    return res.data;
  },

  updateCaseVerificationTask: async (caseId: string, actionId: string, status: string, resolution_note?: string) => {
    const res = await api.patch(`/cases/${caseId}/tasks/${actionId}`, { status, resolution_note });
    return res.data;
  },

  getCaseAudit: async (caseId: string) => {
    const res = await api.get(`/cases/${caseId}/audit`);
    return res.data;
  },

  verifyCaseReplay: async (caseId: string) => {
    const res = await api.get(`/cases/${caseId}/replay-verify`);
    return res.data;
  },

  // Phase 3: Model Benchmark & Drift Observatory
  getModelBenchmark: async (signal?: AbortSignal) => {
    const res = await api.get('/model-metrics/benchmark', { signal });
    return res.data;
  },

  getMonitoringSummary: async (signal?: AbortSignal): Promise<MonitoringObservatoryResponse> => {
    const res = await api.get('/monitoring/summary', { signal });
    return res.data;
  },

  acknowledgeMonitoringAlert: async (alertId: string) => {
    const res = await api.post(`/monitoring/alerts/${alertId}/acknowledge`);
    return res.data;
  },
};
