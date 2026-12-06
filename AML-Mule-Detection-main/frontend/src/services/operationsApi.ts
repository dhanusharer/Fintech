import { api, apiClient } from '../api/client';

export interface OverviewKPIs {
  accounts_analysed: number;
  combined_accounts_analysed: number;
  fih26_d1_accounts: number;
  nfpc_workbench_accounts: number;
  transactions_processed: number;
  combined_transactions_processed: number;
  fih26_d1_transactions: number;
  nfpc_transactions_scanned: number;
  accounts_flagged_for_review: number;
  combined_flagged_for_review: number;
  fih26_d1_priority_flagged: number;
  investigation_required_count: number;
  flagged_review_count: number;
  evidence_identified_count: number;
  routine_monitoring_count: number;
  active_investigations: number;
  total_cases: number;
  connected_relationships: number;
  distinct_counterparties: number;
  unacknowledged_monitoring_events: number;
}

export interface ModelArchitectureOverview {
  total_models_in_stack: number;
  model_families_count: number;
  validation_scheme: string;
  d5_deduplication_guard: string;
  total_patterns_count: number;
  models: Array<{
    family: string;
    count: number;
    members: string[];
    role: string;
    feature_scope: string;
  }>;
  feature_tiers: Array<{
    tier: string;
    count: number;
    scope: string;
    highlights: string;
  }>;
  pattern_groups: Array<{
    engine: string;
    count: number;
    patterns: string[];
  }>;
}

export interface FlaggingSummaryOverview {
  combined_flagged_total: number;
  fih26_multibank_priority_tier: number;
  workbench_investigation_required: number;
  workbench_flagged_for_review: number;
  workbench_evidence_identified: number;
  workbench_routine_monitoring: number;
  d5_lite_verified_subset_accounts: number;
  d5_lite_verified_subset_txns: number;
  human_confirmed_count: number;
  human_cleared_count: number;
  supervisor_review_count: number;
}

export interface OperationsOverviewResponse {
  data_available: boolean;
  generated_at_utc: string;
  response_time_ms: number;
  dataset_provenance: {
    dataset_name: string;
    graph_index_version: string;
    observation_cutoff_utc: string;
    connected_branches: number;
    connected_states: number;
  };
  kpis: OverviewKPIs;
  flagging_summary: FlaggingSummaryOverview;
  model_architecture: ModelArchitectureOverview;
  review_queue_breakdown: Array<{ status: string; count: number; origin: string }>;
  workflow_breakdown: Array<{ stage: string; count: number }>;
  relationship_summary: Array<{ category: string; entities: number; relationships: number }>;
  channel_distribution: Array<{ channel: string; txn_count: number; total_volume: number; edge_count: number }>;
  debit_credit_summary: {
    debit_txns: number;
    credit_txns: number;
    debit_volume: number;
    credit_volume: number;
  };
  monthly_activity: Array<{
    period: string;
    credit_txns: number;
    debit_txns: number;
    total_volume: number;
    active_relationships: number;
  }>;
  branch_states: string[];
  state_distribution: Array<{ state: string; accounts: number }>;
  scheme_distribution: Array<{ scheme: string; accounts: number }>;
  recent_cases: Array<{
    case_id: string;
    account_id: string;
    workflow_status: string;
    raw_status: string;
    disposition: string | null;
    priority_tier: string;
    assigned_to: string | null;
    summary: string;
    updated_at: string | null;
  }>;
  recent_activity: Array<{
    event_id: string;
    action: string;
    actor_id: string;
    actor_role: string;
    resource_type: string;
    resource_id: string;
    timestamp: string | null;
  }>;
  priority_review_accounts: Array<{
    account_id: string;
    branch_code: number | null;
    branch_state: string;
    product_family: string;
    account_status: string;
    operational_status: string;
    top_indicator: string;
    avg_balance: number;
    has_active_case: boolean;
  }>;
}

export interface TransactionRecordItem {
  transaction_id: string;
  account_id: string;
  counterparty_id: string;
  source_account: string;
  destination_account: string;
  debit_account: string;
  credit_account: string;
  direction_status: 'RESOLVED_DEBIT_OUTBOUND' | 'RESOLVED_CREDIT_INBOUND' | 'UNRESOLVED';
  txn_type: string;
  amount: number;
  signed_amount: number;
  currency: string;
  timestamp: string;
  channel: string;
  mcc_code: string | null;
  branch_label: string;
  negative_posting_class: string | null;
  related_case_id: string | null;
  evidence_status: string;
  dataset_source: string;
  raw_record: Record<string, unknown>;
}

export interface TransactionsExplorerResponse {
  items: TransactionRecordItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  available_channels: string[];
  scope_note: string;
  dataset_source: string;
}

export interface AccountContextEntitiesResponse {
  account_id: string;
  operational_status: string;
  customer: {
    entity_id: string;
    entity_type: 'PERSON';
    label: string;
    masked_phone: string;
    masked_address: string;
    pan_available: boolean;
    aadhaar_available: boolean;
    relationship_years: number | null;
    relationship: 'OWNS';
    source_table: string;
  };
  branch: {
    entity_id: string;
    entity_type: 'BRANCH';
    label: string;
    city: string | null;
    state: string | null;
    branch_type: string | null;
    relationship: 'REGISTERED_WITH';
    source_table: string;
  };
  sibling_accounts: Array<{
    account_id: string;
    account_status: string;
    product_family: string;
    operational_status: string;
    branch_code: number | null;
    relationship: 'SHARES_CUSTOMER_IDENTITY';
  }>;
}

export interface MonitoringFeedResponse {
  transport_mode: 'POLLING' | 'SSE' | 'WEBSOCKET';
  transport_label: string;
  checked_at_utc: string;
  api_latency_ms: number;
  platform_health: {
    api_status: string;
    database_status: string;
    account_store_loaded: boolean;
    graph_index_available: boolean;
    accounts_indexed: number;
  };
  data_ingestion: {
    graph_index_version: string;
    last_index_build_utc: string | null;
    observation_cutoff_utc: string | null;
    total_transactions_scanned: number;
    retained_gross_txns: number;
    post_cutoff_excluded: number;
    schema_validation_status: string;
  };
  queue_summary: {
    open_cases: number;
    escalated_cases: number;
    unacknowledged_alerts: number;
  };
  operational_alerts: Array<{
    alert_id: string;
    dimension: string;
    severity: string;
    window_label: string;
    message: string;
    acknowledged: boolean;
    acknowledged_by: string | null;
    created_at: string | null;
  }>;
  events: Array<{
    event_id: string;
    timestamp: string | null;
    event_type: string;
    account_id: string | null;
    resource_id: string;
    actor: string;
    source: string;
    status: string;
  }>;
}

export interface ModelIntelligenceResponse {
  confidentiality_notice: string;
  summary_stats: {
    total_models: number;
    model_families: number;
    feature_suites: number[];
    explainable_patterns: number;
    banks_harmonised: number;
    accounts_analysed: number;
    transactions_processed: number;
    identity_clusters_isolated: number;
    cross_fold_leakage_count: number;
    protected_artifacts_matched: number;
    protected_artifacts_total: number;
  };
  pipeline_stages: Array<{
    stage_id: string;
    step: string;
    title: string;
    subtitle: string;
    tag: string;
    description: string;
    inputs: string[];
    guarantees: string[];
  }>;
  model_feature_contributions: Array<{
    model_id: string;
    model_name: string;
    family: string;
    feature_count: number;
    specialization: string;
    features: Array<{
      rank: number;
      feature: string;
      label: string;
      domain: string;
      contribution_pct: number;
    }>;
  }>;
  feature_group_matrix: Array<{
    group_key: string;
    group_label: string;
    n_features: number;
    top_driver: string;
    q_lgb_et_v2: number;
    q_cb_gpu_v2: number;
    q_graph_lgb: number;
    q_lgb_std_v2: number;
  }>;
  strength_pillars: Array<{
    pillar: string;
    strength_level: string;
    metric_badge: string;
    radar_index: number;
    detail: string;
  }>;
  cv_leakage_audit: Array<{
    fold_id: number;
    d1_accounts: number;
    d5_subset_accounts: number;
    identity_clusters: number;
    xfold_pan_overlap: number;
    xfold_mobile_overlap: number;
    xfold_aadhaar_overlap: number;
    xfold_customer_overlap: number;
    d1_d5_duplicates_added: number;
    status: string;
  }>;
  model_inventory: Array<{
    model_id: string;
    family: string;
    engine: string;
    feature_suite: string;
    primary_signal: string;
    calibration: string;
    maintenance_status: string;
  }>;
  feature_tiers: Array<{
    tier: string;
    count: number;
    scope: string;
    highlights: string;
  }>;
  pattern_groups: Array<{
    engine: string;
    count: number;
    patterns: string[];
  }>;
  technology_stack: Array<{
    category: string;
    items: Array<{ name: string; purpose: string }>;
  }>;
  maintenance_tracking: {
    registry_meta: {
      registry_version: string;
      authoritative_model_name: string;
      model_architecture: string;
      effective_date: string;
      dataset_snapshot_id: string;
      temporal_cutoff: string;
      feature_version: string;
      calibration_version: string;
      serving_ensemble_mix: Record<string, number>;
    };
    graph_index_version: string;
    graph_built_at_utc: string | null;
    observation_cutoff_utc: string | null;
    protected_audit_timestamp_utc: string | null;
    protected_artifacts: Array<{
      path: string;
      category: string;
      exists: boolean;
      match: boolean;
      sha256_fingerprint: string;
      size_mb: number;
    }>;
    governance_controls: Array<{
      control: string;
      status: string;
      detail: string;
    }>;
  };
  live_tracking_telemetry: {
    checked_at_utc: string;
    serving_store_ready: boolean;
    live_accounts_indexed: number;
    human_cases_tracked: number;
    supervisor_escalations: number;
    human_confirmed_verdicts: number;
    human_cleared_verdicts: number;
    open_monitoring_notices: number;
    recorded_audit_events: number;
  };
}

export const operationsApi = {
  ...apiClient,

  getOverview: async (
    params?: { state_filter?: string; status_filter?: string },
    signal?: AbortSignal
  ): Promise<OperationsOverviewResponse> => {
    const res = await api.get('/operations/overview', { params, signal });
    return res.data;
  },

  getTransactions: async (
    params?: {
      account_id?: string;
      search?: string;
      channel?: string;
      txn_type?: string;
      min_amount?: number;
      max_amount?: number;
      start_date?: string;
      end_date?: string;
      sort_by?: 'timestamp' | 'amount';
      sort_desc?: boolean;
      page?: number;
      page_size?: number;
    },
    signal?: AbortSignal
  ): Promise<TransactionsExplorerResponse> => {
    const clean: Record<string, unknown> = {};
    Object.entries(params || {}).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== '' && v !== 'ALL') {
        clean[k] = v;
      }
    });
    const res = await api.get('/operations/transactions', { params: clean, signal });
    return res.data;
  },

  getAccountContextEntities: async (
    accountId: string,
    signal?: AbortSignal
  ): Promise<AccountContextEntitiesResponse> => {
    const res = await api.get(`/operations/accounts/${encodeURIComponent(accountId)}/entities`, { signal });
    return res.data;
  },

  getMonitoringFeed: async (signal?: AbortSignal): Promise<MonitoringFeedResponse> => {
    const res = await api.get('/operations/monitoring/feed', { signal });
    return res.data;
  },

  getModelIntelligence: async (signal?: AbortSignal): Promise<ModelIntelligenceResponse> => {
    const res = await api.get('/operations/model-intelligence', { signal });
    return res.data;
  },

  getUsers: async () => {
    const res = await api.get('/auth/users');
    return res.data;
  },
};
