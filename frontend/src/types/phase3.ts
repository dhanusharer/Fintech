export type UserRole = 'INVESTIGATOR' | 'SUPERVISOR' | 'ADMIN';

export interface AuthUser {
  user_id: string;
  username: string;
  full_name: string;
  role: UserRole;
  department: string;
}

export interface AuthTokenResponse {
  access_token: string;
  token_type: string;
  user: AuthUser;
}

export interface GraphNodeDetail {
  id: string;
  label: string;
  node_type: string;
  resolution_status: string;
  is_seed_account: boolean;
  risk_score: number | null;
  risk_tier: string | null;
  degree: number;
  in_degree: number;
  out_degree: number;
  total_inflow: number;
  total_outflow: number;
  pagerank: number;
  betweenness_centrality: number;
  community_id: number | null;
  linked_account_count: number | null;
}

export interface GraphEdgeDetail {
  id: string;
  source: string;
  target: string;
  account_id: string;
  counterparty_id: string;
  txn_type: string;
  resolution_status: string;
  gross_txn_count: number;
  gross_amount: number;
  negative_txn_count: number;
  negative_amount_sum: number;
  first_ts: string;
  last_ts: string;
  first_txn_id: string;
  last_txn_id: string;
  primary_channel: string | null;
  distinct_channels: number;
}

export interface GraphIntelligenceResponse {
  seed_account_id: string;
  hops_requested: number;
  max_nodes: number;
  start_ts: string | null;
  end_ts: string | null;
  index_available: boolean;
  index_version: string;
  node_count: number;
  edge_count: number;
  nodes: GraphNodeDetail[];
  edges: GraphEdgeDetail[];
  analytics: {
    seed_pagerank: number;
    seed_betweenness: number;
    seed_degree_centrality: number;
    seed_inflow_hhi: number;
    seed_outflow_hhi: number;
    fan_in_count: number;
    fan_out_count: number;
    fan_out_in_ratio: number;
    weakly_connected_components: number;
    community_count: number;
    communities: Array<{
      community_id: number;
      size: number;
      internal_accounts_count: number;
      high_risk_accounts_count: number;
      sample_nodes: string[];
    }>;
    detected_cycles: Array<{ length: number; nodes: string[]; min_edge_amount: number }>;
    shared_counterparties: Array<{
      counterparty_id: string;
      resolution_status: string;
      total_linked_accounts: number;
      seed_gross_amount: number;
      seed_txn_count: number;
      linked_sample_accounts: string[];
      linked_high_risk_count: number;
    }>;
  };
  visibility_caveats: string[];
}

export interface CounterpartyEntityProfile {
  counterparty_id: string;
  normalized_id: string;
  classification: string;
  confidence: number;
  confidence_basis: string;
  gross_txn_count: number;
  gross_amount: number;
  negative_txn_count: number;
  first_ts: string;
  last_ts: string;
  source_txn_refs: string[];
  shared_internal_accounts_count: number;
  shared_sample_accounts: string[];
  candidate_attribute_signals: string[];
  conflicts: Array<{ conflict_code: string; severity: string; description: string; evidence_refs: string[] }>;
}

export interface AccountEntityResolutionResponse {
  account_id: string;
  total_counterparties: number;
  classification_counts: Record<string, number>;
  mean_confidence: number;
  unresolved_ratio: number;
  entities: CounterpartyEntityProfile[];
  entity_merging_policy: string;
  visibility_caveat: string;
}

export interface MoneyFlowTraceResponse {
  seed_account_id: string;
  direction: string;
  max_hops: number;
  window_hours: number;
  min_amount: number;
  index_available: boolean;
  reconciliation: {
    window_hours: number;
    min_amount_filter: number;
    total_gross_inflow: number;
    total_gross_outflow: number;
    net_flow: number;
    negative_postings_isolated_count: number;
    traced_outbound_volume: number;
    observed_internal_volume: number;
    external_or_unresolved_terminal_volume: number;
    reconciliation_ratio: number;
  };
  attribution_counts: Record<string, number>;
  paths: Array<{
    path_id: string;
    direction: string;
    attribution_status: 'OBSERVED_PATH' | 'AMOUNT_COMPATIBLE_PATH' | 'ESTIMATED_FLOW' | 'AMBIGUOUS_FLOW';
    hop_count: number;
    path_nodes: string[];
    hops: Array<{
      hop_index: number;
      source_id: string;
      target_id: string;
      source_classification: string;
      target_classification: string;
      txn_count: number;
      gross_amount: number;
      negative_postings_count: number;
      first_ts: string;
      last_ts: string;
      supporting_txn_ids: string[];
      channel: string | null;
      downstream_observable: boolean;
    }>;
    path_min_amount: number;
    estimated_flow_share_pct: number | null;
    time_span_hours: number;
    fungibility_note: string;
    terminal_visibility_gap: string | null;
  }>;
  fungibility_disclaimer: string;
}

export interface EvidenceConflictItem {
  conflict_id: string;
  component_a: string;
  component_b: string;
  conflict_type: string;
  severity: string;
  summary: string;
  recommended_action_id: string | null;
}

export interface InvestigationPackageResponse {
  account_id: string;
  account_status: string;
  split: string;
  gbdt_risk_score: number;
  gbdt_risk_tier: string;
  transformer_research_score: number | null;
  transformer_research_disclaimer: string;
  prioritization: {
    account_id: string;
    priority_tier: string;
    policy_version: string;
    triggered_rules: string[];
    explanation: string;
    dimensions: Record<string, unknown>;
    uncertainty_reasons: string[];
    recommended_next_action: string | null;
    non_coercive_notice: string;
  };
  evidence_conflicts: EvidenceConflictItem[];
  active_case_id: string | null;
  active_case_status: string | null;
  investigation_limitations: string[];
}

export type CaseStatus = 'NEW' | 'UNDER_REVIEW' | 'VERIFICATION_REQUIRED' | 'ESCALATED' | 'CLOSED' | 'REOPENED';
export type CaseDisposition =
  | 'FIU_IND_STR_RECOMMENDED'
  | 'ENHANCED_MONITORING'
  | 'FALSE_POSITIVE'
  | 'CLEARED'
  | 'UNRESOLVED_DATA_GAP';

export interface CaseSummary {
  case_id: string;
  account_id: string;
  case_status: CaseStatus;
  disposition: CaseDisposition | null;
  priority_tier: string;
  assigned_to: string | null;
  created_by: string;
  policy_version: string;
  model_version: string;
  risk_score_snapshot: number | null;
  summary: string | null;
  created_at: string;
  updated_at: string;
}

export interface CaseDetail extends CaseSummary {
  notes: Array<{
    note_id: string;
    case_id: string;
    author_id: string;
    author_username: string;
    author_role: string;
    note_type: string;
    content: string;
    evidence_refs: string[];
    created_at: string;
  }>;
  verification_tasks: Array<{
    task_id: string;
    case_id: string;
    action_id: string;
    action_type: string;
    owner_role: string;
    priority: string;
    status: string;
    resolution_note: string | null;
    updated_by: string | null;
    updated_at: string;
  }>;
  replay_snapshots: Array<{
    snapshot_id: string;
    model_version: string;
    input_features_hash: string;
    dataset_snapshot_id: string;
    temporal_cutoff: string;
    policy_version: string;
    created_at: string;
  }>;
}

export interface MonitoringObservatoryResponse {
  report_available: boolean;
  generated_at_utc: string | null;
  reference_window: string;
  comparison_window: string;
  overall_status: string;
  metrics: Array<{
    dimension: string;
    feature_or_metric: string;
    psi: number | null;
    ks_statistic: number | null;
    ks_pvalue: number | null;
    js_divergence: number | null;
    threshold_psi: number;
    status: string;
  }>;
  prediction_distribution: {
    bins?: Array<{ bucket: string; reference_pct: number; current_pct: number }>;
  };
  data_quality_summary: Record<string, number>;
  motif_monitoring: Record<string, unknown>;
  graph_monitoring: Record<string, unknown>;
  alerts: Array<{
    alert_id: string;
    dimension: string;
    metric_name: string;
    metric_value: number;
    threshold_value: number;
    severity: string;
    window_label: string;
    message: string;
    acknowledged: boolean;
    acknowledged_by: string | null;
    created_at: string;
  }>;
  drift_disclaimer: string;
}
