import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import cytoscape from 'cytoscape';
import {
  ChevronDown,
  ChevronUp,
  Download,
  ExternalLink,
  Filter,
  GitBranch,
  Layers,
  Maximize2,
  Minus,
  Network,
  PanelLeftClose,
  PanelLeftOpen,
  PanelRightClose,
  PanelRightOpen,
  Pin,
  PinOff,
  Plus,
  RefreshCw,
  Route,
  Search,
  Share2,
  Sparkles,
  X,
} from 'lucide-react';
import { operationsApi } from '../../services/operationsApi';
import type { GraphEdgeDetail, GraphNodeDetail } from '../../types';
import {
  formatINR,
  formatObservedTimestamp,
  getStatusBadgeClasses,
  mapTierToOperationalStatus,
} from '../../utils/confidentiality';
import { useWorkspaceStore } from '../../stores/workspace-store';
import { communityColor, ENTITY_NODE_ICONS } from './graphIcons';
import { GraphMinimap } from './GraphMinimap';

export type GraphLayoutKey = 'force' | 'radial' | 'hierarchical' | 'community' | 'ego' | 'timeline';

interface NetworkWorkspaceProps {
  seedAccountId: string;
  embedded?: boolean;
  onChangeSeed?: (accountId: string) => void;
}

interface SelectedNodeView {
  id: string;
  label: string;
  entityType: string;
  resolutionStatus: string;
  operationalStatus: string;
  isSeed: boolean;
  degree: number;
  inDegree: number;
  outDegree: number;
  totalInflow: number;
  totalOutflow: number;
  communityId: number | null;
  linkedAccountCount: number | null;
  pinned: boolean;
  extraMeta?: Record<string, string | number | boolean | null>;
}

interface SelectedEdgeView {
  id: string;
  source: string;
  target: string;
  relationship: string;
  grossAmount: number;
  grossTxnCount: number;
  primaryChannel: string;
  firstTs: string;
  lastTs: string;
  firstTxnId: string;
  lastTxnId: string;
  resolutionStatus: string;
  provenance: string;
}

const ENTITY_FILTER_OPTIONS = [
  { key: 'ACCOUNT', label: 'Bank Account', color: '#10b981' },
  { key: 'PERSON', label: 'Customer / Person', color: '#38bdf8' },
  { key: 'BRANCH', label: 'Branch', color: '#f59e0b' },
  { key: 'EXTERNAL_COUNTERPARTY', label: 'External Counterparty', color: '#60a5fa' },
  { key: 'FOREIGN_COUNTERPARTY', label: 'Foreign Counterparty', color: '#a78bfa' },
  { key: 'UNRESOLVED_ACCOUNT_ENDPOINT', label: 'Unresolved Endpoint', color: '#fbbf24' },
];

const RELATIONSHIP_FILTER_OPTIONS = [
  'TRANSFERS_TO',
  'OWNS',
  'REGISTERED_WITH',
  'SHARES_CUSTOMER_IDENTITY',
];

const LAYOUT_LABELS: Array<{ key: GraphLayoutKey; label: string }> = [
  { key: 'force', label: 'Force Network' },
  { key: 'radial', label: 'Radial' },
  { key: 'hierarchical', label: 'Hierarchy Flow' },
  { key: 'community', label: 'Communities' },
  { key: 'ego', label: 'Ego Network' },
  { key: 'timeline', label: 'Timeline' },
];

export const NetworkWorkspace: React.FC<NetworkWorkspaceProps> = ({
  seedAccountId,
  embedded = false,
  onChangeSeed,
}) => {
  const navigate = useNavigate();
  const { setActiveAccountId, pushToast } = useWorkspaceStore();

  // Server query controls
  const [hops, setHops] = useState<number>(2);
  const [maxNodes, setMaxNodes] = useState<number>(120);
  const [startTs, setStartTs] = useState<string>('');
  const [endTs, setEndTs] = useState<string>('');

  // Layout & panel collapse state
  const [layoutKey, setLayoutKey] = useState<GraphLayoutKey>('force');
  const [leftOpen, setLeftOpen] = useState<boolean>(!embedded);
  const [rightOpen, setRightOpen] = useState<boolean>(!embedded);
  const [bottomOpen, setBottomOpen] = useState<boolean>(!embedded);
  const [rightTab, setRightTab] = useState<'inspector' | 'communities' | 'paths'>('inspector');

  // Interactive visual filters
  const [nodeSearch, setNodeSearch] = useState<string>('');
  const [enabledTypes, setEnabledTypes] = useState<Set<string>>(
    () => new Set(ENTITY_FILTER_OPTIONS.map((o) => o.key))
  );
  const [enabledRels, setEnabledRels] = useState<Set<string>>(() => new Set(RELATIONSHIP_FILTER_OPTIONS));
  const [channelFilter, setChannelFilter] = useState<string>('ALL');
  const [minAmount, setMinAmount] = useState<number>(0);
  const [hideIsolated, setHideIsolated] = useState<boolean>(false);
  const [isolatedCommunityId, setIsolatedCommunityId] = useState<number | null>(null);

  // Selection & Cytoscape state
  const [selectedNode, setSelectedNode] = useState<SelectedNodeView | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<SelectedEdgeView | null>(null);
  const [selectedCount, setSelectedCount] = useState<number>(0);
  const [pinnedIds, setPinnedIds] = useState<Set<string>>(() => new Set());
  const [tracedPathNodes, setTracedPathNodes] = useState<string[]>([]);
  const [cyRevision, setCyRevision] = useState<number>(0);
  const [accountJumpInput, setAccountJumpInput] = useState<string>(seedAccountId);

  const containerRef = useRef<HTMLDivElement | null>(null);
  const cyRef = useRef<cytoscape.Core | null>(null);

  useEffect(() => {
    setAccountJumpInput(seedAccountId);
    setIsolatedCommunityId(null);
    setTracedPathNodes([]);
    setSelectedEdge(null);
  }, [seedAccountId]);

  const {
    data: graphData,
    isLoading,
    isFetching,
    error,
    refetch,
  } = useQuery({
    queryKey: ['graph-intelligence', seedAccountId, hops, maxNodes, startTs, endTs],
    queryFn: ({ signal }) =>
      operationsApi.getAccountGraphIntelligence(
        seedAccountId,
        {
          hops,
          max_nodes: maxNodes,
          ...(startTs ? { start_ts: startTs } : {}),
          ...(endTs ? { end_ts: endTs } : {}),
        },
        signal
      ),
    staleTime: 60000,
    enabled: Boolean(seedAccountId),
  });

  const { data: contextEntities } = useQuery({
    queryKey: ['account-context-entities', seedAccountId],
    queryFn: ({ signal }) => operationsApi.getAccountContextEntities(seedAccountId, signal),
    staleTime: 60000,
    enabled: Boolean(seedAccountId),
  });

  // Derive distinct channels for filtering
  const availableChannels = useMemo(() => {
    const s = new Set<string>();
    (graphData?.edges || []).forEach((e) => {
      if (e.primary_channel) s.add(e.primary_channel);
    });
    return Array.from(s).sort();
  }, [graphData]);

  // Assemble unified graph elements (real transactions + real customer/branch/sibling entities, ZERO ML scores!)
  const builtGraph = useMemo(() => {
    if (!graphData) return { elements: [], nodeMap: new Map<string, SelectedNodeView>(), edgeMap: new Map<string, SelectedEdgeView>() };

    const nodeMap = new Map<string, SelectedNodeView>();
    const edgeMap = new Map<string, SelectedEdgeView>();
    const elements: cytoscape.ElementDefinition[] = [];

    // 1. Transaction network nodes
    graphData.nodes.forEach((n: GraphNodeDetail) => {
      const entityType = n.node_type || 'EXTERNAL_COUNTERPARTY';
      const opStatus = mapTierToOperationalStatus(n.risk_tier);
      const view: SelectedNodeView = {
        id: n.id,
        label: n.label || n.id,
        entityType,
        resolutionStatus: n.resolution_status || 'UNRESOLVED',
        operationalStatus: opStatus,
        isSeed: n.is_seed_account || n.id === seedAccountId,
        degree: n.degree,
        inDegree: n.in_degree,
        outDegree: n.out_degree,
        totalInflow: n.total_inflow,
        totalOutflow: n.total_outflow,
        communityId: n.community_id,
        linkedAccountCount: n.linked_account_count,
        pinned: pinnedIds.has(n.id),
      };
      nodeMap.set(n.id, view);
      elements.push({
        group: 'nodes',
        data: {
          id: n.id,
          label: n.label || n.id,
          entity_type: entityType,
          is_seed: view.isSeed,
          operational_status: opStatus,
          needs_review: opStatus === 'Investigation required' || opStatus === 'Flagged for review',
          community_id: n.community_id ?? -1,
          community_color: communityColor(n.community_id),
          degree: Math.max(1, n.degree || 1),
          total_volume: (n.total_inflow || 0) + (n.total_outflow || 0),
          icon: view.isSeed
            ? ENTITY_NODE_ICONS.SEED_ACCOUNT
            : ENTITY_NODE_ICONS[entityType] || ENTITY_NODE_ICONS.EXTERNAL_COUNTERPARTY,
          first_ts: '',
        },
      });
    });

    // 2. Genuine Customer (Person), Branch, and Co-Customer Sibling Accounts from AccountStore
    if (contextEntities && nodeMap.has(seedAccountId)) {
      const cust = contextEntities.customer;
      if (cust && !nodeMap.has(cust.entity_id)) {
        nodeMap.set(cust.entity_id, {
          id: cust.entity_id,
          label: cust.label,
          entityType: 'PERSON',
          resolutionStatus: 'VERIFIED_CUSTOMER_RECORD',
          operationalStatus: 'Observed entity',
          isSeed: false,
          degree: 1 + contextEntities.sibling_accounts.length,
          inDegree: 0,
          outDegree: 1 + contextEntities.sibling_accounts.length,
          totalInflow: 0,
          totalOutflow: 0,
          communityId: nodeMap.get(seedAccountId)?.communityId ?? 0,
          linkedAccountCount: 1 + contextEntities.sibling_accounts.length,
          pinned: pinnedIds.has(cust.entity_id),
          extraMeta: {
            'Masked Phone': cust.masked_phone,
            'Masked Address': cust.masked_address,
            'PAN Verified': cust.pan_available ? 'Yes' : 'No',
            'Aadhaar Verified': cust.aadhaar_available ? 'Yes' : 'No',
            'Source Table': cust.source_table,
          },
        });
        elements.push({
          group: 'nodes',
          data: {
            id: cust.entity_id,
            label: cust.label,
            entity_type: 'PERSON',
            is_seed: false,
            operational_status: 'Observed entity',
            needs_review: false,
            community_id: nodeMap.get(seedAccountId)?.communityId ?? 0,
            community_color: '#38bdf8',
            degree: 2,
            total_volume: 0,
            icon: ENTITY_NODE_ICONS.PERSON,
            first_ts: '',
          },
        });
        const ownEdgeId = `OWNS::${cust.entity_id}->${seedAccountId}`;
        edgeMap.set(ownEdgeId, {
          id: ownEdgeId,
          source: cust.entity_id,
          target: seedAccountId,
          relationship: 'OWNS',
          grossAmount: 0,
          grossTxnCount: 0,
          primaryChannel: 'KYC_LINKAGE',
          firstTs: '',
          lastTs: '',
          firstTxnId: 'N/A',
          lastTxnId: 'N/A',
          resolutionStatus: 'VERIFIED_CUSTOMER_RECORD',
          provenance: cust.source_table,
        });
        elements.push({
          group: 'edges',
          data: {
            id: ownEdgeId,
            source: cust.entity_id,
            target: seedAccountId,
            relationship: 'OWNS',
            edge_label: 'OWNS',
            gross_amount: 0,
            gross_txn_count: 0,
            channel: 'KYC_LINKAGE',
            line_width: 1.8,
            first_ts: '',
          },
        });
      }

      const br = contextEntities.branch;
      if (br && !nodeMap.has(br.entity_id)) {
        nodeMap.set(br.entity_id, {
          id: br.entity_id,
          label: br.label,
          entityType: 'BRANCH',
          resolutionStatus: 'VERIFIED_BRANCH_RECORD',
          operationalStatus: 'Observed entity',
          isSeed: false,
          degree: 1,
          inDegree: 1,
          outDegree: 0,
          totalInflow: 0,
          totalOutflow: 0,
          communityId: nodeMap.get(seedAccountId)?.communityId ?? 0,
          linkedAccountCount: null,
          pinned: pinnedIds.has(br.entity_id),
          extraMeta: {
            City: br.city || '—',
            State: br.state || '—',
            'Branch Type': br.branch_type || '—',
            'Source Table': br.source_table,
          },
        });
        elements.push({
          group: 'nodes',
          data: {
            id: br.entity_id,
            label: br.label,
            entity_type: 'BRANCH',
            is_seed: false,
            operational_status: 'Observed entity',
            needs_review: false,
            community_id: nodeMap.get(seedAccountId)?.communityId ?? 0,
            community_color: '#f59e0b',
            degree: 2,
            total_volume: 0,
            icon: ENTITY_NODE_ICONS.BRANCH,
            first_ts: '',
          },
        });
        const brEdgeId = `REG::${seedAccountId}->${br.entity_id}`;
        edgeMap.set(brEdgeId, {
          id: brEdgeId,
          source: seedAccountId,
          target: br.entity_id,
          relationship: 'REGISTERED_WITH',
          grossAmount: 0,
          grossTxnCount: 0,
          primaryChannel: 'BRANCH_CORE',
          firstTs: '',
          lastTs: '',
          firstTxnId: 'N/A',
          lastTxnId: 'N/A',
          resolutionStatus: 'VERIFIED_BRANCH_RECORD',
          provenance: br.source_table,
        });
        elements.push({
          group: 'edges',
          data: {
            id: brEdgeId,
            source: seedAccountId,
            target: br.entity_id,
            relationship: 'REGISTERED_WITH',
            edge_label: 'REGISTERED_WITH',
            gross_amount: 0,
            gross_txn_count: 0,
            channel: 'BRANCH_CORE',
            line_width: 1.4,
            first_ts: '',
          },
        });
      }

      // Sibling accounts sharing verified customer_id
      contextEntities.sibling_accounts.forEach((sib) => {
        if (!nodeMap.has(sib.account_id)) {
          nodeMap.set(sib.account_id, {
            id: sib.account_id,
            label: sib.account_id,
            entityType: 'ACCOUNT',
            resolutionStatus: 'VERIFIED_INTERNAL_ACCOUNT',
            operationalStatus: sib.operational_status,
            isSeed: false,
            degree: 1,
            inDegree: 1,
            outDegree: 0,
            totalInflow: 0,
            totalOutflow: 0,
            communityId: nodeMap.get(seedAccountId)?.communityId ?? 0,
            linkedAccountCount: null,
            pinned: pinnedIds.has(sib.account_id),
          });
          elements.push({
            group: 'nodes',
            data: {
              id: sib.account_id,
              label: sib.account_id,
              entity_type: 'ACCOUNT',
              is_seed: false,
              operational_status: sib.operational_status,
              needs_review:
                sib.operational_status === 'Investigation required' ||
                sib.operational_status === 'Flagged for review',
              community_id: nodeMap.get(seedAccountId)?.communityId ?? 0,
              community_color: '#10b981',
              degree: 2,
              total_volume: 0,
              icon: ENTITY_NODE_ICONS.ACCOUNT,
              first_ts: '',
            },
          });
        }
        const sibEdgeId = `SIB::${seedAccountId}->${sib.account_id}`;
        edgeMap.set(sibEdgeId, {
          id: sibEdgeId,
          source: seedAccountId,
          target: sib.account_id,
          relationship: 'SHARES_CUSTOMER_IDENTITY',
          grossAmount: 0,
          grossTxnCount: 0,
          primaryChannel: 'CUSTOMER_ID',
          firstTs: '',
          lastTs: '',
          firstTxnId: 'N/A',
          lastTxnId: 'N/A',
          resolutionStatus: 'VERIFIED_CUSTOMER_RECORD',
          provenance: 'data/serving/account_dimension.parquet',
        });
        elements.push({
          group: 'edges',
          data: {
            id: sibEdgeId,
            source: seedAccountId,
            target: sib.account_id,
            relationship: 'SHARES_CUSTOMER_IDENTITY',
            edge_label: 'SHARES_CUSTOMER_IDENTITY',
            gross_amount: 0,
            gross_txn_count: 0,
            channel: 'CUSTOMER_ID',
            line_width: 2.0,
            first_ts: '',
          },
        });
      });
    }

    // 3. Transaction edges (strict source -> target direction preserved from backend!)
    const earliestNodeTs = new Map<string, string>();
    graphData.edges.forEach((e: GraphEdgeDetail) => {
      if (!nodeMap.has(e.source) || !nodeMap.has(e.target)) return;
      const logWidth = Math.min(6.5, Math.max(1.1, Math.log10(Math.max(e.gross_amount, 10)) - 1.5));
      const edgeView: SelectedEdgeView = {
        id: e.id,
        source: e.source,
        target: e.target,
        relationship: 'TRANSFERS_TO',
        grossAmount: e.gross_amount,
        grossTxnCount: e.gross_txn_count,
        primaryChannel: e.primary_channel || 'UNSPECIFIED',
        firstTs: e.first_ts,
        lastTs: e.last_ts,
        firstTxnId: e.first_txn_id,
        lastTxnId: e.last_txn_id,
        resolutionStatus: e.resolution_status,
        provenance: 'data/graph_v1/edges.parquet',
      };
      edgeMap.set(e.id, edgeView);

      for (const nid of [e.source, e.target]) {
        const cur = earliestNodeTs.get(nid);
        if (!cur || (e.first_ts && e.first_ts < cur)) {
          earliestNodeTs.set(nid, e.first_ts);
        }
      }

      elements.push({
        group: 'edges',
        data: {
          id: e.id,
          source: e.source,
          target: e.target,
          relationship: 'TRANSFERS_TO',
          edge_label: e.gross_amount >= 1000 ? `${e.primary_channel || 'TXN'} · ${formatINR(e.gross_amount)}` : '',
          gross_amount: e.gross_amount,
          gross_txn_count: e.gross_txn_count,
          channel: e.primary_channel || 'UNSPECIFIED',
          line_width: logWidth,
          first_ts: e.first_ts || '',
          is_seed_edge: e.source === seedAccountId || e.target === seedAccountId,
        },
      });
    });

    // Attach earliest_ts to nodes for timeline layout
    elements.forEach((el) => {
      if (el.group === 'nodes' && el.data.id) {
        el.data.first_ts = earliestNodeTs.get(el.data.id) || '';
      }
    });

    return { elements, nodeMap, edgeMap };
  }, [graphData, contextEntities, seedAccountId, pinnedIds]);

  // Compute deterministic layout configuration for all 6 supported layouts
  const runLayout = useCallback(
    (cy: cytoscape.Core, key: GraphLayoutKey) => {
      const visible = cy.elements(':visible');
      if (visible.length === 0) return;

      if (key === 'force') {
        visible
          .layout({
            name: 'cose',
            animate: true,
            animationDuration: 420,
            nodeRepulsion: () => 11000,
            idealEdgeLength: (edge: cytoscape.EdgeSingular) =>
              edge.data('relationship') === 'TRANSFERS_TO' ? 115 : 85,
            edgeElasticity: () => 90,
            gravity: 0.45,
            numIter: 450,
            fit: true,
            padding: 46,
          } as cytoscape.CoseLayoutOptions)
          .run();
        return;
      }

      if (key === 'radial') {
        visible
          .layout({
            name: 'concentric',
            animate: true,
            animationDuration: 380,
            fit: true,
            padding: 46,
            minNodeSpacing: 34,
            concentric: (node: cytoscape.NodeSingular) => {
              if (node.data('is_seed')) return 1000;
              return Number(node.data('degree') || 1) * 10;
            },
            levelWidth: () => 25,
          })
          .run();
        return;
      }

      if (key === 'hierarchical') {
        visible
          .layout({
            name: 'breadthfirst',
            directed: true,
            roots: [seedAccountId],
            spacingFactor: 1.35,
            animate: true,
            animationDuration: 380,
            fit: true,
            padding: 48,
          })
          .run();
        return;
      }

      if (key === 'community') {
        // Group nodes by Louvain community_id into distinct visual clusters (Semantic Scholar / Ref 3 style)
        const groups = new Map<number, cytoscape.NodeSingular[]>();
        visible.nodes().forEach((n) => {
          const cid = Number(n.data('community_id') ?? -1);
          const list = groups.get(cid) || [];
          list.push(n);
          groups.set(cid, list);
        });
        const sortedGroups = Array.from(groups.entries()).sort((a, b) => b[1].length - a[1].length);
        const positions: Record<string, { x: number; y: number }> = {};
        const clusterCount = Math.max(1, sortedGroups.length);
        sortedGroups.forEach(([, members], idx) => {
          const ringRadius = idx === 0 ? 0 : 280 + Math.floor((idx - 1) / 6) * 230;
          const angle = idx === 0 ? 0 : ((idx - 1) / Math.max(1, Math.min(6, clusterCount - 1))) * Math.PI * 2;
          const cx = Math.cos(angle) * ringRadius;
          const cyPos = Math.sin(angle) * ringRadius;
          members.forEach((m, mi) => {
            const subR = members.length === 1 ? 0 : 38 + Math.sqrt(mi + 1) * 30;
            const subA = mi * 2.39996; // Golden angle spiral packing
            positions[m.id()] = {
              x: cx + Math.cos(subA) * subR,
              y: cyPos + Math.sin(subA) * subR,
            };
          });
        });
        visible
          .layout({
            name: 'preset',
            positions,
            animate: true,
            animationDuration: 420,
            fit: true,
            padding: 50,
          })
          .run();
        return;
      }

      if (key === 'ego') {
        // Pin seed node dead-center; 1-hop ring; 2-hop outer ring
        const seedNode = cy.getElementById(seedAccountId);
        const hop1 = seedNode.neighborhood().nodes(':visible');
        const hop1Ids = new Set(hop1.map((n) => n.id()));
        const hop2: cytoscape.NodeSingular[] = [];
        visible.nodes().forEach((n) => {
          if (n.id() !== seedAccountId && !hop1Ids.has(n.id())) hop2.push(n);
        });
        const positions: Record<string, { x: number; y: number }> = {};
        positions[seedAccountId] = { x: 0, y: 0 };
        hop1.forEach((n, idx) => {
          const a = (idx / Math.max(1, hop1.length)) * Math.PI * 2;
          positions[n.id()] = { x: Math.cos(a) * 210, y: Math.sin(a) * 210 };
        });
        hop2.forEach((n, idx) => {
          const a = (idx / Math.max(1, hop2.length)) * Math.PI * 2;
          positions[n.id()] = { x: Math.cos(a) * 410, y: Math.sin(a) * 410 };
        });
        visible
          .layout({
            name: 'preset',
            positions,
            animate: true,
            animationDuration: 400,
            fit: true,
            padding: 50,
          })
          .run();
        return;
      }

      if (key === 'timeline') {
        // Chronological X-axis by earliest observed relationship timestamp
        const nodes = visible.nodes().toArray();
        const tsValues = nodes
          .map((n) => Date.parse(String(n.data('first_ts') || '')))
          .filter((v) => !Number.isNaN(v));
        const minT = tsValues.length ? Math.min(...tsValues) : 0;
        const maxT = tsValues.length ? Math.max(...tsValues) : 1;
        const span = Math.max(1, maxT - minT);

        const laneOffset: Record<string, number> = {
          PERSON: -220,
          BRANCH: -160,
          ACCOUNT: 0,
          EXTERNAL_COUNTERPARTY: 140,
          FOREIGN_COUNTERPARTY: 230,
          UNRESOLVED_ACCOUNT_ENDPOINT: 310,
        };
        const laneCounts: Record<string, number> = {};
        const positions: Record<string, { x: number; y: number }> = {};

        nodes.forEach((n) => {
          const t = Date.parse(String(n.data('first_ts') || ''));
          const xNorm = Number.isNaN(t) ? 0.5 : (t - minT) / span;
          const et = String(n.data('entity_type') || 'EXTERNAL_COUNTERPARTY');
          const c = (laneCounts[et] || 0) + 1;
          laneCounts[et] = c;
          const jitter = ((c % 5) - 2) * 26;
          positions[n.id()] = {
            x: n.data('is_seed') ? 450 : xNorm * 950,
            y: n.data('is_seed') ? 0 : (laneOffset[et] ?? 120) + jitter,
          };
        });
        visible
          .layout({
            name: 'preset',
            positions,
            animate: true,
            animationDuration: 420,
            fit: true,
            padding: 52,
          })
          .run();
      }
    },
    [seedAccountId]
  );

  // Initialize / rebuild Cytoscape graph on data load
  useEffect(() => {
    if (!containerRef.current || builtGraph.elements.length === 0) return;

    if (cyRef.current) {
      cyRef.current.destroy();
      cyRef.current = null;
    }

    const cy = cytoscape({
      container: containerRef.current,
      elements: builtGraph.elements,
      minZoom: 0.18,
      maxZoom: 3.4,
      wheelSensitivity: 0.28,
      boxSelectionEnabled: true,
      style: [
        {
          selector: 'node',
          style: {
            'background-color': '#101a2b',
            'background-image': 'data(icon)',
            'background-width': '58%',
            'background-height': '58%',
            'background-fit': 'none',
            'border-width': 2,
            'border-color': 'data(community_color)',
            width: 'mapData(degree, 1, 28, 28, 52)',
            height: 'mapData(degree, 1, 28, 28, 52)',
            label: 'data(label)',
            color: '#d8dee9',
            'font-family': 'Space Mono, monospace',
            'font-size': 9.5,
            'text-valign': 'bottom',
            'text-margin-y': 5,
            'text-background-color': '#000710',
            'text-background-opacity': 0.78,
            'text-background-padding': '2px',
            'text-max-width': '105px',
            'text-wrap': 'ellipsis',
            'min-zoomed-font-size': 7,
          },
        },
        {
          selector: 'node[entity_type = "ACCOUNT"]',
          style: {
            shape: 'round-rectangle',
            'background-color': '#0f2420',
            'border-color': '#10b981',
          },
        },
        {
          selector: 'node[entity_type = "PERSON"]',
          style: {
            shape: 'ellipse',
            'background-color': '#0f2338',
            'border-color': '#38bdf8',
            width: 40,
            height: 40,
          },
        },
        {
          selector: 'node[entity_type = "BRANCH"]',
          style: {
            shape: 'hexagon',
            'background-color': '#271f0e',
            'border-color': '#f59e0b',
            width: 38,
            height: 38,
          },
        },
        {
          selector: 'node[entity_type = "FOREIGN_COUNTERPARTY"]',
          style: {
            shape: 'octagon',
            'background-color': '#1e1633',
            'border-color': '#a78bfa',
          },
        },
        {
          selector: 'node[entity_type = "UNRESOLVED_ACCOUNT_ENDPOINT"]',
          style: {
            shape: 'ellipse',
            'background-color': '#231c0d',
            'border-color': '#fbbf24',
            'border-style': 'dashed',
          },
        },
        {
          selector: 'node[?needs_review]',
          style: {
            'border-color': '#ff5900',
            'border-width': 2.6,
          },
        },
        {
          selector: 'node[?is_seed]',
          style: {
            shape: 'round-rectangle',
            'background-color': '#2b1008',
            'border-color': '#ff3d00',
            'border-width': 4,
            width: 56,
            height: 56,
            color: '#fcfcfd',
            'font-size': 11,
            'font-weight': 'bold',
            'overlay-color': '#ff3d00',
            'overlay-opacity': 0.14,
            'overlay-padding': 8,
            'z-index': 999,
          },
        },
        {
          selector: 'node:selected',
          style: {
            'border-color': '#ff3d00',
            'border-width': 3.5,
            'overlay-color': '#ff3d00',
            'overlay-opacity': 0.2,
            'overlay-padding': 6,
          },
        },
        {
          selector: 'edge',
          style: {
            width: 'data(line_width)',
            'line-color': '#30435f',
            'target-arrow-color': '#49648a',
            'target-arrow-shape': 'triangle',
            'arrow-scale': 0.9,
            'curve-style': 'bezier',
            opacity: 0.72,
            'font-family': 'Space Mono, monospace',
            'font-size': 8,
            color: '#94a3b8',
            'text-rotation': 'autorotate',
            'text-background-color': '#000710',
            'text-background-opacity': 0.8,
            'text-background-padding': '2px',
          },
        },
        {
          selector: 'edge[?is_seed_edge]',
          style: {
            'line-color': '#4c6d99',
            'target-arrow-color': '#648dc2',
            opacity: 0.88,
            label: 'data(edge_label)',
            'min-zoomed-font-size': 7,
          },
        },
        {
          selector: 'edge[relationship = "OWNS"]',
          style: {
            'line-color': '#38bdf8',
            'target-arrow-color': '#38bdf8',
            'line-style': 'dashed',
            label: 'OWNS',
            color: '#7dd3fc',
          },
        },
        {
          selector: 'edge[relationship = "REGISTERED_WITH"]',
          style: {
            'line-color': '#f59e0b',
            'target-arrow-color': '#f59e0b',
            'line-style': 'dotted',
            label: 'REGISTERED_WITH',
            color: '#fcd34d',
          },
        },
        {
          selector: 'edge[relationship = "SHARES_CUSTOMER_IDENTITY"]',
          style: {
            'line-color': '#ff5900',
            'target-arrow-color': '#ff5900',
            'line-style': 'dashed',
            label: 'SHARES_IDENTITY',
            color: '#ff8b66',
          },
        },
        {
          selector: 'edge:selected',
          style: {
            'line-color': '#ff3d00',
            'target-arrow-color': '#ff3d00',
            width: 3.8,
            opacity: 1,
            label: 'data(edge_label)',
            color: '#fcfcfd',
            'z-index': 999,
          },
        },
        {
          selector: '.dimmed',
          style: {
            opacity: 0.14,
          },
        },
        {
          selector: '.highlighted-path',
          style: {
            'line-color': '#ff3d00',
            'target-arrow-color': '#ff3d00',
            'border-color': '#ff3d00',
            'border-width': 3.5,
            opacity: 1,
            'z-index': 999,
          },
        },
      ],
    });

    cy.on('tap', 'node', (evt) => {
      const nid = evt.target.id();
      const info = builtGraph.nodeMap.get(nid) || null;
      setSelectedNode(info ? { ...info, pinned: evt.target.locked() } : null);
      setSelectedEdge(null);
      setRightTab('inspector');
      setRightOpen(true);
      setSelectedCount(cy.nodes(':selected').length);
    });

    cy.on('tap', 'edge', (evt) => {
      const eid = evt.target.id();
      const info = builtGraph.edgeMap.get(eid) || null;
      setSelectedEdge(info);
      setSelectedNode(null);
      setRightTab('inspector');
      setRightOpen(true);
    });

    cy.on('tap', (evt) => {
      if (evt.target === cy) {
        cy.elements().removeClass('dimmed highlighted-path');
        setTracedPathNodes([]);
        setSelectedCount(0);
      }
    });

    cy.on('select unselect', () => {
      setSelectedCount(cy.nodes(':selected').length);
    });

    cyRef.current = cy;
    // Select seed node by default in inspector
    const seedView = builtGraph.nodeMap.get(seedAccountId) || null;
    setSelectedNode(seedView);

    runLayout(cy, layoutKey);
    setCyRevision((r) => r + 1);

    return () => {
      cy.destroy();
      cyRef.current = null;
    };
  }, [builtGraph, seedAccountId]);

  // Apply client-side visual filters without destroying positions
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;

    cy.batch(() => {
      cy.nodes().forEach((n) => {
        const et = String(n.data('entity_type') || 'EXTERNAL_COUNTERPARTY');
        const cid = Number(n.data('community_id') ?? -1);
        const keepSeed = Boolean(n.data('is_seed'));
        const typeOk = keepSeed || enabledTypes.has(et);
        const commOk = isolatedCommunityId === null || keepSeed || cid === isolatedCommunityId;
        if (typeOk && commOk) n.style('display', 'element');
        else n.style('display', 'none');
      });

      cy.edges().forEach((e) => {
        const rel = String(e.data('relationship') || 'TRANSFERS_TO');
        const ch = String(e.data('channel') || 'UNSPECIFIED');
        const amt = Number(e.data('gross_amount') || 0);
        const endpointsVisible =
          e.source().style('display') !== 'none' && e.target().style('display') !== 'none';
        const relOk = enabledRels.has(rel);
        const chOk = rel !== 'TRANSFERS_TO' || channelFilter === 'ALL' || ch === channelFilter;
        const amtOk = rel !== 'TRANSFERS_TO' || amt >= minAmount;
        if (endpointsVisible && relOk && chOk && amtOk) e.style('display', 'element');
        else e.style('display', 'none');
      });

      if (hideIsolated) {
        cy.nodes(':visible').forEach((n) => {
          if (!n.data('is_seed') && n.connectedEdges(':visible').length === 0) {
            n.style('display', 'none');
          }
        });
      }
    });
    setCyRevision((r) => r + 1);
  }, [enabledTypes, enabledRels, channelFilter, minAmount, hideIsolated, isolatedCommunityId]);

  // Re-run layout when layout mode changes
  const handleLayoutSwitch = (next: GraphLayoutKey) => {
    setLayoutKey(next);
    if (cyRef.current) {
      runLayout(cyRef.current, next);
      setCyRevision((r) => r + 1);
    }
  };

  // Search node inside current graph
  const handleGraphSearch = (query: string) => {
    setNodeSearch(query);
    const cy = cyRef.current;
    if (!cy) return;
    cy.elements().removeClass('dimmed highlighted-path');
    if (!query.trim()) return;
    const q = query.trim().toLowerCase();
    const matches = cy.nodes(':visible').filter((n) => {
      const id = n.id().toLowerCase();
      const lbl = String(n.data('label') || '').toLowerCase();
      return id.includes(q) || lbl.includes(q);
    });
    if (matches.length > 0) {
      cy.elements().addClass('dimmed');
      matches.removeClass('dimmed').addClass('highlighted-path');
      matches.connectedEdges().removeClass('dimmed');
      cy.animate({ center: { eles: matches.first() }, zoom: Math.max(cy.zoom(), 1.15) }, { duration: 280 });
      const firstId = matches.first().id();
      const view = builtGraph.nodeMap.get(firstId);
      if (view) setSelectedNode(view);
    }
  };

  // Trace shortest path from seed account to selected node
  const handleTracePath = (targetId: string) => {
    const cy = cyRef.current;
    if (!cy || targetId === seedAccountId) return;
    const dijkstra = cy.elements(':visible').dijkstra({
      root: cy.getElementById(seedAccountId),
      directed: false,
    });
    const path = dijkstra.pathTo(cy.getElementById(targetId));
    if (path.length === 0) {
      pushToast({ tone: 'warning', title: 'No visible path', detail: `No active edges link ${seedAccountId} to ${targetId} under current filters.` });
      return;
    }
    cy.elements().removeClass('highlighted-path').addClass('dimmed');
    path.removeClass('dimmed').addClass('highlighted-path');
    cy.fit(path, 80);
    setTracedPathNodes(path.nodes().map((n) => n.id()));
    setRightTab('paths');
    setRightOpen(true);
  };

  // Highlight connected component of selected node
  const handleHighlightComponent = (nodeId: string) => {
    const cy = cyRef.current;
    if (!cy) return;
    const comp = cy.getElementById(nodeId).component();
    cy.elements().removeClass('highlighted-path').addClass('dimmed');
    comp.removeClass('dimmed').addClass('highlighted-path');
    cy.fit(comp, 65);
  };

  // Pin / Unpin selected node
  const handleTogglePin = (nodeId: string) => {
    const cy = cyRef.current;
    if (!cy) return;
    const node = cy.getElementById(nodeId);
    if (!node || node.length === 0) return;
    const nextPinned = new Set(pinnedIds);
    if (node.locked()) {
      node.unlock();
      nextPinned.delete(nodeId);
    } else {
      node.lock();
      nextPinned.add(nodeId);
    }
    setPinnedIds(nextPinned);
    if (selectedNode && selectedNode.id === nodeId) {
      setSelectedNode({ ...selectedNode, pinned: !selectedNode.pinned });
    }
  };

  // Export Graph Evidence JSON + PNG (zero ML scores!)
  const handleExportEvidence = (format: 'json' | 'png') => {
    if (!cyRef.current || !graphData) return;
    if (format === 'png') {
      const uri = cyRef.current.png({ bg: '#000710', full: true, scale: 2 });
      const a = document.createElement('a');
      a.href = uri;
      a.download = `MULEX_Graph_${seedAccountId}_${hops}hop.png`;
      a.click();
      pushToast({ tone: 'success', title: 'Graph snapshot exported', detail: `Saved PNG evidence image for ${seedAccountId}.` });
      return;
    }
    const payload = {
      exported_at_utc: new Date().toISOString(),
      seed_account_id: seedAccountId,
      hops_requested: hops,
      index_version: graphData.index_version,
      node_count: builtGraph.nodeMap.size,
      edge_count: builtGraph.edgeMap.size,
      nodes: Array.from(builtGraph.nodeMap.values()).map((n) => ({
        id: n.id,
        label: n.label,
        entity_type: n.entityType,
        resolution_status: n.resolutionStatus,
        operational_status: n.operationalStatus,
        degree: n.degree,
        total_inflow: n.totalInflow,
        total_outflow: n.totalOutflow,
        community_id: n.communityId,
      })),
      edges: Array.from(builtGraph.edgeMap.values()),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `MULEX_Graph_Evidence_${seedAccountId}.json`;
    a.click();
    URL.revokeObjectURL(url);
    pushToast({ tone: 'success', title: 'Graph evidence exported', detail: 'Sanitized JSON graph evidence downloaded (zero scores included).' });
  };

  const handleFocusAccount = (acctId: string) => {
    const clean = acctId.trim().toUpperCase();
    if (!clean) return;
    setActiveAccountId(clean);
    if (onChangeSeed) onChangeSeed(clean);
    else navigate(`/graph/${clean}`);
  };

  const isTruncated = (graphData?.node_count ?? 0) >= maxNodes;
  const topEdges = useMemo(
    () =>
      Array.from(builtGraph.edgeMap.values())
        .filter((e) => e.relationship === 'TRANSFERS_TO')
        .sort((a, b) => b.grossAmount - a.grossAmount)
        .slice(0, 30),
    [builtGraph]
  );

  return (
    <div
      className={`w-full flex flex-col bg-[#000710] text-[#fcfcfd] overflow-hidden ${
        embedded ? 'h-[640px] rounded-[12px] border border-[#e3e6ed]' : 'h-[calc(100vh-118px)]'
      }`}
    >
      {/* Compact Top Graph Investigation Toolbar */}
      <div className="h-[48px] px-3 bg-[#0a1220] border-b border-[#182232] flex items-center justify-between gap-2 flex-shrink-0 overflow-x-auto">
        {/* Left: Panel Toggle + Seed Focus Input + Hop Expansion */}
        <div className="flex items-center gap-2 flex-shrink-0">
          <button
            type="button"
            onClick={() => setLeftOpen((v) => !v)}
            title={leftOpen ? 'Collapse controls' : 'Expand controls'}
            className="p-1.5 rounded-[8px] bg-[#121d2f] border border-[#1f2b3d] text-[#b9bbc6] hover:text-white hover:border-[#ff3d00]/60 transition-colors"
          >
            {leftOpen ? <PanelLeftClose className="w-4 h-4" /> : <PanelLeftOpen className="w-4 h-4" />}
          </button>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              handleFocusAccount(accountJumpInput);
            }}
            className="flex items-center h-[32px] rounded-[8px] bg-[#000710] border border-[#1f2b3d] focus-within:border-[#ff3d00] px-2 gap-1.5"
          >
            <Network className="w-3.5 h-3.5 text-[#ff3d00]" />
            <input
              type="text"
              value={accountJumpInput}
              onChange={(e) => setAccountJumpInput(e.target.value)}
              className="w-[118px] bg-transparent mono-id text-[#fcfcfd] focus:outline-none"
              aria-label="Focus account ID"
            />
            <button
              type="submit"
              className="px-2 py-0.5 rounded-[5px] bg-[#ff3d00] text-white text-[11px] font-medium hover:bg-[#ff6b18]"
            >
              Load
            </button>
          </form>

          {/* Hop Expansion Selector */}
          <div className="flex items-center rounded-[8px] bg-[#000710] border border-[#1f2b3d] p-0.5">
            {[1, 2, 3].map((h) => (
              <button
                key={h}
                type="button"
                onClick={() => setHops(h)}
                className={`px-2 py-1 rounded-[6px] font-mono text-[11px] transition-colors ${
                  hops === h ? 'bg-[#ff3d00] text-white' : 'text-[#b9bbc6] hover:text-white'
                }`}
              >
                {h}-Hop
              </button>
            ))}
          </div>

          {/* Configurable Node Cap */}
          <select
            value={maxNodes}
            onChange={(e) => setMaxNodes(Number(e.target.value))}
            aria-label="Visible node limit"
            className="h-[32px] px-2 rounded-[8px] bg-[#000710] border border-[#1f2b3d] font-mono text-[11px] text-[#fcfcfd] focus:outline-none focus:border-[#ff3d00]"
          >
            <option value={60}>Cap: 60</option>
            <option value={120}>Cap: 120</option>
            <option value={250}>Cap: 250</option>
            <option value={400}>Cap: 400</option>
          </select>
        </div>

        {/* Center: 6 Layout Modes */}
        <div className="flex items-center gap-1 bg-[#000710] border border-[#1f2b3d] rounded-[8px] p-0.5 flex-shrink-0">
          {LAYOUT_LABELS.map((l) => (
            <button
              key={l.key}
              type="button"
              onClick={() => handleLayoutSwitch(l.key)}
              className={`px-2.5 py-1 rounded-[6px] text-[11.5px] font-medium whitespace-nowrap transition-colors ${
                layoutKey === l.key
                  ? 'bg-[#1f2b3d] text-white border border-[#ff3d00]/50'
                  : 'text-[#b9bbc6] hover:text-white'
              }`}
            >
              {l.label}
            </button>
          ))}
        </div>

        {/* Right: Quick Actions + Export + Right Inspector Toggle */}
        <div className="flex items-center gap-1.5 flex-shrink-0">
          <Link
            to={`/money-flow/${seedAccountId}`}
            className="h-[32px] px-2.5 rounded-[8px] bg-[#121d2f] border border-[#1f2b3d] text-[11.5px] font-medium text-[#fcfcfd] hover:border-[#ff3d00] inline-flex items-center gap-1.5"
          >
            <GitBranch className="w-3.5 h-3.5 text-[#ff3d00]" />
            <span className="hidden xl:inline">Money Flow</span>
          </Link>

          <button
            type="button"
            onClick={() => handleExportEvidence('png')}
            title="Export PNG Snapshot"
            className="h-[32px] px-2.5 rounded-[8px] bg-[#121d2f] border border-[#1f2b3d] text-[11.5px] text-[#b9bbc6] hover:text-white inline-flex items-center gap-1"
          >
            <Download className="w-3.5 h-3.5" />
            <span className="hidden xl:inline">PNG</span>
          </button>

          <button
            type="button"
            onClick={() => handleExportEvidence('json')}
            title="Export Graph Evidence JSON"
            className="h-[32px] px-2.5 rounded-[8px] bg-[#121d2f] border border-[#1f2b3d] text-[11.5px] text-[#b9bbc6] hover:text-white inline-flex items-center gap-1"
          >
            <Share2 className="w-3.5 h-3.5" />
            <span className="hidden xl:inline">Evidence</span>
          </button>

          <button
            type="button"
            onClick={() => setRightOpen((v) => !v)}
            title={rightOpen ? 'Collapse inspector' : 'Expand inspector'}
            className="p-1.5 rounded-[8px] bg-[#121d2f] border border-[#1f2b3d] text-[#b9bbc6] hover:text-white hover:border-[#ff3d00]/60 transition-colors"
          >
            {rightOpen ? <PanelRightClose className="w-4 h-4" /> : <PanelRightOpen className="w-4 h-4" />}
          </button>
        </div>
      </div>

      {/* Main 3-Pane Graph Stage */}
      <div className="flex-1 min-h-0 flex relative overflow-hidden">
        {/* LEFT COLLAPSIBLE FILTER & CONTROL PANEL */}
        {leftOpen && (
          <aside className="w-[262px] flex-shrink-0 bg-[#08101c] border-r border-[#182232] overflow-y-auto dark-canvas-scroll p-3 space-y-4">
            {/* In-Graph Search */}
            <div className="space-y-1.5">
              <label className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#8b8d98]">
                Search Node in Canvas
              </label>
              <div className="flex items-center h-[34px] px-2.5 rounded-[8px] bg-[#000710] border border-[#1f2b3d] focus-within:border-[#ff3d00]">
                <Search className="w-3.5 h-3.5 text-[#8b8d98] mr-2 flex-shrink-0" />
                <input
                  type="text"
                  value={nodeSearch}
                  onChange={(e) => handleGraphSearch(e.target.value)}
                  placeholder="Filter ID or label..."
                  className="w-full bg-transparent text-[12px] text-[#fcfcfd] placeholder-[#6f737b] focus:outline-none"
                />
                {nodeSearch && (
                  <button type="button" onClick={() => handleGraphSearch('')} className="text-[#8b8d98] hover:text-white">
                    <X className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            </div>

            {/* Entity Type Filters */}
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#8b8d98] flex items-center gap-1.5">
                  <Filter className="w-3 h-3" /> Entity Types
                </span>
                <button
                  type="button"
                  onClick={() => setEnabledTypes(new Set(ENTITY_FILTER_OPTIONS.map((o) => o.key)))}
                  className="font-mono text-[10px] text-[#ff5900] hover:underline"
                >
                  All
                </button>
              </div>
              <div className="space-y-1">
                {ENTITY_FILTER_OPTIONS.map((opt) => {
                  const checked = enabledTypes.has(opt.key);
                  return (
                    <label
                      key={opt.key}
                      className="flex items-center justify-between px-2 py-1.5 rounded-[7px] hover:bg-[#111c2d] cursor-pointer text-[12px]"
                    >
                      <span className="flex items-center gap-2 min-w-0">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => {
                            const next = new Set(enabledTypes);
                            if (checked) next.delete(opt.key);
                            else next.add(opt.key);
                            setEnabledTypes(next);
                          }}
                          className="accent-[#ff3d00] rounded"
                        />
                        <span className="w-2.5 h-2.5 rounded-full flex-shrink-0" style={{ background: opt.color }} />
                        <span className="text-[#d8dee9] truncate">{opt.label}</span>
                      </span>
                    </label>
                  );
                })}
              </div>
            </div>

            {/* Relationship Type Filters */}
            <div className="space-y-2">
              <span className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#8b8d98]">
                Relationships
              </span>
              <div className="space-y-1">
                {RELATIONSHIP_FILTER_OPTIONS.map((rel) => {
                  const checked = enabledRels.has(rel);
                  return (
                    <label
                      key={rel}
                      className="flex items-center gap-2 px-2 py-1 rounded-[7px] hover:bg-[#111c2d] cursor-pointer font-mono text-[11px] text-[#b9bbc6]"
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => {
                          const next = new Set(enabledRels);
                          if (checked) next.delete(rel);
                          else next.add(rel);
                          setEnabledRels(next);
                        }}
                        className="accent-[#ff3d00]"
                      />
                      <span className="truncate">{rel}</span>
                    </label>
                  );
                })}
              </div>
            </div>

            {/* Channel & Minimum Amount & Time Window */}
            <div className="space-y-2.5 pt-2 border-t border-[#182232]">
              <div>
                <label className="block font-mono text-[10px] uppercase tracking-[0.06em] text-[#8b8d98] mb-1">
                  Payment Channel
                </label>
                <select
                  value={channelFilter}
                  onChange={(e) => setChannelFilter(e.target.value)}
                  className="w-full h-[32px] px-2 rounded-[8px] bg-[#000710] border border-[#1f2b3d] text-[12px] text-[#fcfcfd] focus:outline-none focus:border-[#ff3d00]"
                >
                  <option value="ALL">All Channels ({availableChannels.length})</option>
                  {availableChannels.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <div className="flex items-center justify-between mb-1">
                  <label className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#8b8d98]">
                    Min Edge Volume
                  </label>
                  <span className="font-mono text-[11px] text-[#ff5900]">{formatINR(minAmount)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={250000}
                  step={5000}
                  value={minAmount}
                  onChange={(e) => setMinAmount(Number(e.target.value))}
                  className="w-full accent-[#ff3d00]"
                />
              </div>

              <div className="grid grid-cols-2 gap-1.5">
                <div>
                  <label className="block font-mono text-[9.5px] uppercase text-[#8b8d98] mb-1">From Date</label>
                  <input
                    type="date"
                    value={startTs}
                    onChange={(e) => setStartTs(e.target.value)}
                    className="w-full h-[30px] px-1.5 rounded-[7px] bg-[#000710] border border-[#1f2b3d] font-mono text-[10.5px] text-[#fcfcfd]"
                  />
                </div>
                <div>
                  <label className="block font-mono text-[9.5px] uppercase text-[#8b8d98] mb-1">To Date</label>
                  <input
                    type="date"
                    value={endTs}
                    onChange={(e) => setEndTs(e.target.value)}
                    className="w-full h-[30px] px-1.5 rounded-[7px] bg-[#000710] border border-[#1f2b3d] font-mono text-[10.5px] text-[#fcfcfd]"
                  />
                </div>
              </div>

              <label className="flex items-center gap-2 pt-1 cursor-pointer text-[12px] text-[#b9bbc6]">
                <input
                  type="checkbox"
                  checked={hideIsolated}
                  onChange={(e) => setHideIsolated(e.target.checked)}
                  className="accent-[#ff3d00]"
                />
                <span>Hide isolated nodes</span>
              </label>

              {isolatedCommunityId !== null && (
                <button
                  type="button"
                  onClick={() => setIsolatedCommunityId(null)}
                  className="w-full py-1.5 rounded-[8px] bg-[#ff3d00]/15 border border-[#ff3d00]/40 text-[11.5px] text-[#ff6b18] font-medium"
                >
                  Clear Community #{isolatedCommunityId} Filter
                </button>
              )}
            </div>

            {/* Compact Topology Readout (No ML Scores) */}
            {graphData && (
              <div className="p-2.5 rounded-[10px] bg-[#000710] border border-[#182232] space-y-1.5">
                <div className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#8b8d98]">
                  Subgraph Topology
                </div>
                <div className="grid grid-cols-2 gap-2 text-[11.5px]">
                  <div>
                    <div className="text-[#8b8d98] text-[10.5px]">Entities</div>
                    <div className="font-mono font-bold text-[#fcfcfd]">{builtGraph.nodeMap.size}</div>
                  </div>
                  <div>
                    <div className="text-[#8b8d98] text-[10.5px]">Relationships</div>
                    <div className="font-mono font-bold text-[#fcfcfd]">{builtGraph.edgeMap.size}</div>
                  </div>
                  <div>
                    <div className="text-[#8b8d98] text-[10.5px]">Communities</div>
                    <div className="font-mono font-bold text-[#fcfcfd]">{graphData.analytics.community_count}</div>
                  </div>
                  <div>
                    <div className="text-[#8b8d98] text-[10.5px]">Cycles Found</div>
                    <div className="font-mono font-bold text-[#ff5900]">{graphData.analytics.detected_cycles.length}</div>
                  </div>
                  <div>
                    <div className="text-[#8b8d98] text-[10.5px]">Fan-In</div>
                    <div className="font-mono text-[#fcfcfd]">{graphData.analytics.fan_in_count}</div>
                  </div>
                  <div>
                    <div className="text-[#8b8d98] text-[10.5px]">Fan-Out</div>
                    <div className="font-mono text-[#fcfcfd]">{graphData.analytics.fan_out_count}</div>
                  </div>
                </div>
              </div>
            )}
          </aside>
        )}

        {/* CENTRAL FULL-BLEED DARK GRAPH CANVAS */}
        <div className="flex-1 min-w-0 relative bg-[#000710]">
          {/* Subtle technical grid texture */}
          <div
            className="absolute inset-0 pointer-events-none opacity-25"
            style={{
              backgroundImage:
                'radial-gradient(circle at 1px 1px, rgba(148, 163, 184, 0.25) 1px, transparent 0)',
              backgroundSize: '28px 28px',
            }}
          />

          {/* Truncation / Expansion Banner */}
          {isTruncated && (
            <div className="absolute top-3 left-3 z-20 flex items-center gap-2 px-3 py-1.5 rounded-[9px] bg-[#0c1421]/95 border border-[#ff3d00]/45 text-[11.5px] text-[#fcfcfd]">
              <Sparkles className="w-3.5 h-3.5 text-[#ff3d00]" />
              <span>
                Showing bounded {hops}-hop neighbourhood ({graphData?.node_count} nodes capped at {maxNodes}).
              </span>
              {maxNodes < 400 && (
                <button
                  type="button"
                  onClick={() => setMaxNodes(Math.min(400, maxNodes + 130))}
                  className="px-2 py-0.5 rounded-[6px] bg-[#ff3d00] text-white font-medium text-[11px] hover:bg-[#ff6b18]"
                >
                  Expand Cap
                </button>
              )}
            </div>
          )}

          {/* Selection Counter Badge */}
          {selectedCount > 1 && (
            <div className="absolute top-3 right-3 z-20 px-2.5 py-1 rounded-[8px] bg-[#ff3d00] text-white font-mono text-[11px]">
              {selectedCount} entities selected (Shift+Drag)
            </div>
          )}

          {/* Loading / Error Overlays */}
          {(isLoading || isFetching) && (
            <div className="absolute inset-0 z-20 bg-[#000710]/65 flex items-center justify-center backdrop-blur-[1px]">
              <div className="px-4 py-3 rounded-[10px] bg-[#0c1421] border border-[#1f2b3d] flex items-center gap-2.5 font-mono text-[12px] text-[#fcfcfd]">
                <RefreshCw className="w-4 h-4 text-[#ff3d00] animate-spin" />
                <span>Extracting {hops}-hop directed network for {seedAccountId}...</span>
              </div>
            </div>
          )}

          {error && !isLoading && (
            <div className="absolute inset-0 z-20 flex items-center justify-center p-6">
              <div className="max-w-md w-full p-5 rounded-[12px] bg-[#0c1421] border border-red-500/40 space-y-3">
                <div className="text-[14px] font-medium text-white">Unable to load graph neighbourhood</div>
                <div className="text-[12.5px] text-[#b9bbc6]">
                  Verify that account <span className="mono-id text-[#ff5900]">{seedAccountId}</span> exists in the serving index.
                </div>
                <button type="button" onClick={() => refetch()} className="mulex-btn-primary h-9 px-3.5 text-[12.5px]">
                  Retry Query
                </button>
              </div>
            </div>
          )}

          {/* Cytoscape Interactive Container */}
          <div ref={containerRef} className="w-full h-full" />

          {/* Floating Bottom-Left Zoom / Fit / Reset Controls */}
          <div className="absolute bottom-3 left-3 z-20 flex items-center gap-1.5">
            <div className="flex items-center rounded-[9px] bg-[#0c1421]/95 border border-[#1f2b3d] p-1 gap-0.5">
              <button
                type="button"
                onClick={() => cyRef.current?.zoom({ level: (cyRef.current?.zoom() || 1) * 1.25, renderedPosition: { x: (containerRef.current?.clientWidth || 600) / 2, y: (containerRef.current?.clientHeight || 400) / 2 } })}
                title="Zoom in"
                className="p-1.5 rounded-[6px] text-[#b9bbc6] hover:text-white hover:bg-[#1a2638]"
              >
                <Plus className="w-4 h-4" />
              </button>
              <button
                type="button"
                onClick={() => cyRef.current?.zoom({ level: (cyRef.current?.zoom() || 1) * 0.8, renderedPosition: { x: (containerRef.current?.clientWidth || 600) / 2, y: (containerRef.current?.clientHeight || 400) / 2 } })}
                title="Zoom out"
                className="p-1.5 rounded-[6px] text-[#b9bbc6] hover:text-white hover:bg-[#1a2638]"
              >
                <Minus className="w-4 h-4" />
              </button>
              <button
                type="button"
                onClick={() => cyRef.current?.fit(undefined, 45)}
                title="Fit to screen"
                className="p-1.5 rounded-[6px] text-[#b9bbc6] hover:text-white hover:bg-[#1a2638]"
              >
                <Maximize2 className="w-4 h-4" />
              </button>
              <button
                type="button"
                onClick={() => {
                  if (cyRef.current) {
                    cyRef.current.elements().removeClass('dimmed highlighted-path');
                    runLayout(cyRef.current, layoutKey);
                  }
                }}
                title="Reset layout"
                className="p-1.5 rounded-[6px] text-[#b9bbc6] hover:text-white hover:bg-[#1a2638]"
              >
                <RefreshCw className="w-4 h-4" />
              </button>
            </div>

            {/* Compact Legend Pill (shown on ultra-wide so minimap never crowds at 1440px) */}
            <div className="hidden 2xl:flex items-center gap-3 px-3 py-1.5 rounded-[9px] bg-[#0c1421]/92 border border-[#1f2b3d] text-[11px] text-[#b9bbc6]">
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-[3px] bg-[#2b1008] border border-[#ff3d00]" />
                Focus Subject
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-[3px] bg-[#0f2420] border border-[#10b981]" />
                Internal Acct
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-[#0f2338] border border-[#38bdf8]" />
                Person
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-[#101a2b] border border-[#60a5fa]" />
                Counterparty
              </span>
            </div>
          </div>

          {/* Floating Bottom-Right Interactive Minimap */}
          {!embedded && (
            <div className="hidden sm:block absolute bottom-3 right-3 z-20">
              <GraphMinimap cyRef={cyRef} revision={cyRevision} />
            </div>
          )}
        </div>

        {/* RIGHT COLLAPSIBLE CONTEXTUAL INSPECTOR & COMMUNITIES PANEL */}
        {rightOpen && (
          <aside className="w-[326px] flex-shrink-0 bg-white text-[#15191e] border-l border-[#e3e6ed] flex flex-col overflow-hidden">
            {/* Inspector Tabs */}
            <div className="grid grid-cols-3 border-b border-[#e3e6ed] bg-[#f3f3f7] p-1 gap-1 flex-shrink-0">
              {[
                { key: 'inspector', label: 'Inspector' },
                { key: 'communities', label: `Clusters (${graphData?.analytics.community_count ?? 0})` },
                { key: 'paths', label: 'Path Trace' },
              ].map((tab) => (
                <button
                  key={tab.key}
                  type="button"
                  onClick={() => setRightTab(tab.key as any)}
                  className={`py-1.5 rounded-[7px] text-[11.5px] font-medium transition-colors ${
                    rightTab === tab.key
                      ? 'bg-white text-[#15191e] shadow-form-lift border border-[#e3e6ed]'
                      : 'text-[#60646c] hover:text-[#15191e]'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            <div className="flex-1 overflow-y-auto p-3.5 space-y-4">
              {/* TAB 1: NODE OR EDGE INSPECTOR */}
              {rightTab === 'inspector' && (
                <>
                  {selectedNode && (
                    <div className="space-y-3.5">
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <div className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#6f737b]">
                            {selectedNode.entityType.replace(/_/g, ' ')}
                          </div>
                          <div className="mono-id text-[13.5px] font-bold text-[#15191e] break-all mt-0.5">
                            {selectedNode.label}
                          </div>
                          {selectedNode.label !== selectedNode.id && (
                            <div className="mono-id text-[11px] text-[#60646c]">{selectedNode.id}</div>
                          )}
                        </div>
                        <button
                          type="button"
                          onClick={() => handleTogglePin(selectedNode.id)}
                          title={selectedNode.pinned ? 'Unpin node' : 'Pin node position'}
                          className={`p-1.5 rounded-[8px] border transition-colors ${
                            selectedNode.pinned
                              ? 'bg-[#fff3ef] border-[#ff3d00]/40 text-[#ff3d00]'
                              : 'bg-white border-[#e3e6ed] text-[#60646c] hover:text-[#15191e]'
                          }`}
                        >
                          {selectedNode.pinned ? <PinOff className="w-3.5 h-3.5" /> : <Pin className="w-3.5 h-3.5" />}
                        </button>
                      </div>

                      {/* Operational Status (Strictly Evidence-Based — ZERO ML Scores) */}
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span
                          className={`inline-flex items-center px-2.5 py-0.5 rounded-[7px] text-[11.5px] font-medium ${getStatusBadgeClasses(
                            selectedNode.operationalStatus
                          )}`}
                        >
                          {selectedNode.operationalStatus}
                        </span>
                        <span className="inline-flex items-center px-2 py-0.5 rounded-[7px] bg-[#f3f3f7] border border-[#e3e6ed] font-mono text-[10px] text-[#60646c]">
                          {selectedNode.resolutionStatus}
                        </span>
                      </div>

                      {(selectedNode.operationalStatus === 'Investigation required' ||
                        selectedNode.operationalStatus === 'Flagged for review') && (
                        <div className="p-2.5 rounded-[9px] bg-[#fff3ef] border border-[#ff3d00]/20 text-[11.5px] text-[#60646c]">
                          <strong className="text-[#15191e] font-medium">Model-generated suspicion:</strong> Identified for
                          human examination. Requires investigator verification before any formal conclusion.
                        </div>
                      )}

                      {/* Flow & Degree Metrics */}
                      <div className="grid grid-cols-2 gap-2">
                        <div className="p-2.5 rounded-[9px] bg-[#f3f3f7] border border-[#e3e6ed]">
                          <div className="text-[11px] text-[#60646c]">Total Inflow</div>
                          <div className="font-mono text-[12.5px] font-bold text-[#15191e] mt-0.5">
                            {formatINR(selectedNode.totalInflow)}
                          </div>
                        </div>
                        <div className="p-2.5 rounded-[9px] bg-[#f3f3f7] border border-[#e3e6ed]">
                          <div className="text-[11px] text-[#60646c]">Total Outflow</div>
                          <div className="font-mono text-[12.5px] font-bold text-[#15191e] mt-0.5">
                            {formatINR(selectedNode.totalOutflow)}
                          </div>
                        </div>
                        <div className="p-2.5 rounded-[9px] bg-[#f3f3f7] border border-[#e3e6ed]">
                          <div className="text-[11px] text-[#60646c]">Connections (In / Out)</div>
                          <div className="font-mono text-[12.5px] font-bold text-[#15191e] mt-0.5">
                            {selectedNode.degree} ({selectedNode.inDegree}↓ / {selectedNode.outDegree}↑)
                          </div>
                        </div>
                        <div className="p-2.5 rounded-[9px] bg-[#f3f3f7] border border-[#e3e6ed]">
                          <div className="text-[11px] text-[#60646c]">Community Cluster</div>
                          <div className="font-mono text-[12.5px] font-bold text-[#15191e] mt-0.5">
                            {selectedNode.communityId !== null ? `Cluster #${selectedNode.communityId}` : 'Unassigned'}
                          </div>
                        </div>
                      </div>

                      {/* Additional Masked Attributes (Person / Branch) */}
                      {selectedNode.extraMeta && (
                        <div className="p-3 rounded-[10px] border border-[#e3e6ed] space-y-1.5">
                          <div className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#6f737b]">
                            Verified Entity Attributes
                          </div>
                          {Object.entries(selectedNode.extraMeta).map(([k, v]) => (
                            <div key={k} className="flex items-center justify-between text-[12px] gap-2">
                              <span className="text-[#60646c]">{k}</span>
                              <span className="font-mono text-[11px] text-[#15191e] text-right truncate">
                                {String(v ?? '—')}
                              </span>
                            </div>
                          ))}
                        </div>
                      )}

                      {/* Investigation Graph Actions */}
                      <div className="space-y-1.5 pt-2 border-t border-[#e3e6ed]">
                        {selectedNode.entityType === 'ACCOUNT' && (
                          <div className="grid grid-cols-2 gap-1.5">
                            <Link
                              to={`/accounts/${selectedNode.id}`}
                              onClick={() => setActiveAccountId(selectedNode.id)}
                              className="mulex-btn-primary h-9 px-2.5 text-[12px]"
                            >
                              <ExternalLink className="w-3.5 h-3.5" />
                              <span>Open Dossier</span>
                            </Link>
                            <button
                              type="button"
                              onClick={() => handleFocusAccount(selectedNode.id)}
                              className="mulex-btn-secondary h-9 px-2.5 text-[12px]"
                            >
                              <Network className="w-3.5 h-3.5" />
                              <span>Focus Graph</span>
                            </button>
                          </div>
                        )}
                        <div className="grid grid-cols-2 gap-1.5">
                          <button
                            type="button"
                            onClick={() => handleTracePath(selectedNode.id)}
                            disabled={selectedNode.isSeed}
                            className="mulex-btn-secondary h-8.5 py-1.5 px-2.5 text-[11.5px] disabled:opacity-45"
                          >
                            <Route className="w-3.5 h-3.5 text-[#ff3d00]" />
                            <span>Trace Path</span>
                          </button>
                          <button
                            type="button"
                            onClick={() => handleHighlightComponent(selectedNode.id)}
                            className="mulex-btn-secondary h-8.5 py-1.5 px-2.5 text-[11.5px]"
                          >
                            <Layers className="w-3.5 h-3.5" />
                            <span>Component</span>
                          </button>
                        </div>
                        {selectedNode.entityType === 'ACCOUNT' && (
                          <Link
                            to={`/money-flow/${selectedNode.id}`}
                            onClick={() => setActiveAccountId(selectedNode.id)}
                            className="mulex-btn-secondary w-full h-9 text-[12px]"
                          >
                            <GitBranch className="w-3.5 h-3.5 text-[#ff3d00]" />
                            <span>Inspect Directional Money Flow</span>
                          </Link>
                        )}
                      </div>
                    </div>
                  )}

                  {selectedEdge && (
                    <div className="space-y-3.5">
                      <div>
                        <div className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#ff3d00]">
                          Directed Relationship Edge
                        </div>
                        <div className="text-[14px] font-medium text-[#15191e] mt-0.5">
                          {selectedEdge.relationship}
                        </div>
                      </div>

                      <div className="p-3 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed] space-y-1.5">
                        <div className="font-mono text-[10px] uppercase text-[#6f737b]">Source → Destination</div>
                        <div className="mono-id text-[#15191e] font-bold break-all">{selectedEdge.source}</div>
                        <div className="text-[#ff3d00] font-mono text-[11px]">↓ {selectedEdge.primaryChannel}</div>
                        <div className="mono-id text-[#15191e] font-bold break-all">{selectedEdge.target}</div>
                      </div>

                      <div className="grid grid-cols-2 gap-2">
                        <div className="p-2.5 rounded-[9px] border border-[#e3e6ed]">
                          <div className="text-[11px] text-[#60646c]">Recorded Volume</div>
                          <div className="font-mono text-[13px] font-bold text-[#15191e] mt-0.5">
                            {selectedEdge.grossAmount > 0 ? formatINR(selectedEdge.grossAmount) : 'Structural Link'}
                          </div>
                        </div>
                        <div className="p-2.5 rounded-[9px] border border-[#e3e6ed]">
                          <div className="text-[11px] text-[#60646c]">Transactions</div>
                          <div className="font-mono text-[13px] font-bold text-[#15191e] mt-0.5">
                            {selectedEdge.grossTxnCount}
                          </div>
                        </div>
                      </div>

                      <div className="p-3 rounded-[10px] border border-[#e3e6ed] space-y-1.5 text-[12px]">
                        <div className="font-mono text-[10px] uppercase text-[#6f737b]">Evidence Provenance</div>
                        <div className="flex justify-between gap-2">
                          <span className="text-[#60646c]">First Observed</span>
                          <span className="font-mono text-[11px] text-[#15191e]">{formatObservedTimestamp(selectedEdge.firstTs)}</span>
                        </div>
                        <div className="flex justify-between gap-2">
                          <span className="text-[#60646c]">Last Observed</span>
                          <span className="font-mono text-[11px] text-[#15191e]">{formatObservedTimestamp(selectedEdge.lastTs)}</span>
                        </div>
                        <div className="flex justify-between gap-2">
                          <span className="text-[#60646c]">Ref Txn ID</span>
                          <span className="font-mono text-[11px] text-[#15191e] truncate">{selectedEdge.firstTxnId}</span>
                        </div>
                        <div className="flex justify-between gap-2">
                          <span className="text-[#60646c]">Source Table</span>
                          <span className="font-mono text-[10.5px] text-[#60646c] truncate">{selectedEdge.provenance}</span>
                        </div>
                      </div>

                      <Link
                        to={`/transactions?account_id=${seedAccountId}`}
                        className="mulex-btn-primary w-full h-9 text-[12px]"
                      >
                        Open Underlying Transactions
                      </Link>
                    </div>
                  )}

                  {!selectedNode && !selectedEdge && (
                    <div className="text-[12.5px] text-[#60646c] py-8 text-center">
                      Click any node or directional edge on the canvas to inspect its provenance and relationships.
                    </div>
                  )}
                </>
              )}

              {/* TAB 2: MULTI-ACCOUNT COMMUNITY INTELLIGENCE (Section 10) */}
              {rightTab === 'communities' && (
                <div className="space-y-3">
                  <div className="p-2.5 rounded-[9px] bg-[#f3f3f7] border border-[#e3e6ed] text-[11.5px] text-[#60646c]">
                    Communities represent dense topological transaction subgraphs. Shared community membership alone
                    does not establish illicit activity without individual account verification.
                  </div>

                  {(graphData?.analytics.communities || []).map((comm) => {
                    const isIso = isolatedCommunityId === comm.community_id;
                    return (
                      <div
                        key={comm.community_id}
                        className={`p-3 rounded-[10px] border transition-colors space-y-2 ${
                          isIso ? 'border-[#ff3d00] bg-[#fff3ef]/60' : 'border-[#e3e6ed] bg-white'
                        }`}
                      >
                        <div className="flex items-center justify-between">
                          <div className="flex items-center gap-2">
                            <span
                              className="w-2.5 h-2.5 rounded-full"
                              style={{ background: communityColor(comm.community_id) }}
                            />
                            <span className="text-[13px] font-medium text-[#15191e]">
                              Community #{comm.community_id}
                            </span>
                          </div>
                          <button
                            type="button"
                            onClick={() => setIsolatedCommunityId(isIso ? null : comm.community_id)}
                            className={`px-2 py-0.5 rounded-[6px] text-[11px] font-medium ${
                              isIso
                                ? 'bg-[#ff3d00] text-white'
                                : 'bg-[#f3f3f7] text-[#15191e] hover:bg-[#e3e6ed]'
                            }`}
                          >
                            {isIso ? 'Isolated' : 'Isolate'}
                          </button>
                        </div>
                        <div className="grid grid-cols-3 gap-1.5 text-[11px]">
                          <div className="p-1.5 rounded bg-[#f3f3f7]">
                            <div className="text-[#6f737b]">Entities</div>
                            <div className="font-mono font-bold text-[#15191e]">{comm.size}</div>
                          </div>
                          <div className="p-1.5 rounded bg-[#f3f3f7]">
                            <div className="text-[#6f737b]">Internal</div>
                            <div className="font-mono font-bold text-[#15191e]">{comm.internal_accounts_count}</div>
                          </div>
                          <div className="p-1.5 rounded bg-[#f3f3f7]">
                            <div className="text-[#6f737b]">For Review</div>
                            <div className="font-mono font-bold text-[#ff3d00]">{comm.high_risk_accounts_count}</div>
                          </div>
                        </div>
                        <div className="flex flex-wrap gap-1">
                          {comm.sample_nodes.slice(0, 4).map((sn) => (
                            <button
                              key={sn}
                              type="button"
                              onClick={() => handleGraphSearch(sn)}
                              className="px-1.5 py-0.5 rounded bg-[#f3f3f7] hover:bg-[#e3e6ed] mono-id text-[10px] text-[#15191e]"
                            >
                              {sn}
                            </button>
                          ))}
                        </div>
                      </div>
                    );
                  })}

                  {/* Shared Counterparty Hubs */}
                  {(graphData?.analytics.shared_counterparties?.length ?? 0) > 0 && (
                    <div className="pt-2 border-t border-[#e3e6ed] space-y-2">
                      <div className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#6f737b]">
                        Shared Counterparty Groups
                      </div>
                      {graphData!.analytics.shared_counterparties.slice(0, 6).map((sc) => (
                        <div key={sc.counterparty_id} className="p-2.5 rounded-[9px] border border-[#e3e6ed] space-y-1">
                          <div className="flex items-center justify-between gap-2">
                            <button
                              type="button"
                              onClick={() => handleGraphSearch(sc.counterparty_id)}
                              className="mono-id font-bold text-[#15191e] hover:text-[#ff3d00] truncate"
                            >
                              {sc.counterparty_id}
                            </button>
                            <span className="font-mono text-[10.5px] text-[#ff3d00]">
                              {sc.total_linked_accounts} accts
                            </span>
                          </div>
                          <div className="text-[11px] text-[#60646c]">
                            Volume: <span className="font-mono text-[#15191e]">{formatINR(sc.seed_gross_amount)}</span> •{' '}
                            {sc.seed_txn_count} txns
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {/* TAB 3: PATH TRACING & DETECTED CYCLES */}
              {rightTab === 'paths' && (
                <div className="space-y-3">
                  {tracedPathNodes.length > 0 ? (
                    <div className="p-3 rounded-[10px] bg-[#fff3ef] border border-[#ff3d00]/25 space-y-2">
                      <div className="font-mono text-[10px] uppercase text-[#d93400]">Active Traced Path</div>
                      <div className="space-y-1">
                        {tracedPathNodes.map((nid, idx) => (
                          <div key={nid} className="flex items-center gap-2">
                            <span className="w-5 h-5 rounded-full bg-[#ff3d00] text-white font-mono text-[10px] flex items-center justify-center flex-shrink-0">
                              {idx + 1}
                            </span>
                            <button
                              type="button"
                              onClick={() => handleGraphSearch(nid)}
                              className="mono-id text-[#15191e] hover:text-[#ff3d00] truncate"
                            >
                              {nid}
                            </button>
                          </div>
                        ))}
                      </div>
                    </div>
                  ) : (
                    <div className="p-3 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed] text-[12px] text-[#60646c]">
                      Select any connected entity on the canvas and click <strong>Trace Path</strong> to highlight its
                      shortest verified path from <span className="mono-id text-[#15191e]">{seedAccountId}</span>.
                    </div>
                  )}

                  {/* Detected Circular Patterns */}
                  <div className="space-y-2">
                    <div className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#6f737b]">
                      Circular Transfer Patterns ({graphData?.analytics.detected_cycles.length ?? 0})
                    </div>
                    {(graphData?.analytics.detected_cycles?.length ?? 0) === 0 ? (
                      <div className="text-[12px] text-[#60646c]">No closed transfer cycles detected in this slice.</div>
                    ) : (
                      graphData!.analytics.detected_cycles.slice(0, 6).map((cyc, idx) => (
                        <div key={idx} className="p-2.5 rounded-[9px] border border-[#e3e6ed] space-y-1">
                          <div className="flex items-center justify-between text-[11.5px]">
                            <span className="font-medium text-[#15191e]">{cyc.length}-Hop Cycle</span>
                            <span className="font-mono text-[#ff3d00]">Min {formatINR(cyc.min_edge_amount)}</span>
                          </div>
                          <div className="mono-id text-[10.5px] text-[#60646c] break-all">
                            {cyc.nodes.join(' → ')} → {cyc.nodes[0]}
                          </div>
                        </div>
                      ))
                    )}
                  </div>
                </div>
              )}
            </div>
          </aside>
        )}
      </div>

      {/* BOTTOM COLLAPSIBLE TRANSACTION / RELATIONSHIP ACTIVITY STRIP */}
      {!embedded && (
        <div className="bg-[#08101c] border-t border-[#182232] flex-shrink-0">
          <button
            type="button"
            onClick={() => setBottomOpen((v) => !v)}
            className="w-full h-[34px] px-3.5 flex items-center justify-between text-[11.5px] font-mono text-[#b9bbc6] hover:text-white"
          >
            <span>
              OBSERVED GRAPH TRANSFER RELATIONSHIPS ({topEdges.length} HIGHEST-VOLUME EDGES SHOWN • INDEX{' '}
              {graphData?.index_version || 'graph_v1.0'})
            </span>
            {bottomOpen ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
          </button>

          {bottomOpen && (
            <div className="max-h-[146px] overflow-y-auto dark-canvas-scroll border-t border-[#182232]">
              <table className="w-full text-left border-collapse">
                <thead className="sticky top-0 bg-[#0c1421] font-mono text-[10px] uppercase text-[#8b8d98]">
                  <tr>
                    <th className="py-1.5 px-3">Source Entity</th>
                    <th className="py-1.5 px-3">Destination Entity</th>
                    <th className="py-1.5 px-3">Channel</th>
                    <th className="py-1.5 px-3 text-right">Recorded Volume</th>
                    <th className="py-1.5 px-3 text-right">Txns</th>
                    <th className="py-1.5 px-3">Observed Window</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#141e2e] text-[11.5px]">
                  {topEdges.map((edge) => (
                    <tr
                      key={edge.id}
                      onClick={() => {
                        setSelectedEdge(edge);
                        setSelectedNode(null);
                        setRightTab('inspector');
                        setRightOpen(true);
                        const cy = cyRef.current;
                        if (cy) {
                          const el = cy.getElementById(edge.id);
                          cy.elements().unselect();
                          el.select();
                          cy.animate({ center: { eles: el }, zoom: Math.max(cy.zoom(), 1.1) }, { duration: 240 });
                        }
                      }}
                      className={`cursor-pointer hover:bg-[#121e31] transition-colors ${
                        selectedEdge?.id === edge.id ? 'bg-[#ff3d00]/15' : ''
                      }`}
                    >
                      <td className="py-1.5 px-3 mono-id text-[#fcfcfd]">{edge.source}</td>
                      <td className="py-1.5 px-3 mono-id text-[#fcfcfd]">{edge.target}</td>
                      <td className="py-1.5 px-3 font-mono text-[10.5px] text-[#7dd3fc]">{edge.primaryChannel}</td>
                      <td className="py-1.5 px-3 font-mono text-right text-[#fcfcfd]">{formatINR(edge.grossAmount)}</td>
                      <td className="py-1.5 px-3 font-mono text-right text-[#b9bbc6]">{edge.grossTxnCount}</td>
                      <td className="py-1.5 px-3 font-mono text-[10.5px] text-[#8b8d98]">
                        {edge.firstTs?.slice(0, 10)} → {edge.lastTs?.slice(0, 10)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
