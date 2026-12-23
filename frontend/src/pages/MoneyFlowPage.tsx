import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import cytoscape from 'cytoscape';
import {
  ArrowRight,
  ExternalLink,
  GitBranch,
  Maximize2,
  Network,
  Pause,
  Play,
  RefreshCw,
  SkipBack,
  SkipForward,
  Sparkles,
  Wind,
} from 'lucide-react';
import { operationsApi } from '../services/operationsApi';
import { useWorkspaceStore } from '../stores/workspace-store';
import { formatINR, formatObservedTimestamp } from '../utils/confidentiality';
import { ENTITY_NODE_ICONS } from '../components/graph/graphIcons';

interface ChronologicalHopEvent {
  eventKey: string;
  pathId: string;
  edgeId: string;
  hopIndex: number;
  sourceId: string;
  targetId: string;
  amount: number;
  txnCount: number;
  channel: string;
  firstTs: string;
  lastTs: string;
  txnRefs: string[];
  attributionStatus: string;
  sourceClass: string;
  targetClass: string;
  downstreamObservable: boolean;
}

const ATTRIBUTION_BADGES: Record<string, string> = {
  OBSERVED_PATH: 'bg-emerald-50 text-emerald-800 border border-emerald-200',
  AMOUNT_COMPATIBLE_PATH: 'bg-[#fff3ef] text-[#d93400] border border-[#ff3d00]/25',
  ESTIMATED_FLOW: 'bg-amber-50 text-amber-800 border border-amber-200',
  AMBIGUOUS_FLOW: 'bg-slate-100 text-[#60646c] border border-[#d4d9e4]',
};

export const MoneyFlowPage: React.FC = () => {
  const { id } = useParams<{ id?: string }>();
  const navigate = useNavigate();
  const { activeAccountId, setActiveAccountId, reducedMotion, toggleReducedMotion } = useWorkspaceStore();
  const seedId = id || activeAccountId || 'ACCT_097111';

  const [accountInput, setAccountInput] = useState(seedId);
  const [direction, setDirection] = useState<'both' | 'outbound' | 'inbound'>('both');
  const [maxHops, setMaxHops] = useState<number>(3);
  const [windowHours, setWindowHours] = useState<number>(72);
  const [minAmount, setMinAmount] = useState<number>(1000);
  const [selectedPathId, setSelectedPathId] = useState<string | null>(null);

  // Linked chronological playback state
  const [activeEventIdx, setActiveEventIdx] = useState<number>(-1);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);

  const containerRef = useRef<HTMLDivElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const cyRef = useRef<cytoscape.Core | null>(null);

  useEffect(() => {
    setAccountInput(seedId);
    if (id && id !== activeAccountId) setActiveAccountId(id);
    setSelectedPathId(null);
    setActiveEventIdx(-1);
    setIsPlaying(false);
  }, [id, seedId, activeAccountId, setActiveAccountId]);

  const { data: flowData, isLoading, isFetching, refetch } = useQuery({
    queryKey: ['money-flows', seedId, direction, maxHops, windowHours, minAmount],
    queryFn: ({ signal }) =>
      operationsApi.getAccountMoneyFlows(
        seedId,
        { direction, max_hops: maxHops, window_hours: windowHours, min_amount: minAmount },
        signal
      ),
    staleTime: 60000,
    enabled: Boolean(seedId),
  });

  // Build deduplicated directed flow graph + chronological hop timeline strictly honoring source_id -> target_id
  const { elements, hopEvents } = useMemo(() => {
    if (!flowData || flowData.paths.length === 0) return { elements: [], hopEvents: [] as ChronologicalHopEvent[] };

    const nodesMap = new Map<string, { id: string; classification: string; isSeed: boolean; hopDepth: number }>();
    const edgesMap = new Map<
      string,
      {
        id: string;
        source: string;
        target: string;
        amount: number;
        txnCount: number;
        channel: string;
        firstTs: string;
        lastTs: string;
        isInboundToSeed: boolean;
        pathIds: Set<string>;
      }
    >();
    const events: ChronologicalHopEvent[] = [];

    nodesMap.set(seedId, { id: seedId, classification: 'VERIFIED_INTERNAL_ACCOUNT', isSeed: true, hopDepth: 0 });

    flowData.paths.forEach((p) => {
      p.hops.forEach((h) => {
        if (!nodesMap.has(h.source_id)) {
          nodesMap.set(h.source_id, {
            id: h.source_id,
            classification: h.source_classification,
            isSeed: h.source_id === seedId,
            hopDepth: h.target_id === seedId ? -1 : h.hop_index,
          });
        }
        if (!nodesMap.has(h.target_id)) {
          nodesMap.set(h.target_id, {
            id: h.target_id,
            classification: h.target_classification,
            isSeed: h.target_id === seedId,
            hopDepth: h.source_id === seedId ? 1 : h.hop_index + 1,
          });
        }
        const eid = `FLOW::${h.source_id}->${h.target_id}`;
        const existing = edgesMap.get(eid);
        if (!existing) {
          edgesMap.set(eid, {
            id: eid,
            source: h.source_id,
            target: h.target_id,
            amount: h.gross_amount,
            txnCount: h.txn_count,
            channel: h.channel || 'TRANSFER',
            firstTs: h.first_ts,
            lastTs: h.last_ts,
            isInboundToSeed: h.target_id === seedId,
            pathIds: new Set([p.path_id]),
          });
        } else {
          existing.amount = Math.max(existing.amount, h.gross_amount);
          existing.pathIds.add(p.path_id);
        }

        events.push({
          eventKey: `${p.path_id}-h${h.hop_index}-${h.source_id}-${h.target_id}`,
          pathId: p.path_id,
          edgeId: eid,
          hopIndex: h.hop_index,
          sourceId: h.source_id,
          targetId: h.target_id,
          amount: h.gross_amount,
          txnCount: h.txn_count,
          channel: h.channel || 'TRANSFER',
          firstTs: h.first_ts,
          lastTs: h.last_ts,
          txnRefs: h.supporting_txn_ids || [],
          attributionStatus: p.attribution_status,
          sourceClass: h.source_classification,
          targetClass: h.target_classification,
          downstreamObservable: h.downstream_observable,
        });
      });
    });

    // Deduplicate identical edge events and sort chronologically
    const seenEv = new Set<string>();
    const uniqueEvents = events
      .filter((ev) => {
        const k = `${ev.sourceId}->${ev.targetId}@${ev.firstTs}`;
        if (seenEv.has(k)) return false;
        seenEv.add(k);
        return true;
      })
      .sort((a, b) => (a.firstTs || '').localeCompare(b.firstTs || ''));

    const els: cytoscape.ElementDefinition[] = [];
    nodesMap.forEach((n) => {
      const iconKey = n.isSeed
        ? 'SEED_ACCOUNT'
        : n.classification.includes('INTERNAL')
        ? 'ACCOUNT'
        : n.classification.includes('FOREIGN')
        ? 'FOREIGN_COUNTERPARTY'
        : n.classification.includes('UNRESOLVED')
        ? 'UNRESOLVED_ACCOUNT_ENDPOINT'
        : 'EXTERNAL_COUNTERPARTY';
      els.push({
        group: 'nodes',
        data: {
          id: n.id,
          label: n.id,
          is_seed: n.isSeed,
          classification: n.classification,
          hop_depth: n.hopDepth,
          icon: ENTITY_NODE_ICONS[iconKey] || ENTITY_NODE_ICONS.EXTERNAL_COUNTERPARTY,
        },
      });
    });

    edgesMap.forEach((e) => {
      const logW = Math.min(7, Math.max(1.5, Math.log10(Math.max(e.amount, 100)) - 1.2));
      els.push({
        group: 'edges',
        data: {
          id: e.id,
          source: e.source,
          target: e.target,
          amount: e.amount,
          txn_count: e.txnCount,
          channel: e.channel,
          label: `${formatINR(e.amount)} · ${e.channel}`,
          line_width: logW,
          is_inbound: e.isInboundToSeed,
          path_ids: Array.from(e.pathIds),
        },
      });
    });

    return { elements: els, hopEvents: uniqueEvents };
  }, [flowData, seedId]);

  // Mount Cytoscape directional Money Flow canvas
  useEffect(() => {
    if (!containerRef.current || elements.length === 0) return;

    if (cyRef.current) {
      cyRef.current.destroy();
      cyRef.current = null;
    }

    const cy = cytoscape({
      container: containerRef.current,
      elements,
      minZoom: 0.25,
      maxZoom: 3.0,
      wheelSensitivity: 0.25,
      style: [
        {
          selector: 'node',
          style: {
            shape: 'round-rectangle',
            'background-color': '#101a2b',
            'background-image': 'data(icon)',
            'background-width': '56%',
            'background-height': '56%',
            'border-width': 2,
            'border-color': '#38bdf8',
            width: 44,
            height: 44,
            label: 'data(label)',
            color: '#e2e8f0',
            'font-family': 'Space Mono, monospace',
            'font-size': 10,
            'text-valign': 'bottom',
            'text-margin-y': 6,
            'text-background-color': '#000710',
            'text-background-opacity': 0.82,
            'text-background-padding': '2px',
          },
        },
        {
          selector: 'node[?is_seed]',
          style: {
            'background-color': '#2c1008',
            'border-color': '#ff3d00',
            'border-width': 4,
            width: 58,
            height: 58,
            color: '#ffffff',
            'font-size': 11,
            'font-weight': 'bold',
            'overlay-color': '#ff3d00',
            'overlay-opacity': 0.16,
            'overlay-padding': 8,
            'z-index': 999,
          },
        },
        {
          selector: 'edge',
          style: {
            width: 'data(line_width)',
            'line-color': '#38bdf8',
            'target-arrow-color': '#38bdf8',
            'target-arrow-shape': 'triangle',
            'arrow-scale': 1.1,
            'curve-style': 'bezier',
            opacity: 0.72,
            label: 'data(label)',
            color: '#cbd5e1',
            'font-family': 'Space Mono, monospace',
            'font-size': 8.5,
            'text-rotation': 'autorotate',
            'text-margin-y': -8,
            'text-background-color': '#000710',
            'text-background-opacity': 0.85,
            'text-background-padding': '2px',
          },
        },
        {
          selector: 'edge[?is_inbound]',
          style: {
            'line-color': '#10b981',
            'target-arrow-color': '#10b981',
          },
        },
        {
          selector: '.flow-dim',
          style: { opacity: 0.14 },
        },
        {
          selector: '.flow-active',
          style: {
            'line-color': '#ff3d00',
            'target-arrow-color': '#ff3d00',
            'border-color': '#ff3d00',
            'border-width': 3.5,
            opacity: 1,
            color: '#fcfcfd',
            'z-index': 999,
          },
        },
      ],
    });

    // Left-to-right directional layout (Inbound -> Seed -> Outbound Hops)
    const byCol = new Map<number, cytoscape.NodeSingular[]>();
    cy.nodes().forEach((n) => {
      const col = Number(n.data('hop_depth') ?? 1);
      const list = byCol.get(col) || [];
      list.push(n);
      byCol.set(col, list);
    });
    const positions: Record<string, { x: number; y: number }> = {};
    byCol.forEach((nodes, col) => {
      const x = col * 290;
      const startY = -((nodes.length - 1) * 95) / 2;
      nodes.forEach((n, idx) => {
        positions[n.id()] = { x, y: startY + idx * 95 };
      });
    });

    cy.layout({
      name: 'preset',
      positions,
      animate: !reducedMotion,
      animationDuration: 360,
      fit: true,
      padding: 58,
    }).run();

    cy.on('tap', 'edge', (evt) => {
      const eid = evt.target.id();
      const idx = hopEvents.findIndex((ev) => ev.edgeId === eid);
      if (idx >= 0) setActiveEventIdx(idx);
    });

    cyRef.current = cy;
    return () => {
      cy.destroy();
      cyRef.current = null;
    };
  }, [elements, reducedMotion]);

  // Synchronize highlighted path or active timeline hop on Cytoscape
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;
    cy.elements().removeClass('flow-dim flow-active');

    if (activeEventIdx >= 0 && hopEvents[activeEventIdx]) {
      const ev = hopEvents[activeEventIdx];
      cy.elements().addClass('flow-dim');
      const edge = cy.getElementById(ev.edgeId);
      edge.removeClass('flow-dim').addClass('flow-active');
      edge.connectedNodes().removeClass('flow-dim').addClass('flow-active');
      return;
    }

    if (selectedPathId && flowData) {
      const targetPath = flowData.paths.find((p) => p.path_id === selectedPathId);
      if (targetPath) {
        cy.elements().addClass('flow-dim');
        targetPath.hops.forEach((h) => {
          const edge = cy.getElementById(`FLOW::${h.source_id}->${h.target_id}`);
          edge.removeClass('flow-dim').addClass('flow-active');
          edge.connectedNodes().removeClass('flow-dim').addClass('flow-active');
        });
      }
    }
  }, [selectedPathId, activeEventIdx, hopEvents, flowData]);

  // Animated directional source -> destination particle overlay (respects reducedMotion!)
  useEffect(() => {
    const canvas = overlayCanvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container || reducedMotion) {
      if (canvas) {
        const ctx = canvas.getContext('2d');
        ctx?.clearRect(0, 0, canvas.width, canvas.height);
      }
      return;
    }

    let rafId = 0;
    const startMs = performance.now();

    const tick = (now: number) => {
      const cy = cyRef.current;
      if (!cy) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.clearRect(0, 0, w, h);

      const elapsed = (now - startMs) / 1000;
      const edges = cy.edges(':visible').toArray();
      const hasFocused = edges.some((e) => e.hasClass('flow-active'));

      edges.forEach((edge, idx) => {
        const isActive = edge.hasClass('flow-active');
        if (hasFocused && !isActive) return;

        const sp = edge.source().renderedPosition();
        const tp = edge.target().renderedPosition();
        const isInbound = Boolean(edge.data('is_inbound'));
        const speed = isActive ? 0.55 : 0.28;
        const particles = isActive ? 3 : 1;

        for (let p = 0; p < particles; p++) {
          const t = (elapsed * speed + idx * 0.17 + p / particles) % 1;
          const x = sp.x + (tp.x - sp.x) * t;
          const y = sp.y + (tp.y - sp.y) * t;
          ctx.beginPath();
          ctx.arc(x, y, isActive ? 4.2 : 2.6, 0, Math.PI * 2);
          ctx.fillStyle = isActive ? '#ff3d00' : isInbound ? '#10b981' : '#38bdf8';
          ctx.shadowColor = isActive ? '#ff3d00' : isInbound ? '#10b981' : '#38bdf8';
          ctx.shadowBlur = isActive ? 10 : 5;
          ctx.fill();
        }
      });
      ctx.shadowBlur = 0;
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [elements, reducedMotion, selectedPathId, activeEventIdx]);

  // Chronological timeline play/pause interval
  useEffect(() => {
    if (!isPlaying || hopEvents.length === 0) return;
    const timer = window.setInterval(() => {
      setActiveEventIdx((prev) => {
        if (prev + 1 >= hopEvents.length) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 1500);
    return () => window.clearInterval(timer);
  }, [isPlaying, hopEvents.length]);

  const activePath = useMemo(() => {
    if (!flowData) return null;
    if (selectedPathId) return flowData.paths.find((p) => p.path_id === selectedPathId) || null;
    return flowData.paths[0] || null;
  }, [flowData, selectedPathId]);

  const activeTimelineEvent = activeEventIdx >= 0 ? hopEvents[activeEventIdx] : null;

  return (
    <div className="w-full h-[calc(100vh-118px)] flex flex-col bg-[#000710] text-[#fcfcfd] overflow-hidden">
      {/* Top Money-Flow Controls Bar */}
      <div className="h-[50px] px-3.5 bg-[#0a1220] border-b border-[#182232] flex items-center justify-between gap-2 flex-shrink-0 overflow-x-auto">
        <div className="flex items-center gap-2 flex-shrink-0">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              const clean = accountInput.trim().toUpperCase();
              if (clean) {
                setActiveAccountId(clean);
                navigate(`/money-flow/${clean}`);
              }
            }}
            className="flex items-center h-[32px] rounded-[8px] bg-[#000710] border border-[#1f2b3d] focus-within:border-[#ff3d00] px-2 gap-1.5"
          >
            <GitBranch className="w-3.5 h-3.5 text-[#ff3d00]" />
            <input
              type="text"
              value={accountInput}
              onChange={(e) => setAccountInput(e.target.value)}
              className="w-[116px] bg-transparent mono-id text-[#fcfcfd] focus:outline-none"
            />
            <button type="submit" className="px-2 py-0.5 rounded-[5px] bg-[#ff3d00] text-white text-[11px] font-medium">
              Trace
            </button>
          </form>

          <div className="flex items-center rounded-[8px] bg-[#000710] border border-[#1f2b3d] p-0.5">
            {(['both', 'outbound', 'inbound'] as const).map((d) => (
              <button
                key={d}
                type="button"
                onClick={() => setDirection(d)}
                className={`px-2.5 py-1 rounded-[6px] text-[11.5px] capitalize ${
                  direction === d ? 'bg-[#ff3d00] text-white font-medium' : 'text-[#b9bbc6] hover:text-white'
                }`}
              >
                {d}
              </button>
            ))}
          </div>

          <select
            value={maxHops}
            onChange={(e) => setMaxHops(Number(e.target.value))}
            className="h-[32px] px-2 rounded-[8px] bg-[#000710] border border-[#1f2b3d] font-mono text-[11px] text-[#fcfcfd]"
          >
            <option value={1}>1 Hop</option>
            <option value={2}>2 Hops</option>
            <option value={3}>3 Hops</option>
          </select>

          <select
            value={windowHours}
            onChange={(e) => setWindowHours(Number(e.target.value))}
            className="h-[32px] px-2 rounded-[8px] bg-[#000710] border border-[#1f2b3d] font-mono text-[11px] text-[#fcfcfd]"
          >
            <option value={24}>24h Window</option>
            <option value={72}>72h Window</option>
            <option value={168}>7d Window</option>
            <option value={720}>30d Window</option>
          </select>

          <select
            value={minAmount}
            onChange={(e) => setMinAmount(Number(e.target.value))}
            className="h-[32px] px-2 rounded-[8px] bg-[#000710] border border-[#1f2b3d] font-mono text-[11px] text-[#fcfcfd]"
          >
            <option value={0}>All Amounts</option>
            <option value={1000}>≥ ₹1,000</option>
            <option value={10000}>≥ ₹10,000</option>
            <option value={50000}>≥ ₹50,000</option>
          </select>
        </div>

        <div className="flex items-center gap-2 flex-shrink-0">
          <button
            type="button"
            onClick={toggleReducedMotion}
            className={`h-[32px] px-2.5 rounded-[8px] border text-[11.5px] inline-flex items-center gap-1.5 ${
              reducedMotion
                ? 'bg-[#1f2b3d] border-[#ff3d00]/50 text-[#ff6b18]'
                : 'bg-[#121d2f] border-[#1f2b3d] text-[#b9bbc6] hover:text-white'
            }`}
          >
            <Wind className="w-3.5 h-3.5" />
            <span>{reducedMotion ? 'Motion Reduced' : 'Flow Particles On'}</span>
          </button>

          <button
            type="button"
            onClick={() => cyRef.current?.fit(undefined, 54)}
            className="h-[32px] px-2.5 rounded-[8px] bg-[#121d2f] border border-[#1f2b3d] text-[11.5px] text-[#b9bbc6] hover:text-white inline-flex items-center gap-1"
          >
            <Maximize2 className="w-3.5 h-3.5" />
            <span>Fit</span>
          </button>

          <Link
            to={`/graph/${seedId}`}
            className="h-[32px] px-2.5 rounded-[8px] bg-[#121d2f] border border-[#1f2b3d] text-[11.5px] text-[#fcfcfd] hover:border-[#ff3d00] inline-flex items-center gap-1.5"
          >
            <Network className="w-3.5 h-3.5 text-[#ff3d00]" />
            <span>Full Graph</span>
          </Link>
        </div>
      </div>

      {/* Reconciliation Summary Ribbon */}
      {flowData && (
        <div className="px-4 py-2 bg-[#070e1a] border-b border-[#182232] flex flex-wrap items-center justify-between gap-4 text-[12px] flex-shrink-0">
          <div className="flex flex-wrap items-center gap-5">
            <div>
              <span className="text-[#8b8d98] text-[11px] block">Gross Inflow (Credits)</span>
              <span className="font-mono font-bold text-emerald-400">
                {formatINR(flowData.reconciliation.total_gross_inflow)}
              </span>
            </div>
            <div>
              <span className="text-[#8b8d98] text-[11px] block">Gross Outflow (Debits)</span>
              <span className="font-mono font-bold text-[#ff5900]">
                {formatINR(flowData.reconciliation.total_gross_outflow)}
              </span>
            </div>
            <div>
              <span className="text-[#8b8d98] text-[11px] block">Net Flow</span>
              <span className="font-mono font-bold text-[#fcfcfd]">
                {formatINR(flowData.reconciliation.net_flow)}
              </span>
            </div>
            <div>
              <span className="text-[#8b8d98] text-[11px] block">Traced Outbound</span>
              <span className="font-mono font-bold text-sky-400">
                {formatINR(flowData.reconciliation.traced_outbound_volume)}
              </span>
            </div>
            <div>
              <span className="text-[#8b8d98] text-[11px] block">Traced Paths</span>
              <span className="font-mono font-bold text-[#fcfcfd]">{flowData.paths.length}</span>
            </div>
          </div>
          <div className="font-mono text-[10.5px] text-[#8b8d98]">
            DIRECTION SEMANTICS: STRICT SOURCE ACCOUNT → DESTINATION ACCOUNT
          </div>
        </div>
      )}

      {/* Main Split: Dark Directional Flow Canvas + Right Path Evidence Inspector */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        {/* Left/Center Directional Canvas */}
        <div className="flex-1 min-w-0 relative bg-[#000710]">
          {(isLoading || isFetching) && (
            <div className="absolute inset-0 z-20 bg-[#000710]/70 flex items-center justify-center">
              <div className="px-4 py-3 rounded-[10px] bg-[#0c1421] border border-[#1f2b3d] flex items-center gap-2 font-mono text-[12px]">
                <RefreshCw className="w-4 h-4 text-[#ff3d00] animate-spin" />
                <span>Reconstructing directional money-flow paths for {seedId}...</span>
              </div>
            </div>
          )}

          {!isLoading && flowData && flowData.paths.length === 0 && (
            <div className="absolute inset-0 z-20 flex items-center justify-center p-6">
              <div className="max-w-md w-full p-5 rounded-[12px] bg-[#0c1421] border border-[#1f2b3d] text-center space-y-2">
                <Sparkles className="w-6 h-6 text-[#ff3d00] mx-auto" />
                <div className="text-[14px] font-medium text-white">No multi-hop paths matched current filters</div>
                <div className="text-[12.5px] text-[#b9bbc6]">
                  Try lowering the minimum amount threshold or expanding the causal time window to 168h–720h.
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setMinAmount(0);
                    setWindowHours(720);
                  }}
                  className="mulex-btn-primary h-9 px-4 text-[12.5px] mt-1"
                >
                  Widen Filters (₹0 / 30d)
                </button>
              </div>
            </div>
          )}

          <div ref={containerRef} className="w-full h-full" />
          <canvas ref={overlayCanvasRef} className="absolute inset-0 pointer-events-none z-10" />

          {/* Direction Legend */}
          <div className="absolute bottom-3 left-3 z-20 flex items-center gap-3 px-3 py-1.5 rounded-[9px] bg-[#0c1421]/92 border border-[#1f2b3d] text-[11px] text-[#b9bbc6]">
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-0.5 bg-emerald-400" />
              Inbound Credit
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-0.5 bg-sky-400" />
              Outbound Debit
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-0.5 bg-[#ff3d00]" />
              Selected / Active Path
            </span>
          </div>
        </div>

        {/* Right Light-Themed Path & Hop Evidence Inspector */}
        <aside className="w-[390px] flex-shrink-0 bg-white text-[#15191e] border-l border-[#e3e6ed] flex flex-col overflow-hidden">
          <div className="px-4 py-3 border-b border-[#e3e6ed] bg-[#fcfcfd] flex items-center justify-between">
            <div>
              <h2 className="text-[14.5px] font-medium text-[#15191e]">Traced Transfer Paths</h2>
              <p className="text-[11.5px] text-[#60646c]">Click a path to isolate its exact source → destination hops</p>
            </div>
            <Link
              to={`/accounts/${seedId}`}
              className="text-[12px] text-[#ff3d00] hover:text-[#ff5900] inline-flex items-center gap-1 font-medium"
            >
              <span>Dossier</span>
              <ExternalLink className="w-3.5 h-3.5" />
            </Link>
          </div>

          {/* Scrollable Paths List + Active Path Details */}
          <div className="flex-1 overflow-y-auto p-3.5 space-y-4">
            {/* Fungibility honesty notice */}
            {flowData?.fungibility_disclaimer && (
              <div className="p-2.5 rounded-[9px] bg-[#f3f3f7] border border-[#e3e6ed] text-[11.5px] text-[#60646c]">
                {flowData.fungibility_disclaimer}
              </div>
            )}

            {/* Active Timeline Event Highlight Card */}
            {activeTimelineEvent && (
              <div className="p-3 rounded-[10px] bg-[#fff3ef] border border-[#ff3d00]/30 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-[10px] uppercase text-[#d93400]">
                    Active Timeline Transfer #{activeEventIdx + 1}
                  </span>
                  <button
                    type="button"
                    onClick={() => setActiveEventIdx(-1)}
                    className="text-[11px] text-[#60646c] hover:text-[#15191e]"
                  >
                    Clear
                  </button>
                </div>
                <div className="flex items-center gap-1.5 mono-id font-bold text-[#15191e] flex-wrap">
                  <span>{activeTimelineEvent.sourceId}</span>
                  <ArrowRight className="w-3.5 h-3.5 text-[#ff3d00]" />
                  <span>{activeTimelineEvent.targetId}</span>
                </div>
                <div className="grid grid-cols-2 gap-2 text-[11.5px]">
                  <div>
                    <span className="text-[#60646c] block text-[10.5px]">Recorded Amount</span>
                    <span className="font-mono font-bold text-[#15191e]">{formatINR(activeTimelineEvent.amount)}</span>
                  </div>
                  <div>
                    <span className="text-[#60646c] block text-[10.5px]">Channel</span>
                    <span className="font-mono text-[#15191e]">{activeTimelineEvent.channel}</span>
                  </div>
                  <div className="col-span-2">
                    <span className="text-[#60646c] block text-[10.5px]">Observed Timestamp</span>
                    <span className="font-mono text-[#15191e]">{formatObservedTimestamp(activeTimelineEvent.firstTs)}</span>
                  </div>
                  <div className="col-span-2">
                    <span className="text-[#60646c] block text-[10.5px]">Transaction Reference(s)</span>
                    <span className="font-mono text-[10.5px] text-[#60646c] break-all">
                      {activeTimelineEvent.txnRefs.slice(0, 3).join(', ') || 'Aggregated edge index'}
                    </span>
                  </div>
                </div>
              </div>
            )}

            {/* Path List */}
            <div className="space-y-2">
              <div className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#6f737b]">
                Observed & Compatible Chains ({flowData?.paths.length ?? 0})
              </div>
              {(flowData?.paths || []).map((p) => {
                const isSel = activePath?.path_id === p.path_id;
                return (
                  <button
                    key={p.path_id}
                    type="button"
                    onClick={() => {
                      setActiveEventIdx(-1);
                      setSelectedPathId(p.path_id);
                    }}
                    className={`w-full text-left p-3 rounded-[10px] border transition-colors space-y-1.5 ${
                      isSel ? 'border-[#ff3d00] bg-[#fff3ef]/50' : 'border-[#e3e6ed] bg-white hover:bg-[#f3f3f7]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className={`px-2 py-0.5 rounded-[6px] font-mono text-[9.5px] ${
                          ATTRIBUTION_BADGES[p.attribution_status] || 'bg-[#f3f3f7] text-[#60646c]'
                        }`}
                      >
                        {p.attribution_status.replace(/_/g, ' ')}
                      </span>
                      <span className="font-mono text-[12px] font-bold text-[#15191e]">
                        {formatINR(p.path_min_amount)}
                      </span>
                    </div>
                    <div className="mono-id text-[11px] text-[#15191e] break-all leading-relaxed">
                      {p.path_nodes.join(' → ')}
                    </div>
                    <div className="flex items-center justify-between text-[11px] text-[#60646c]">
                      <span>{p.hop_count} hop(s) • {p.direction}</span>
                      <span className="font-mono">{p.time_span_hours}h span</span>
                    </div>
                  </button>
                );
              })}
            </div>

            {/* Selected Path Hop-by-Hop Details Table (Section 8.4) */}
            {activePath && (
              <div className="space-y-2 pt-2 border-t border-[#e3e6ed]">
                <div className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#6f737b]">
                  Hop-by-Hop Evidence Table ({activePath.path_id})
                </div>
                <div className="space-y-2">
                  {activePath.hops.map((h) => (
                    <div key={`${activePath.path_id}-${h.hop_index}`} className="p-2.5 rounded-[9px] border border-[#e3e6ed] bg-[#fcfcfd] space-y-1 text-[11.5px]">
                      <div className="flex items-center justify-between">
                        <span className="font-mono text-[10px] text-[#ff3d00]">HOP {h.hop_index}</span>
                        <span className="font-mono font-bold text-[#15191e]">{formatINR(h.gross_amount)}</span>
                      </div>
                      <div className="mono-id text-[#15191e]">
                        {h.source_id} → {h.target_id}
                      </div>
                      <div className="flex items-center justify-between text-[#60646c]">
                        <span>Channel: <strong className="font-mono text-[#15191e]">{h.channel || '—'}</strong></span>
                        <span>{h.txn_count} txn(s)</span>
                      </div>
                      <div className="text-[10.5px] font-mono text-[#6f737b]">
                        Time: {formatObservedTimestamp(h.first_ts)}
                      </div>
                      <div className="text-[10.5px] font-mono text-[#6f737b] truncate">
                        Ref: {h.supporting_txn_ids?.[0] || 'graph_v1/edges.parquet'} • Source: data/graph_v1/edges.parquet
                      </div>
                    </div>
                  ))}
                </div>
                {activePath.terminal_visibility_gap && (
                  <div className="p-2.5 rounded-[8px] bg-amber-50 border border-amber-200 text-[11px] text-amber-900">
                    Visibility boundary: {activePath.terminal_visibility_gap}
                  </div>
                )}
              </div>
            )}
          </div>
        </aside>
      </div>

      {/* Linked Chronological Money-Flow Playback Timeline Strip (Section 8.5) */}
      <div className="h-[68px] px-4 bg-[#08101c] border-t border-[#182232] flex items-center gap-4 flex-shrink-0">
        <div className="flex items-center gap-1.5 flex-shrink-0">
          <button
            type="button"
            onClick={() => setActiveEventIdx((i) => Math.max(0, i - 1))}
            disabled={hopEvents.length === 0}
            className="p-1.5 rounded-[7px] bg-[#121d2f] border border-[#1f2b3d] text-[#b9bbc6] hover:text-white disabled:opacity-40"
            title="Previous transfer"
          >
            <SkipBack className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => {
              if (hopEvents.length === 0) return;
              if (!isPlaying && (activeEventIdx < 0 || activeEventIdx >= hopEvents.length - 1)) {
                setActiveEventIdx(0);
              }
              setIsPlaying((p) => !p);
            }}
            disabled={hopEvents.length === 0}
            className="h-8 px-3 rounded-[8px] bg-[#ff3d00] text-white text-[12px] font-medium inline-flex items-center gap-1.5 hover:bg-[#ff6b18] disabled:opacity-40"
          >
            {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            <span>{isPlaying ? 'Pause' : 'Replay Flow'}</span>
          </button>
          <button
            type="button"
            onClick={() => setActiveEventIdx((i) => Math.min(hopEvents.length - 1, i + 1))}
            disabled={hopEvents.length === 0}
            className="p-1.5 rounded-[7px] bg-[#121d2f] border border-[#1f2b3d] text-[#b9bbc6] hover:text-white disabled:opacity-40"
            title="Next transfer"
          >
            <SkipForward className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* Chronological Event Scrubber Chips */}
        <div className="flex-1 min-w-0 flex items-center gap-2 overflow-x-auto dark-canvas-scroll py-1">
          {hopEvents.length === 0 ? (
            <span className="font-mono text-[11px] text-[#8b8d98]">No chronological transfer events in current slice.</span>
          ) : (
            hopEvents.map((ev, idx) => {
              const isCur = idx === activeEventIdx;
              return (
                <button
                  key={ev.eventKey}
                  type="button"
                  onClick={() => {
                    setIsPlaying(false);
                    setActiveEventIdx(idx);
                  }}
                  className={`flex-shrink-0 px-2.5 py-1.5 rounded-[8px] border text-left transition-colors ${
                    isCur
                      ? 'bg-[#ff3d00]/20 border-[#ff3d00] text-white'
                      : 'bg-[#0e1828] border-[#1f2b3d] text-[#b9bbc6] hover:border-[#49648a]'
                  }`}
                >
                  <div className="font-mono text-[10px] text-[#ff5900]">
                    {ev.firstTs?.slice(0, 10)} · {formatINR(ev.amount)}
                  </div>
                  <div className="font-mono text-[10px] truncate max-w-[180px]">
                    {ev.sourceId} → {ev.targetId}
                  </div>
                </button>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
};
