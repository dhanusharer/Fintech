import React, { useEffect, useRef, useState } from 'react';
import cytoscape, { Core, EventObject } from 'cytoscape';
import { CytoscapeGraphResponse, CytoscapeNodeData, NodeType } from '../../types';
import { apiClient } from '../../api/client';
import { formatINR, formatRiskScore, getNodeColor } from '../../utils/formatters';
import {
  Share2,
  AlertTriangle,
  Info,
  Maximize2,
  Minimize2,
  ZoomIn,
  ZoomOut,
  RotateCcw,
  X,
  Layers,
} from 'lucide-react';

interface Props {
  accountId: string;
}

export const NetworkView: React.FC<Props> = ({ accountId }) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const cyRef = useRef<Core | null>(null);

  const [graphData, setGraphData] = useState<CytoscapeGraphResponse | null>(null);
  const [selectedNode, setSelectedNode] = useState<CytoscapeNodeData | null>(null);
  const [maxCps, setMaxCps] = useState<number>(30);
  const [isLoading, setIsLoading] = useState<boolean>(true);

  // Fetch graph data
  useEffect(() => {
    setIsLoading(true);
    apiClient
      .getAccountNetwork(accountId, { max_counterparties: maxCps })
      .then((res) => {
        setGraphData(res);
        setIsLoading(false);
      })
      .catch((err) => {
        console.error('Failed to load graph:', err);
        setIsLoading(false);
      });
  }, [accountId, maxCps]);

  // Initialize and update Cytoscape canvas
  useEffect(() => {
    if (!containerRef.current || !graphData || isLoading) return;

    if (cyRef.current) {
      try {
        cyRef.current.stop();
        cyRef.current.destroy();
      } catch {
        // Ignore teardown race during tab switch
      }
      cyRef.current = null;
    }

    // Prepare Cytoscape elements
    const rawNodes = (graphData.elements?.nodes || []) as any[];
    const rawEdges = (graphData.elements?.edges || []) as any[];

    const elements = [
      ...rawNodes.map((n) => ({
        data: {
          ...n.data,
          color: getNodeColor(n.data?.node_type),
          borderColor: n.data?.is_seed_account ? '#38BDF8' : 'rgba(255,255,255,0.2)',
          borderWidth: n.data?.is_seed_account ? 4 : 1,
          size: n.data?.is_seed_account ? 50 : 35,
        },
      })),
      ...rawEdges.map((e) => ({
        data: {
          ...e.data,
          width: Math.min(8, Math.max(1.5, Math.log10((e.data?.total_amount || 0) + 1))),
          color: e.data?.direction === 'inflow' ? '#10B981' : '#EF4444',
        },
      })),
    ];

    const cy = cytoscape({
      container: containerRef.current,
      elements,
      style: [
        {
          selector: 'node',
          style: {
            'background-color': 'data(color)',
            label: 'data(label)',
            color: '#F1F5F9',
            'font-size': '10px',
            'font-family': 'JetBrains Mono, monospace',
            'text-valign': 'bottom',
            'text-margin-y': 5,
            width: 'data(size)',
            height: 'data(size)',
            'border-color': 'data(borderColor)',
            'border-width': 'data(borderWidth)',
            'text-background-color': '#080C14',
            'text-background-opacity': 0.85,
            'text-background-padding': '2px',
            'text-background-shape': 'roundrectangle',
          },
        },
        {
          selector: 'edge',
          style: {
            width: 'data(width)',
            'line-color': 'data(color)',
            'target-arrow-color': 'data(color)',
            'target-arrow-shape': 'triangle',
            'curve-style': 'bezier',
            opacity: 0.65,
            'arrow-scale': 0.8,
          },
        },
        {
          selector: 'node:selected',
          style: {
            'border-color': '#FFFFFF',
            'border-width': 4,
            'border-opacity': 1,
          },
        },
      ],
      layout: {
        name: 'cose',
        animate: false,
        nodeDimensionsIncludeLabels: true,
        idealEdgeLength: 100,
        nodeOverlap: 20,
        refresh: 20,
        fit: true,
        padding: 40,
        randomize: false,
        componentSpacing: 100,
        nodeRepulsion: 400000,
        edgeElasticity: 100,
        nestingFactor: 5,
        gravity: 80,
        numIter: 1000,
        initialTemp: 200,
        coolingFactor: 0.95,
        minTemp: 1.0,
      },
      minZoom: 0.3,
      maxZoom: 3,
    });

    // Handle node clicks
    cy.on('tap', 'node', (evt: EventObject) => {
      const nodeData = evt.target.data() as CytoscapeNodeData;
      setSelectedNode(nodeData);
    });

    cy.on('tap', (evt: EventObject) => {
      if (evt.target === cy) {
        setSelectedNode(null);
      }
    });

    cyRef.current = cy;

    return () => {
      try {
        cy.stop();
        cy.destroy();
      } catch {
        // Ignore teardown race when unmounting cytoscape canvas
      }
      if (cyRef.current === cy) {
        cyRef.current = null;
      }
    };
  }, [graphData, isLoading]);

  const handleZoomIn = () => cyRef.current?.zoom(cyRef.current.zoom() * 1.2);
  const handleZoomOut = () => cyRef.current?.zoom(cyRef.current.zoom() * 0.8);
  const handleReset = () => cyRef.current?.fit();

  return (
    <div className="space-y-4">
      {/* 1. Mandatory Bounded Fund Tracing Limitation Banner */}
      <div className="p-3.5 rounded-xl bg-sky-500/10 border border-sky-500/20 text-xs text-sky-200 flex items-start space-x-2.5">
        <Info className="w-4 h-4 text-sky-400 mt-0.5 flex-shrink-0" />
        <div>
          <span className="font-bold text-sky-300 block">Bounded Bipartite Graph Semantics</span>
          <p>{graphData?.fund_tracing_limitations || 'Multi-hop fund tracing is strictly bounded to observable ledger accounts.'}</p>
        </div>
      </div>

      {/* 2. Interactive Graph Workspace */}
      <div className="relative glass-panel rounded-xl overflow-hidden border border-border h-[520px]">
        {/* Floating Canvas Controls */}
        <div className="absolute top-4 left-4 z-10 flex items-center space-x-2 bg-[#080C14]/90 p-1.5 rounded-lg border border-border backdrop-blur-md">
          <button
            onClick={handleZoomIn}
            className="p-1.5 rounded hover:bg-surface-raised text-slate-300 hover:text-white transition-colors"
            title="Zoom In"
          >
            <ZoomIn className="w-4 h-4" />
          </button>
          <button
            onClick={handleZoomOut}
            className="p-1.5 rounded hover:bg-surface-raised text-slate-300 hover:text-white transition-colors"
            title="Zoom Out"
          >
            <ZoomOut className="w-4 h-4" />
          </button>
          <button
            onClick={handleReset}
            className="p-1.5 rounded hover:bg-surface-raised text-slate-300 hover:text-white transition-colors"
            title="Reset View"
          >
            <RotateCcw className="w-4 h-4" />
          </button>
          <div className="h-4 w-px bg-border mx-1" />
          <label className="flex items-center space-x-1.5 text-[11px] font-mono text-slate-400 px-1.5">
            <span>Max CPs:</span>
            <select
              aria-label="Max Counterparties"
              value={maxCps}
              onChange={(e) => setMaxCps(Number(e.target.value))}
              className="bg-[#0F172A] border border-border rounded px-1.5 py-0.5 text-white text-[11px] focus:outline-none focus:border-sky-500"
            >
              <option value={10}>10</option>
              <option value={20}>20</option>
              <option value={30}>30</option>
              <option value={50}>50</option>
            </select>
          </label>
        </div>

        {/* Floating Node Taxonomy Legend */}
        <div className="absolute top-4 right-4 z-10 bg-[#080C14]/90 p-3 rounded-xl border border-border backdrop-blur-md text-xs font-mono space-y-1.5 shadow-xl">
          <span className="text-[10px] text-slate-400 uppercase font-bold block mb-1">Node Taxonomy</span>
          <div className="flex items-center space-x-2">
            <span className="w-2.5 h-2.5 rounded-full bg-emerald-400" />
            <span className="text-white">ACCOUNT (Verified)</span>
          </div>
          <div className="flex items-center space-x-2">
            <span className="w-2.5 h-2.5 rounded-full bg-amber-400" />
            <span className="text-slate-300">UNRESOLVED_ACCOUNT</span>
          </div>
          <div className="flex items-center space-x-2">
            <span className="w-2.5 h-2.5 rounded-full bg-sky-400" />
            <span className="text-slate-300">EXTERNAL_CP (75%)</span>
          </div>
          <div className="flex items-center space-x-2">
            <span className="w-2.5 h-2.5 rounded-full bg-purple-400" />
            <span className="text-slate-300">FOREIGN_CP (1%)</span>
          </div>
        </div>

        {/* Cytoscape Canvas Container (kept mounted so Cytoscape DOM never races React unmount) */}
        <div ref={containerRef} className="w-full h-full bg-[#06090F]" />
        {isLoading && (
          <div className="absolute inset-0 z-10 bg-[#06090F]/80 backdrop-blur-xs flex items-center justify-center font-mono text-sm text-slate-400">
            <div className="inline-block animate-spin rounded-full h-6 w-6 border-2 border-sky-400 border-t-transparent mr-2" />
            Constructing 1-hop heterogeneous bipartite network...
          </div>
        )}

        {/* Floating Node Inspector Drawer */}
        {selectedNode && (
          <div className="absolute bottom-4 left-4 right-4 sm:right-auto sm:w-80 z-20 glass-panel p-4 rounded-xl border border-sky-500/30 shadow-2xl space-y-3 bg-[#0B1120]/95 backdrop-blur-lg">
            <div className="flex items-center justify-between border-b border-border pb-2">
              <div className="flex items-center space-x-2">
                <span
                  className="w-3 h-3 rounded-full"
                  style={{ backgroundColor: getNodeColor(selectedNode.node_type) }}
                />
                <span className="font-mono font-bold text-white text-sm truncate">
                  {selectedNode.id}
                </span>
              </div>
              <button
                onClick={() => setSelectedNode(null)}
                className="text-slate-400 hover:text-white p-1 rounded hover:bg-surface-raised"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="space-y-1.5 text-xs font-mono">
              <div className="flex justify-between text-slate-400">
                <span>Node Type:</span>
                <span className="text-white font-bold">{selectedNode.node_type}</span>
              </div>
              {selectedNode.is_seed_account && (
                <div className="flex justify-between text-sky-400 font-bold">
                  <span>Role:</span>
                  <span>INVESTIGATED SEED</span>
                </div>
              )}
              {selectedNode.risk_score !== null && selectedNode.risk_score !== undefined && (
                <div className="flex justify-between text-amber-400 font-bold">
                  <span>Risk Score:</span>
                  <span>{formatRiskScore(selectedNode.risk_score)} ({selectedNode.risk_tier})</span>
                </div>
              )}
              <div className="flex justify-between text-slate-400">
                <span>Connected Degree:</span>
                <span className="text-white font-bold">{selectedNode.degree} links</span>
              </div>
              <div className="flex justify-between text-emerald-400">
                <span>Total Inflow:</span>
                <span className="font-bold">{formatINR(selectedNode.total_inflow)}</span>
              </div>
              <div className="flex justify-between text-red-400">
                <span>Total Outflow:</span>
                <span className="font-bold">{formatINR(selectedNode.total_outflow)}</span>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Summary Footer */}
      <div className="flex items-center justify-between text-xs font-mono text-slate-400 px-1">
        <span>Graph Representation: <strong className="text-white">{graphData?.graph_semantics}</strong></span>
        <span>Bounded Subgraph: <strong className="text-white">{graphData?.node_count} nodes</strong>, <strong className="text-white">{graphData?.edge_count} edges</strong></span>
      </div>
    </div>
  );
};
