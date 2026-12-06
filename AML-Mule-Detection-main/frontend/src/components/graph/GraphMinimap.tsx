import React, { useEffect, useRef } from 'react';
import type cytoscape from 'cytoscape';
import { communityColor } from './graphIcons';

interface GraphMinimapProps {
  cyRef: React.MutableRefObject<cytoscape.Core | null>;
  revision: number;
}

/**
 * Interactive floating viewport minimap rendered on HTML5 Canvas.
 * Displays community topology, focus seed node in #ff3d00, and live draggable/clickable viewport box.
 */
export const GraphMinimap: React.FC<GraphMinimapProps> = ({ cyRef, revision }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const boundsRef = useRef<{ minX: number; minY: number; scale: number; padX: number; padY: number } | null>(null);

  useEffect(() => {
    const cy = cyRef.current;
    const canvas = canvasRef.current;
    if (!cy || !canvas) return;

    const draw = () => {
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      // Deep night backdrop
      ctx.fillStyle = '#060d18';
      ctx.fillRect(0, 0, w, h);

      const nodes = cy.nodes(':visible');
      if (nodes.length === 0) return;

      const bb = nodes.boundingBox({ includeLabels: false, includeOverlays: false });
      const bw = Math.max(bb.w, 100);
      const bh = Math.max(bb.h, 100);
      const pad = 14;
      const scale = Math.min((w - pad * 2) / bw, (h - pad * 2) / bh);
      const padX = (w - bw * scale) / 2;
      const padY = (h - bh * scale) / 2;
      boundsRef.current = { minX: bb.x1, minY: bb.y1, scale, padX, padY };

      const toX = (x: number) => padX + (x - bb.x1) * scale;
      const toY = (y: number) => padY + (y - bb.y1) * scale;

      // Subtle edges
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.18)';
      ctx.lineWidth = 0.7;
      cy.edges(':visible').forEach((e) => {
        const sp = e.source().position();
        const tp = e.target().position();
        ctx.beginPath();
        ctx.moveTo(toX(sp.x), toY(sp.y));
        ctx.lineTo(toX(tp.x), toY(tp.y));
        ctx.stroke();
      });

      // Nodes colored by community, seed node glowing in #ff3d00
      nodes.forEach((n) => {
        const pos = n.position();
        const isSeed = Boolean(n.data('is_seed'));
        const isSelected = n.selected();
        ctx.beginPath();
        ctx.arc(toX(pos.x), toY(pos.y), isSeed ? 4.2 : isSelected ? 3.5 : 2.1, 0, Math.PI * 2);
        ctx.fillStyle = isSeed
          ? '#ff3d00'
          : isSelected
          ? '#ff6b18'
          : communityColor(n.data('community_id'));
        ctx.fill();
      });

      // Live viewport rectangle
      const ext = cy.extent();
      const vx1 = toX(ext.x1);
      const vy1 = toY(ext.y1);
      const vw = (ext.x2 - ext.x1) * scale;
      const vh = (ext.y2 - ext.y1) * scale;
      ctx.strokeStyle = '#ff3d00';
      ctx.lineWidth = 1.25;
      ctx.fillStyle = 'rgba(255, 61, 0, 0.08)';
      ctx.fillRect(vx1, vy1, vw, vh);
      ctx.strokeRect(vx1, vy1, vw, vh);
    };

    draw();
    cy.on('pan zoom position layoutstop select unselect', draw);
    return () => {
      cy.off('pan zoom position layoutstop select unselect', draw);
    };
  }, [cyRef, revision]);

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const cy = cyRef.current;
    const canvas = canvasRef.current;
    const b = boundsRef.current;
    if (!cy || !canvas || !b) return;
    const rect = canvas.getBoundingClientRect();
    const cx = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const cyPx = ((e.clientY - rect.top) / rect.height) * canvas.height;
    const modelX = (cx - b.padX) / b.scale + b.minX;
    const modelY = (cyPx - b.padY) / b.scale + b.minY;
    const zoom = cy.zoom();
    cy.pan({
      x: cy.width() / 2 - modelX * zoom,
      y: cy.height() / 2 - modelY * zoom,
    });
  };

  return (
    <div className="rounded-[10px] border border-[#1f2b3d] bg-[#060d18]/95 shadow-lg overflow-hidden">
      <div className="px-2.5 py-1 border-b border-[#182232] flex items-center justify-between">
        <span className="font-mono text-[9.5px] uppercase tracking-[0.06em] text-[#b9bbc6]">
          Network Minimap
        </span>
        <span className="font-mono text-[9px] text-[#ff5900]">CLICK TO PAN</span>
      </div>
      <canvas
        ref={canvasRef}
        width={196}
        height={126}
        onClick={handleClick}
        className="block cursor-crosshair"
        aria-label="Graph overview minimap"
      />
    </div>
  );
};
