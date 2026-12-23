import { RiskTier, NodeType } from '../types';

export function formatINR(val?: number | null): string {
  if (val === undefined || val === null || isNaN(val)) return '₹ 0.00';
  return new Intl.NumberFormat('en-IN', {
    style: 'currency',
    currency: 'INR',
    maximumFractionDigits: 2,
  }).format(val);
}

export function formatPercent(val?: number | null): string {
  if (val === undefined || val === null || isNaN(val)) return '0.0%';
  return `${(val * 100).toFixed(1)}%`;
}

export function formatRiskScore(score?: number | null): string {
  if (score === undefined || score === null || isNaN(score)) return '0.0000';
  return score.toFixed(4);
}

export function getRiskTierBadge(tier: RiskTier): {
  bg: string;
  text: string;
  border: string;
  glow: string;
} {
  switch (tier) {
    case 'CRITICAL':
      return {
        bg: 'bg-red-500/15',
        text: 'text-red-400',
        border: 'border-red-500/30',
        glow: 'shadow-[0_0_12px_rgba(239,68,68,0.25)]',
      };
    case 'HIGH':
      return {
        bg: 'bg-orange-500/15',
        text: 'text-orange-400',
        border: 'border-orange-500/30',
        glow: 'shadow-[0_0_12px_rgba(249,115,22,0.25)]',
      };
    case 'MEDIUM':
      return {
        bg: 'bg-amber-500/15',
        text: 'text-amber-400',
        border: 'border-amber-500/30',
        glow: 'shadow-[0_0_12px_rgba(245,158,11,0.25)]',
      };
    case 'LOW':
    default:
      return {
        bg: 'bg-emerald-500/15',
        text: 'text-emerald-400',
        border: 'border-emerald-500/30',
        glow: 'shadow-[0_0_12px_rgba(16,185,129,0.25)]',
      };
  }
}

export function getNodeColor(type: NodeType): string {
  switch (type) {
    case 'ACCOUNT':
      return '#10B981'; // Emerald
    case 'UNRESOLVED_ACCOUNT_ENDPOINT':
      return '#F59E0B'; // Amber
    case 'FOREIGN_COUNTERPARTY':
      return '#A855F7'; // Purple
    case 'EXTERNAL_COUNTERPARTY':
    default:
      return '#38BDF8'; // Sky Blue
  }
}

export function maskPhone(phone?: string | null): string {
  if (!phone) return '+91 ******0000';
  const clean = phone.replace(/\D/g, '');
  if (clean.length >= 4) {
    const last4 = clean.slice(-4);
    return `+91 ******${last4}`;
  }
  return '+91 ******0000';
}

export function maskName(name?: string | null): string {
  if (!name) return 'A**** S****';
  const parts = name.trim().split(/\s+/);
  return parts
    .map((p) => (p.length > 1 ? `${p[0]}${'*'.repeat(Math.max(1, p.length - 1))}` : p))
    .join(' ');
}

