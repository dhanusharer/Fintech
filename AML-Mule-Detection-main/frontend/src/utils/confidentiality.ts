/**
 * Strict Confidentiality & Operational Status Translation Layer.
 *
 * BUSINESS REQUIREMENT 1.1:
 * Never expose ML evaluation metrics, prediction probabilities, individual/ensemble scores,
 * numerical account risk scores, confidence percentages, thresholds, or leaderboard rankings.
 *
 * This module translates internal triage/workflow records exclusively into honest
 * operational investigation statuses and evidence-based labels.
 */

export type OperationalStatus =
  | 'Investigation required'
  | 'Flagged for review'
  | 'Evidence identified'
  | 'Under investigation'
  | 'Awaiting verification'
  | 'Supervisor review'
  | 'Confirmed by investigator'
  | 'Cleared by investigator'
  | 'Escalated'
  | 'Closed'
  | 'Routine monitoring';

export type SignalOrigin = 'Model-generated suspicion' | 'Investigator-confirmed finding' | 'Observed transaction fact';

export function mapTierToOperationalStatus(
  tier?: string | null,
  caseStatus?: string | null,
  disposition?: string | null
): OperationalStatus {
  if (caseStatus) {
    const cs = caseStatus.toUpperCase();
    if (cs === 'CLOSED') {
      if (disposition === 'FIU_IND_STR_RECOMMENDED') return 'Confirmed by investigator';
      if (disposition === 'CLEARED' || disposition === 'FALSE_POSITIVE') return 'Cleared by investigator';
      return 'Closed';
    }
    if (cs === 'ESCALATED') return 'Supervisor review';
    if (cs === 'VERIFICATION_REQUIRED') return 'Awaiting verification';
    if (cs === 'UNDER_REVIEW' || cs === 'REOPENED') return 'Under investigation';
    if (cs === 'NEW') return 'Flagged for review';
  }
  const t = (tier || '').toUpperCase();
  if (t === 'CRITICAL' || t === 'P1_IMMEDIATE') return 'Investigation required';
  if (t === 'HIGH' || t === 'P2_PRIORITY') return 'Flagged for review';
  if (t === 'MEDIUM' || t === 'P3_STANDARD') return 'Evidence identified';
  return 'Routine monitoring';
}

export function getSignalOrigin(caseStatus?: string | null, disposition?: string | null): SignalOrigin {
  if (caseStatus?.toUpperCase() === 'CLOSED' && disposition) {
    return 'Investigator-confirmed finding';
  }
  return 'Model-generated suspicion';
}

export function getStatusBadgeClasses(status: OperationalStatus | string): string {
  switch (status) {
    case 'Investigation required':
    case 'Escalated':
    case 'Supervisor review':
      return 'bg-[#fff3ef] text-[#d93400] border border-[#ff3d00]/25';
    case 'Flagged for review':
    case 'Awaiting verification':
      return 'bg-amber-50 text-amber-800 border border-amber-200';
    case 'Under investigation':
    case 'Evidence identified':
      return 'bg-slate-100 text-[#15191e] border border-[#d4d9e4]';
    case 'Confirmed by investigator':
      return 'bg-[#15191e] text-[#fcfcfd] border border-[#15191e]';
    case 'Cleared by investigator':
    case 'Closed':
      return 'bg-emerald-50 text-emerald-800 border border-emerald-200';
    default:
      return 'bg-[#f3f3f7] text-[#60646c] border border-[#e3e6ed]';
  }
}

/**
 * Strip any legacy numeric score suffixes embedded in persisted backend text strings
 * (e.g., "(GBDT=0.9841)", "score=0.91", "probability 0.87", "confidence 94%").
 */
const CONFIDENTIAL_PATTERN =
  /\s*(?:\((?:GBDT|score|prob|risk|confidence|AUC|AP|F1|threshold)[^)]*\)|\b(?:GBDT|model[_\s]?score|risk[_\s]?score|calibrated[_\s]?probability|prediction[_\s]?score|confidence)\s*[:=]\s*[-+]?\d*\.?\d+%?)/gi;

export function sanitizeOperationalText(text?: string | null, fallback = ''): string {
  if (!text) return fallback;
  const cleaned = text.replace(CONFIDENTIAL_PATTERN, '').replace(/\s{2,}/g, ' ').trim();
  return cleaned || fallback;
}

/**
 * Mask sensitive account identifiers slightly when requested while keeping
 * investigator-usable prefix/suffix references.
 */
export function maskAccountReference(accountId: string): string {
  if (!accountId || accountId.length <= 8) return accountId;
  return `${accountId.slice(0, 6)}••${accountId.slice(-4)}`;
}

export function formatINR(amount: number | null | undefined): string {
  if (amount === null || amount === undefined || Number.isNaN(amount)) return '—';
  return new Intl.NumberFormat('en-IN', {
    style: 'currency',
    currency: 'INR',
    maximumFractionDigits: 2,
  }).format(amount);
}

export function formatCompactNumber(num: number | null | undefined): string {
  if (num === null || num === undefined || Number.isNaN(num)) return '—';
  const abs = Math.abs(num);
  if (abs >= 1_000_000_000_000) return `${(num / 1_000_000_000_000).toFixed(2)}T`;
  if (abs >= 1_000_000_000) return `${(num / 1_000_000_000).toFixed(2)}B`;
  if (abs >= 1_000_000) return `${(num / 1_000_000).toFixed(2)}M`;
  if (abs >= 1_000) return new Intl.NumberFormat('en-IN').format(Math.round(num));
  return String(num);
}

/**
 * Preserve original timestamp vs date-only precision without inventing exact times.
 */
export function formatObservedTimestamp(ts?: string | null): string {
  if (!ts) return '—';
  const raw = String(ts).trim();
  // Date-only strings (YYYY-MM-DD) keep date-only precision
  if (/^\d{4}-\d{2}-\d{2}$/.test(raw)) {
    return `${raw} (date precision)`;
  }
  const d = new Date(raw);
  if (Number.isNaN(d.getTime())) return raw;
  return d.toISOString().replace('T', ' ').slice(0, 19) + ' UTC';
}
