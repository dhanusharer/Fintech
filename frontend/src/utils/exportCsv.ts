/**
 * exportCsv.ts
 * Generates masked CSV export for Evidence Assertions and Account Summary.
 * Strictly adheres to PII masking standards (no raw PAN, Aadhaar, or unmasked names).
 */
import type { AccountDossier, RiskAssessment, EvidenceAssertion } from '../types';

export function buildEvidenceCSVString(
  dossier: AccountDossier,
  risk: RiskAssessment,
  assertions: EvidenceAssertion[] = []
): string {
  const headers = [
    'assertion_id',
    'assertion_type',
    'claim_code',
    'title',
    'description',
    'value',
    'unit',
    'identity_resolution_status',
    'source_refs',
    'observation_window',
    'transformation_id',
    'limitations',
    'created_at',
  ];

  const escapeCSV = (val: any): string => {
    if (val === null || val === undefined) return '""';
    let str = typeof val === 'object' ? JSON.stringify(val) : String(val);
    // Neutralize CSV formula injection (OWASP guideline: prefix =, +, -, @, \t, \r with single quote)
    if (/^[=+\-@\t\r]/.test(str)) {
      str = "'" + str;
    }
    return `"${str.replace(/"/g, '""')}"`;
  };

  const rows: string[] = [
    // Metadata Header Comments & Regulatory Disclaimers
    `# MULE-X EVIDENCE EXPORT (RESEARCH PROTOTYPE EVALUATION)`,
    `# Dataset: RBIH NFPC Phase 2 Challenge Dataset (Synthetically Augmented / Anonymized)`,
    `# Account ID: ${dossier.account_id}`,
    `# Risk Score: ${risk.model_score.toFixed(4)} (${risk.risk_tier})`,
    `# Model Version: ${risk.model_version} | Feature Version: ${risk.feature_version}`,
    `# Customer: ${dossier.customer?.masked_name || 'N/A'} (Masked)`,
    `# Branch: #${dossier.branch?.branch_code || 'N/A'} (${dossier.branch?.branch_city || 'N/A'})`,
    `# Exported: ${new Date().toISOString()}`,
    `# Compliance Notice: Not connected to live production banking. External AML expert validation pending.`,
    headers.join(','),
  ];

  for (const a of assertions) {
    const row = [
      escapeCSV(a.assertion_id),
      escapeCSV(a.assertion_type),
      escapeCSV(a.claim_code),
      escapeCSV(a.title),
      escapeCSV(a.description),
      escapeCSV(a.value),
      escapeCSV(a.unit),
      escapeCSV(a.identity_resolution_status),
      escapeCSV((a.source_refs || []).join('; ')),
      escapeCSV(a.observation_window),
      escapeCSV(a.transformation_id),
      escapeCSV(a.limitations),
      escapeCSV(a.created_at),
    ];
    rows.push(row.join(','));
  }

  return rows.join('\n');
}

export function generateEvidenceCSV(
  dossier: AccountDossier,
  risk: RiskAssessment,
  assertions: EvidenceAssertion[] = []
): void {
  const csvContent = 'data:text/csv;charset=utf-8,' + encodeURIComponent(buildEvidenceCSVString(dossier, risk, assertions));
  if (typeof document !== 'undefined') {
    const downloadLink = document.createElement('a');
    downloadLink.setAttribute('href', csvContent);
    downloadLink.setAttribute('download', `MULEX_Evidence_${dossier.account_id}.csv`);
    document.body.appendChild(downloadLink);
    downloadLink.click();
    document.body.removeChild(downloadLink);
  }
}
