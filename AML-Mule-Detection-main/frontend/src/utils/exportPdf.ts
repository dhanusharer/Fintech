import jsPDF from 'jspdf';
import { AccountDossier, AccountEvidence, RiskAssessment } from '../types';
import { formatRiskScore } from './formatters';

export function generateDossierPDF(
  dossier: AccountDossier,
  risk: RiskAssessment,
  evidence?: AccountEvidence | null
) {
  const doc = new jsPDF();
  const margin = 20;
  let y = 20;

  // Header
  doc.setFontSize(20);
  doc.setTextColor(15, 23, 42);
  doc.text('MULE-X INTELLIGENCE WORKBENCH', margin, y);
  y += 7;

  doc.setFontSize(9);
  doc.setTextColor(100, 116, 139);
  doc.text('RESEARCH PROTOTYPE DOSSIER - RBIH NFPC PHASE 2 CHALLENGE DATASET', margin, y);
  y += 12;

  // Horizontal line
  doc.setDrawColor(203, 213, 225);
  doc.setLineWidth(0.5);
  doc.line(margin, y, 190, y);
  y += 10;

  // Account & Risk Overview Box
  doc.setFontSize(12);
  doc.setTextColor(15, 23, 42);
  doc.text(`Account ID: ${dossier.account_id}`, margin, y);
  doc.text(`Risk Tier: ${risk.risk_tier}`, 130, y);
  y += 6;

  doc.setFontSize(10);
  doc.setTextColor(71, 85, 105);
  doc.text(`Model Score: ${formatRiskScore(risk.model_score)} / 1.0000`, margin, y);
  doc.text(`Status: ${dossier.account_status.toUpperCase()}`, 130, y);
  y += 6;

  doc.text(`Leading Typology: ${evidence?.primary_typology || 'Elevated Risk Pattern'}`, margin, y);
  doc.text(`Policy Action: ${risk.model_score >= 0.85 ? 'IMMEDIATE_DEBIT_FREEZE_REVIEW' : 'ENHANCED_DUE_DILIGENCE'}`, 130, y);
  y += 10;

  // Customer Profile
  doc.setFontSize(11);
  doc.setTextColor(15, 23, 42);
  doc.text('1. Masked Customer Profile', margin, y);
  y += 6;

  doc.setFontSize(9);
  doc.setTextColor(71, 85, 105);
  doc.text(`Masked Name: ${dossier.customer?.masked_name || 'N/A'}`, margin + 5, y);
  doc.text(`Customer Age: ${dossier.customer?.customer_age || 'N/A'} yrs`, 130, y);
  y += 5;

  doc.text(`Masked Phone: ${dossier.customer?.masked_phone || 'N/A'}`, margin + 5, y);
  doc.text(`Relationship: ${dossier.customer?.relationship_years || 'N/A'} yrs`, 130, y);
  y += 5;

  doc.text(`Address: ${dossier.customer?.masked_address || 'N/A'}`, margin + 5, y);
  y += 5;

  doc.text(`KYC Compliant: ${dossier.kyc_compliant ? 'YES' : 'NO'} | PAN: ${dossier.customer?.pan_available ? 'ON FILE' : 'MISSING'} | Aadhaar: ${dossier.customer?.aadhaar_available ? 'ON FILE' : 'MISSING'}`, margin + 5, y);
  y += 10;

  // Branch Profile
  doc.setFontSize(11);
  doc.setTextColor(15, 23, 42);
  doc.text('2. Servicing Branch Metadata', margin, y);
  y += 6;

  doc.setFontSize(9);
  doc.setTextColor(71, 85, 105);
  doc.text(`Branch Code: #${dossier.branch?.branch_code || 'N/A'} (${dossier.branch?.branch_city || 'N/A'}, ${dossier.branch?.branch_state || 'N/A'})`, margin + 5, y);
  doc.text(`Classification: ${dossier.branch?.branch_type || 'N/A'}`, 130, y);
  y += 10;

  // AML Indicators Table
  doc.setFontSize(11);
  doc.setTextColor(15, 23, 42);
  doc.text('3. Observed AML Risk Indicators', margin, y);
  y += 6;

  doc.setFontSize(8);
  doc.setTextColor(30, 41, 59);
  const indicators = evidence?.indicators || [];
  if (indicators.length === 0) {
    doc.text('• No explicit AML indicators flagged for this analytical record.', margin + 5, y);
    y += 5;
  } else {
    indicators.forEach((ind) => {
      const code = ind.indicator_id || 'IND';
      const obsStr = typeof ind.observed_value === 'object' ? JSON.stringify(ind.observed_value) : String(ind.observed_value);
      const refStr = typeof ind.threshold_value === 'object' ? JSON.stringify(ind.threshold_value) : String(ind.threshold_value || 'Baseline');
      const sev = ind.severity || 'MEDIUM';
      doc.text(`• [${code}] ${ind.name} (Obs: ${obsStr} vs Thresh: ${refStr}) - [${sev}]`, margin + 5, y);
      y += 5;
    });
  }

  y += 5;

  // Disclaimers
  doc.setFontSize(7.5);
  doc.setTextColor(148, 163, 184);
  doc.text('EVIDENTIARY & RESEARCH DISCLAIMER: Prototype evaluated on RBIH NFPC Phase 2 challenge dataset; not live core banking.', margin, y);
  y += 4;
  doc.text('Model scores and indicators are decision-support ranking metrics; external AML compliance validation pending.', margin, y);
  y += 8;

  // Footer
  doc.setFontSize(8);
  doc.setTextColor(100, 116, 139);
  doc.text(`Generated on: ${new Date().toISOString()} | MULE-X Analytical Platform v1.2.0`, margin, y);

  doc.save(`MULEX_Dossier_${dossier.account_id}.pdf`);
}
