import React from 'react';
import {
  Database,
  FileSpreadsheet,
  CheckCircle,
  AlertTriangle,
  ArrowRight,
  ShieldCheck,
  Layers,
  PieChart,
} from 'lucide-react';

export const DatasetAudit: React.FC = () => {
  const tableInventory = [
    { name: 'accounts.parquet', rows: '160,153', keys: 'account_id (100% unique)', coverage: '100% Linkage', status: 'PASS' },
    { name: 'customers.parquet', rows: '159,416', keys: 'customer_id (100% unique)', coverage: '100% Demographics', status: 'PASS' },
    { name: 'customer_account_linkage.parquet', rows: '160,153', keys: 'account_id / customer_id', coverage: '100% Bidirectional', status: 'PASS' },
    { name: 'demographics.parquet', rows: '159,416', keys: 'customer_id (100% unique)', coverage: '100% Customers', status: 'PASS' },
    { name: 'accounts-additional.parquet', rows: '160,153', keys: 'account_id (100% unique)', coverage: '100% Accounts', status: 'PASS' },
    { name: 'branch.parquet', rows: '9,000', keys: 'branch_code (100% unique)', coverage: '100% Accounts', status: 'PASS' },
    { name: 'transactions/ (396 parts)', rows: '397,875,323', keys: 'transaction_id', coverage: '5-Year (2020-2025)', status: 'PASS' },
    { name: 'transactions_additional/ (311 parts)', rows: '397,875,323', keys: '1:1 Txn ID match', coverage: 'Running Balances', status: 'PASS' },
    { name: 'train_labels.parquet (Evaluation)', rows: '96,091', keys: 'account_id', coverage: '2,683 mules (2.79%)', status: 'ISOLATED' },
    { name: 'test_accounts.parquet (Inference)', rows: '64,062', keys: 'account_id', coverage: '100% Unlabeled', status: 'PASS' },
  ];

  const cpDistribution = [
    { type: 'CP_###### (Domestic Merchants & Endpoints)', count: '105,683', pct: '74.97%', meaning: 'Non-account external endpoints' },
    { type: 'ACCT_###### (Matched Master Accounts)', count: '27,446', pct: '19.47%', meaning: 'Verified intra-bank transfers' },
    { type: 'ACCT_###### (Unresolved Closed/Pool Accounts)', count: '6,827', pct: '4.84%', meaning: 'Core banking format (unmapped in KYC)' },
    { type: 'CP_FOREIGN_#### (Cross-Border Endpoints)', count: '1,000', pct: '0.71%', meaning: 'International remittances' },
  ];

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
      {/* Header */}
      <div className="border-b border-border pb-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center space-x-3">
            <Database className="w-7 h-7 text-sky-400" />
            <h1 className="text-2xl font-bold tracking-tight text-white">
              Dataset Manifest & Empirical Integrity Ledger
            </h1>
          </div>
          <span className="px-2.5 py-1 rounded-full text-xs font-mono font-semibold bg-amber-500/10 text-amber-400 border border-amber-500/30">
            Static Reference Snapshot (Audit Baseline)
          </span>
        </div>
        <p className="text-sm text-slate-400 mt-1">
          Catalog of verified Parquet tables, counterparty namespace mapping coverage, and negative transaction mechanics.
        </p>
      </div>

      {/* Explicit Static Reference Notice */}
      <div className="p-4 rounded-xl bg-amber-500/10 border border-amber-500/20 text-xs font-mono text-amber-200/90 flex items-start gap-3">
        <AlertTriangle className="w-4 h-4 text-amber-400 flex-shrink-0 mt-0.5" />
        <p className="leading-relaxed">
          <strong className="text-amber-300">Static Audit Reference Notice:</strong> Table row counts, 140,957 counterparty taxonomy breakdowns, and negative transaction ledger counts below are static reference benchmarks recorded from the frozen RBIH NFPC Phase 2 dataset audit (<code className="text-sky-300">scripts/audit_dataset.py</code>), not live-queried API telemetry.
        </p>
      </div>

      {/* 1. Structural Parquet Manifest Table */}
      <div className="glass-panel rounded-xl overflow-hidden border border-border">
        <div className="px-5 py-4 border-b border-border bg-[#0B1120] flex items-center justify-between">
          <h3 className="text-sm font-bold uppercase tracking-wider text-slate-200 flex items-center gap-2">
            <FileSpreadsheet className="w-4 h-4 text-emerald-400" />
            Parquet Table Inventory & Referential Integrity
          </h3>
          <span className="text-xs font-mono text-emerald-400 bg-emerald-500/10 px-2 py-0.5 rounded border border-emerald-500/20">
            All Tables Verified
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead className="bg-[#080C14] uppercase text-slate-400 border-b border-border">
              <tr>
                <th className="py-3 px-4">Table / Partition Path</th>
                <th className="py-3 px-4">Verified Row Count</th>
                <th className="py-3 px-4">Primary / Foreign Keys</th>
                <th className="py-3 px-4">Referential Coverage</th>
                <th className="py-3 px-4 text-right">Integrity Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/60">
              {tableInventory.map((t) => (
                <tr key={t.name} className="hover:bg-surface-raised/40 transition-colors">
                  <td className="py-3 px-4 font-bold text-white">{t.name}</td>
                  <td className="py-3 px-4 text-sky-300 font-bold">{t.rows}</td>
                  <td className="py-3 px-4 text-slate-300">{t.keys}</td>
                  <td className="py-3 px-4 text-slate-400">{t.coverage}</td>
                  <td className="py-3 px-4 text-right">
                    <span
                      className={`px-2 py-0.5 rounded font-bold ${
                        t.status === 'PASS'
                          ? 'bg-emerald-500/15 text-emerald-400 border border-emerald-500/30'
                          : 'bg-indigo-500/15 text-indigo-400 border border-indigo-500/30'
                      }`}
                    >
                      {t.status}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* 2. Counterparty Taxonomy Breakdown */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="glass-panel p-6 rounded-xl border border-border space-y-4">
          <h3 className="text-sm font-bold uppercase tracking-wider text-slate-200 flex items-center gap-2">
            <Layers className="w-4 h-4 text-sky-400" />
            140,957 Counterparty Namespace Analysis
          </h3>
          <p className="text-xs text-slate-300">
            Exhaustive distinct counterparty identification across all 397.8M transactions proved that 75% of endpoints are external non-account merchants:
          </p>

          <div className="space-y-2 pt-2 text-xs font-mono">
            {cpDistribution.map((cp) => (
              <div key={cp.type} className="p-3 rounded-lg bg-[#080C14] border border-border flex items-center justify-between">
                <div>
                  <span className="text-white font-bold block">{cp.type}</span>
                  <span className="text-slate-400 text-[11px]">{cp.meaning}</span>
                </div>
                <div className="text-right">
                  <span className="text-sky-400 font-bold block">{cp.count}</span>
                  <span className="text-slate-500 text-[10px]">{cp.pct}</span>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* 3. Negative Transaction Ledger Mechanics */}
        <div className="glass-panel p-6 rounded-xl border border-border space-y-4">
          <h3 className="text-sm font-bold uppercase tracking-wider text-slate-200 flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-emerald-400" />
            Negative Transaction & Reversals Audit
          </h3>
          <p className="text-xs text-slate-300">
            Across 397,875,323 transactions, exactly 1,960,227 rows (0.4927%) have negative amounts across UPI, IMPS, NEFT, and POS:
          </p>

          <div className="space-y-3 pt-2 text-xs font-mono">
            <div className="p-3 rounded-lg bg-[#080C14] border border-border space-y-1">
              <span className="text-emerald-400 font-bold block">Empirical Ledger Equation Verified (99.1%)</span>
              <p className="text-slate-300 text-[11px] font-mono">
                Δ Balance = Balance(after) - Balance(before) = Signed Amount
              </p>
              <p className="text-slate-400 text-[11px]">
                Negative amounts algebraically reduce the ledger balance. Raw signed values are strictly preserved for complete audit trails.
              </p>
            </div>

            <div className="p-3 rounded-lg bg-[#080C14] border border-border space-y-1">
              <span className="text-amber-400 font-bold block">Semantic Classification Categories</span>
              <ul className="text-slate-300 text-[11px] list-disc list-inside space-y-1">
                <li><strong>CONFIRMED_REVERSAL_REFUND:</strong> UPI, IMPS, POS switch reversals.</li>
                <li><strong>CONFIRMED_ADJUSTMENT_CLAWBACK:</strong> NEFT, cheque, fee adjustments.</li>
                <li><strong>NEGATIVE_POSTING_UNCERTAIN:</strong> Signed core banking postings.</li>
              </ul>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
