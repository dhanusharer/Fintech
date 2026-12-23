import React from 'react';
import {
  CreditCard,
  Calendar,
  Lock,
  Unlock,
  Coins,
  ShieldAlert,
  Smartphone,
  CheckCircle,
} from 'lucide-react';
import type { AccountDossier } from '../../types';
import { formatINR } from '../../utils/formatters';

interface Props {
  dossier: AccountDossier;
}

export const AccountStatusCard: React.FC<Props> = ({ dossier }) => {
  const isFrozen = dossier.account_status === 'frozen';

  return (
    <div className="glass-panel p-6 rounded-xl border border-border space-y-6">
      <div className="flex items-center justify-between border-b border-border/80 pb-4">
        <h3 className="text-sm font-mono font-bold uppercase tracking-wider text-white flex items-center gap-2">
          <CreditCard className="w-4 h-4 text-sky-400" />
          Account Ledger & Administrative Lifecycle
        </h3>
        <span
          className={`px-2.5 py-0.5 rounded text-xs font-mono font-bold uppercase border ${
            isFrozen
              ? 'bg-red-500/10 text-red-400 border-red-500/30'
              : 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30'
          }`}
        >
          {dossier.account_status}
        </span>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-4 text-xs font-mono">
        {/* Product & Scheme */}
        <div className="p-3.5 rounded-lg bg-[#080C14] border border-border space-y-1">
          <span className="text-slate-400 block text-[10px] uppercase">Product Family</span>
          <span className="text-white font-bold text-sm">
            {dossier.product_family} (Code: {dossier.product_code})
          </span>
          <span className="text-slate-500 block text-[11px]">
            Scheme: {dossier.scheme_code || 'REGULAR'}
          </span>
        </div>

        {/* Account Opening Vintage */}
        <div className="p-3.5 rounded-lg bg-[#080C14] border border-border space-y-1">
          <span className="text-slate-400 block text-[10px] uppercase">Opening Vintage</span>
          <span className="text-white font-bold text-sm">
            {dossier.account_opening_date || 'No Record'}
          </span>
          <span className="text-slate-500 block text-[11px]">
            Age: {dossier.account_age_days ? `${dossier.account_age_days} days` : 'N/A'}
          </span>
        </div>

        {/* Average Ledger Balance */}
        <div className="p-3.5 rounded-lg bg-[#080C14] border border-border space-y-1">
          <span className="text-slate-400 block text-[10px] uppercase">Average Balance</span>
          <span className="text-emerald-400 font-bold text-sm">
            {formatINR(dossier.avg_balance)}
          </span>
          <span className="text-slate-500 block text-[11px]">
            Monthly: {formatINR(dossier.monthly_avg_balance)}
          </span>
        </div>

        {/* Administrative Freeze Dates */}
        <div className="p-3.5 rounded-lg bg-[#080C14] border border-border space-y-1">
          <span className="text-slate-400 block text-[10px] uppercase">Administrative Freeze</span>
          <span className={`font-bold text-sm ${isFrozen ? 'text-red-400' : 'text-slate-300'}`}>
            {dossier.freeze_date ? `Frozen: ${dossier.freeze_date}` : 'No Active Freeze'}
          </span>
          <span className="text-slate-500 block text-[11px]">
            Unfreeze: {dossier.unfreeze_date || 'None on record'}
          </span>
        </div>

        {/* KYC Compliance Status */}
        <div className="p-3.5 rounded-lg bg-[#080C14] border border-border space-y-1">
          <span className="text-slate-400 block text-[10px] uppercase">KYC Review Date</span>
          <span className="text-white font-bold text-sm">
            {dossier.last_kyc_date || 'Unrecorded'}
          </span>
          <span className="text-slate-500 block text-[11px]">
            Compliant: {dossier.kyc_compliant ? 'YES' : 'NON-COMPLIANT'}
          </span>
        </div>

        {/* Mobile Contact Modification */}
        <div className="p-3.5 rounded-lg bg-[#080C14] border border-border space-y-1">
          <span className="text-slate-400 block text-[10px] uppercase">Contact Updates</span>
          <span className="text-white font-bold text-sm">
            {dossier.last_mobile_update_date || 'No recent change'}
          </span>
          <span className="text-amber-400 block text-[11px]">
            {dossier.days_since_mobile_update != null && dossier.days_since_mobile_update < 9000
              ? `${dossier.days_since_mobile_update} days before cutoff`
              : 'Vintage contact number'}
          </span>
        </div>
      </div>
    </div>
  );
};
