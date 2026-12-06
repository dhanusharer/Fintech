import React from 'react';
import { AccountDossier } from '../../types';
import { formatINR } from '../../utils/formatters';
import {
  User,
  Phone,
  MapPin,
  FileCheck,
  Building,
  Smartphone,
  Calendar,
  Clock,
  ShieldCheck,
  CreditCard,
  Wifi,
} from 'lucide-react';

interface Props {
  dossier: AccountDossier;
}

export const ProfileKYC: React.FC<Props> = ({ dossier }) => {
  const { customer, branch } = dossier;

  const digitalChannels = [
    { name: 'Mobile Banking', key: 'mobile_banking', active: dossier.customer.digital_footprint_score >= 1 },
    { name: 'Internet Banking', key: 'internet_banking', active: dossier.customer.digital_footprint_score >= 2 },
    { name: 'ATM / Debit Card', key: 'atm_card', active: dossier.customer.digital_footprint_score >= 3 },
    { name: 'Credit Card', key: 'credit_card', active: dossier.customer.digital_footprint_score >= 4 },
    { name: 'Demat Account', key: 'demat', active: dossier.customer.digital_footprint_score >= 5 },
    { name: 'FASTag', key: 'fastag', active: dossier.customer.digital_footprint_score >= 6 },
  ];

  return (
    <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
      {/* 1. Customer Information Card */}
      <div className="glass-panel p-5 rounded-xl space-y-4 border border-border">
        <h3 className="text-sm font-bold uppercase tracking-wider text-slate-300 flex items-center gap-2 border-b border-border pb-3">
          <User className="w-4 h-4 text-sky-400" />
          Customer Identity (Masked)
        </h3>

        <div className="space-y-3 text-sm">
          <div>
            <span className="text-xs text-slate-400 block">Customer Name</span>
            <span className="font-mono font-bold text-white text-base">{customer.masked_name}</span>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div>
              <span className="text-xs text-slate-400 block">Customer Age</span>
              <span className="font-mono text-slate-200">{customer.customer_age ? `${customer.customer_age} years` : 'N/A'}</span>
            </div>
            <div>
              <span className="text-xs text-slate-400 block">Relationship</span>
              <span className="font-mono text-slate-200">{customer.relationship_years ? `${customer.relationship_years} yrs` : 'N/A'}</span>
            </div>
          </div>

          <div>
            <span className="text-xs text-slate-400 block">Contact Phone</span>
            <span className="font-mono text-slate-200 flex items-center gap-1.5 mt-0.5">
              <Phone className="w-3.5 h-3.5 text-slate-400" />
              {customer.masked_phone}
            </span>
          </div>

          <div>
            <span className="text-xs text-slate-400 block">Residential Address</span>
            <span className="font-medium text-slate-200 flex items-start gap-1.5 mt-0.5">
              <MapPin className="w-3.5 h-3.5 text-slate-400 mt-0.5 flex-shrink-0" />
              <span>{customer.masked_address}</span>
            </span>
          </div>

          <div className="pt-2 border-t border-border/50">
            <span className="text-xs text-slate-400 block mb-1">Customer Identifier</span>
            <span className="font-mono text-xs px-2 py-1 rounded bg-[#080C14] text-slate-300 border border-border block">
              {customer.customer_id}
            </span>
          </div>
        </div>
      </div>

      {/* 2. Compliance & Account Profile */}
      <div className="glass-panel p-5 rounded-xl space-y-4 border border-border">
        <h3 className="text-sm font-bold uppercase tracking-wider text-slate-300 flex items-center gap-2 border-b border-border pb-3">
          <FileCheck className="w-4 h-4 text-emerald-400" />
          Account & Compliance Status
        </h3>

        <div className="space-y-3 text-sm">
          <div className="grid grid-cols-2 gap-2">
            <div>
              <span className="text-xs text-slate-400 block">Account Status</span>
              <span className="font-mono font-bold capitalize text-white mt-0.5 inline-block">
                {dossier.account_status}
              </span>
            </div>
            <div>
              <span className="text-xs text-slate-400 block">KYC Compliant</span>
              <span className="font-mono font-bold text-emerald-400 inline-flex items-center gap-1 mt-0.5">
                <ShieldCheck className="w-3.5 h-3.5" />
                {dossier.kyc_compliant ? 'Verified' : 'Pending'}
              </span>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div>
              <span className="text-xs text-slate-400 block">Product Family</span>
              <span className="font-mono text-slate-200">{dossier.product_family}</span>
            </div>
            <div>
              <span className="text-xs text-slate-400 block">Scheme Code</span>
              <span className="font-mono text-slate-200 font-bold">{dossier.scheme_code || 'REGULAR'}</span>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div>
              <span className="text-xs text-slate-400 block">Account Age</span>
              <span className="font-mono text-slate-200">{dossier.account_age_days ? `${dossier.account_age_days} days` : 'N/A'}</span>
            </div>
            <div>
              <span className="text-xs text-slate-400 block">Last Mobile Update</span>
              <span className="font-mono text-slate-200">
                {dossier.days_since_mobile_update != null && dossier.days_since_mobile_update < 9000
                  ? `${dossier.days_since_mobile_update} days ago`
                  : 'No Record'}
              </span>
            </div>
          </div>

          <div className="pt-2 border-t border-border/50">
            <span className="text-xs text-slate-400 block mb-1.5">KYC Document Records</span>
            <div className="flex items-center gap-2">
              <span
                className={`px-2 py-0.5 rounded text-xs font-mono border ${
                  customer.pan_available
                    ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30'
                    : 'bg-slate-800 text-slate-500 border-slate-700'
                }`}
              >
                PAN: {customer.pan_available ? 'ON FILE' : 'MISSING'}
              </span>
              <span
                className={`px-2 py-0.5 rounded text-xs font-mono border ${
                  customer.aadhaar_available
                    ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30'
                    : 'bg-slate-800 text-slate-500 border-slate-700'
                }`}
              >
                AADHAAR: {customer.aadhaar_available ? 'ON FILE' : 'MISSING'}
              </span>
            </div>
          </div>

          <div>
            <span className="text-xs text-slate-400 block mb-1.5">Digital Footprint Registration</span>
            <div className="grid grid-cols-2 gap-1.5 text-xs font-mono">
              {digitalChannels.map((c) => (
                <div
                  key={c.key}
                  className={`px-2 py-1 rounded border flex items-center justify-between ${
                    c.active
                      ? 'bg-sky-500/10 text-sky-300 border-sky-500/20'
                      : 'bg-[#080C14] text-slate-500 border-border'
                  }`}
                >
                  <span className="text-[11px] truncate">{c.name}</span>
                  <span className="text-[10px]">{c.active ? '●' : '○'}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* 3. Servicing Branch Metadata */}
      <div className="glass-panel p-5 rounded-xl space-y-4 border border-border">
        <h3 className="text-sm font-bold uppercase tracking-wider text-slate-300 flex items-center gap-2 border-b border-border pb-3">
          <Building className="w-4 h-4 text-indigo-400" />
          Servicing Branch Details
        </h3>

        <div className="space-y-3 text-sm">
          <div>
            <span className="text-xs text-slate-400 block">Branch Code</span>
            <span className="font-mono font-bold text-white text-base">#{branch.branch_code}</span>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div>
              <span className="text-xs text-slate-400 block">Branch City</span>
              <span className="font-medium text-slate-200">{branch.branch_city || 'N/A'}</span>
            </div>
            <div>
              <span className="text-xs text-slate-400 block">State</span>
              <span className="font-medium text-slate-200">{branch.branch_state || 'N/A'}</span>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div>
              <span className="text-xs text-slate-400 block">Branch Category</span>
              <span className="font-mono capitalize text-slate-200">{branch.branch_type || 'N/A'}</span>
            </div>
            <div>
              <span className="text-xs text-slate-400 block">Annual Turnover</span>
              <span className="font-mono text-slate-200">{branch.branch_turnover ? formatINR(branch.branch_turnover) : 'N/A'}</span>
            </div>
          </div>

          <div className="p-3 rounded-lg bg-[#080C14] border border-border mt-4 text-xs text-slate-400 space-y-1">
            <span className="font-bold text-slate-300 block">Geographic Privacy Policy</span>
            <p>
              Exact customer GPS coordinates are omitted from response payloads by design. Branch location and classification provide regional context without geofencing individual customer premises.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};
