import React from 'react';
import {
  User,
  ShieldCheck,
  Building2,
  FileText,
  Lock,
  Phone,
  MapPin,
  Calendar,
  Activity,
  Fingerprint,
} from 'lucide-react';
import type { CustomerProfile, BranchInfo } from '../../types';

interface Props {
  customer: CustomerProfile;
  branch: BranchInfo;
}

export const AccountProfile: React.FC<Props> = ({ customer, branch }) => {
  return (
    <div className="space-y-6">
      {/* Privacy Safeguard Callout */}
      <div className="p-3.5 rounded-xl bg-emerald-500/10 border border-emerald-500/20 text-xs font-mono text-emerald-300 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <ShieldCheck className="w-4 h-4 text-emerald-400 flex-shrink-0" />
          <span>Banking Privacy Safeguard Active: All direct PII and contact coordinates are masked server-side.</span>
        </div>
        <span className="hidden sm:inline-block px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 text-[10px] font-bold">
          PMLA COMPLIANT
        </span>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Customer KYC Card */}
        <div className="glass-panel p-6 rounded-xl border border-border space-y-4">
          <div className="flex items-center justify-between border-b border-border/80 pb-3">
            <h3 className="text-sm font-mono font-bold uppercase tracking-wider text-white flex items-center gap-2">
              <User className="w-4 h-4 text-sky-400" />
              Customer Master & Masked KYC
            </h3>
            <span className="text-xs font-mono text-slate-400">
              ID: {customer.customer_id}
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs font-mono">
            {/* Masked Name */}
            <div className="p-3 rounded-lg bg-[#080C14] border border-border">
              <span className="text-slate-400 block text-[10px] uppercase">Account Holder (Masked)</span>
              <span className="text-white font-bold text-sm block mt-1 tracking-wider">
                {customer.masked_name}
              </span>
              <span className="text-slate-500 text-[11px] block mt-0.5">
                Gender: {customer.gender || 'U'} • Age: {customer.customer_age ? `${customer.customer_age} yrs` : 'N/A'}
              </span>
            </div>

            {/* Masked Phone */}
            <div className="p-3 rounded-lg bg-[#080C14] border border-border">
              <span className="text-slate-400 block text-[10px] uppercase">Contact Phone (Masked)</span>
              <span className="text-white font-bold text-sm block mt-1 tracking-wider">
                {customer.masked_phone}
              </span>
              <span className="text-slate-500 text-[11px] block mt-0.5">
                Relationship: {customer.relationship_years ? `${customer.relationship_years} yrs` : 'N/A'}
              </span>
            </div>

            {/* Masked Address */}
            <div className="p-3 rounded-lg bg-[#080C14] border border-border sm:col-span-2">
              <span className="text-slate-400 block text-[10px] uppercase">Residential Jurisdiction (Masked)</span>
              <span className="text-slate-200 font-medium block mt-1">
                {customer.masked_address}
              </span>
              <span className="text-slate-500 text-[10px] block mt-0.5">
                Exact geographic GPS coordinates and house numbers are strictly withheld for regulatory privacy.
              </span>
            </div>

            {/* Identification Documents Status */}
            <div className="p-3 rounded-lg bg-[#080C14] border border-border">
              <span className="text-slate-400 block text-[10px] uppercase">PAN Documentation</span>
              <span className="font-bold text-xs mt-1 block">
                {customer.pan_available ? (
                  <span className="text-emerald-400">● PAN On Record (Masked)</span>
                ) : (
                  <span className="text-amber-400">○ Form 60 / Missing PAN</span>
                )}
              </span>
            </div>

            <div className="p-3 rounded-lg bg-[#080C14] border border-border">
              <span className="text-slate-400 block text-[10px] uppercase">Aadhaar Authentication</span>
              <span className="font-bold text-xs mt-1 block">
                {customer.aadhaar_available ? (
                  <span className="text-emerald-400">● Aadhaar Verified</span>
                ) : (
                  <span className="text-slate-400">○ Not Documented</span>
                )}
              </span>
            </div>
          </div>
        </div>

        {/* Servicing Branch Card */}
        <div className="glass-panel p-6 rounded-xl border border-border space-y-4">
          <div className="flex items-center justify-between border-b border-border/80 pb-3">
            <h3 className="text-sm font-mono font-bold uppercase tracking-wider text-white flex items-center gap-2">
              <Building2 className="w-4 h-4 text-indigo-400" />
              Servicing Branch Intelligence
            </h3>
            <span className="text-xs font-mono text-slate-400">
              Branch #{branch.branch_code}
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs font-mono">
            {/* Location Jurisdiction */}
            <div className="p-3 rounded-lg bg-[#080C14] border border-border sm:col-span-2">
              <span className="text-slate-400 block text-[10px] uppercase">City / State Administration</span>
              <span className="text-white font-bold text-sm block mt-1">
                {branch.branch_city || 'City Unspecified'}, {branch.branch_state || 'State Unspecified'}
              </span>
              <span className="text-slate-500 text-[11px] block mt-0.5">
                Demographic Urbanization: <strong className="text-slate-300 uppercase">{branch.branch_type || 'General'}</strong>
              </span>
            </div>

            {/* Branch Scale Metrics */}
            <div className="p-3 rounded-lg bg-[#080C14] border border-border">
              <span className="text-slate-400 block text-[10px] uppercase">Branch Turnover Scale</span>
              <span className="text-sky-400 font-bold text-sm block mt-1">
                {branch.branch_turnover ? `${branch.branch_turnover.toFixed(2)} Index` : 'Standard'}
              </span>
              <span className="text-slate-500 text-[10px] block mt-0.5">
                Normalized branch flow activity
              </span>
            </div>

            {/* Digital Footprint Score */}
            <div className="p-3 rounded-lg bg-[#080C14] border border-border">
              <span className="text-slate-400 block text-[10px] uppercase">Customer Digital Footprint</span>
              <span className="text-emerald-400 font-bold text-sm block mt-1">
                {customer.digital_footprint_score !== undefined && customer.digital_footprint_score !== null
                  ? `${customer.digital_footprint_score} / 6`
                  : 'N/A'}
              </span>
              <span className="text-slate-500 text-[10px] block mt-0.5">
                Registered digital channels (0–6 scale)
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
