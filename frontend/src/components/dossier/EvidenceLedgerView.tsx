import React, { useState } from 'react';
import {
  FileText,
  CheckCircle,
  Clock,
  ExternalLink,
  Info,
  Layers,
  Sparkles,
  AlertTriangle,
  HelpCircle,
  Database,
  Filter,
} from 'lucide-react';
import type { EvidenceManifestResponse, EvidenceAssertion, AssertionType } from '../../types';

interface Props {
  manifest: EvidenceManifestResponse;
}

export const DEFAULT_VISIBLE_SOURCE_REFS = 12;

export const EvidenceLedgerView: React.FC<Props> = ({ manifest }) => {
  const [filterType, setFilterType] = useState<string>('ALL');
  const [expandedRefs, setExpandedRefs] = useState<Record<string, boolean>>({});

  const assertions = manifest.assertions || [];

  const filtered = assertions.filter((a) => {
    if (filterType === 'ALL') return true;
    return a.assertion_type === filterType;
  });

  const getTypeBadge = (type: string) => {
    switch (type) {
      case 'OBSERVED_FACT':
        return {
          bg: 'bg-emerald-500/15',
          text: 'text-emerald-400',
          border: 'border-emerald-500/30',
          label: 'OBSERVED FACT',
        };
      case 'DERIVED_INDICATOR':
        return {
          bg: 'bg-amber-500/15',
          text: 'text-amber-400',
          border: 'border-amber-500/30',
          label: 'DERIVED INDICATOR',
        };
      case 'MODEL_INFERENCE':
        return {
          bg: 'bg-purple-500/15',
          text: 'text-purple-400',
          border: 'border-purple-500/30',
          label: 'MODEL INFERENCE',
        };
      case 'DATA_GAP':
        return {
          bg: 'bg-orange-500/15',
          text: 'text-orange-400',
          border: 'border-orange-500/30',
          label: 'DATA GAP',
        };
      case 'UNKNOWN':
      default:
        return {
          bg: 'bg-slate-500/15',
          text: 'text-slate-400',
          border: 'border-slate-500/30',
          label: 'UNKNOWN / UNOBSERVABLE',
        };
    }
  };

  return (
    <div className="space-y-6">
      {/* 1. Header & Summary Pills */}
      <div className="glass-panel p-6 rounded-xl border border-border flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h3 className="text-sm font-mono font-bold uppercase tracking-wider text-white flex items-center gap-2">
            <FileText className="w-4 h-4 text-sky-400" />
            Evidence Assertion Ledger & Lineage Trail
          </h3>
          <p className="text-xs text-slate-400 mt-1">
            Categorized evidence assertions separating observed facts, derived indicators, model inferences, and dataset boundaries.
          </p>
        </div>

        {/* Counts summary */}
        <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
          <span className="px-2.5 py-1 rounded bg-[#080C14] border border-border text-emerald-400">
            {manifest.observed_facts_count} Facts
          </span>
          <span className="px-2.5 py-1 rounded bg-[#080C14] border border-border text-amber-400">
            {manifest.derived_indicators_count} Derived
          </span>
          <span className="px-2.5 py-1 rounded bg-[#080C14] border border-border text-purple-400">
            {manifest.model_inferences_count} Inferences
          </span>
          <span className="px-2.5 py-1 rounded bg-[#080C14] border border-border text-orange-400">
            {manifest.data_gaps_count} Gaps
          </span>
        </div>
      </div>

      {/* 2. Filter Bar */}
      <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
        <span className="text-slate-400 mr-1 flex items-center gap-1">
          <Filter className="w-3.5 h-3.5" /> Epistemic Type:
        </span>
        {[
          { label: 'ALL ASSERTIONS', value: 'ALL' },
          { label: 'OBSERVED FACTS', value: 'OBSERVED_FACT' },
          { label: 'DERIVED INDICATORS', value: 'DERIVED_INDICATOR' },
          { label: 'MODEL INFERENCES', value: 'MODEL_INFERENCE' },
          { label: 'DATA GAPS', value: 'DATA_GAP' },
          { label: 'UNKNOWN / LIMITS', value: 'UNKNOWN' },
        ].map((btn) => (
          <button
            key={btn.value}
            onClick={() => setFilterType(btn.value)}
            className={`px-3 py-1 rounded-lg border transition-colors ${
              filterType === btn.value
                ? 'bg-sky-500/20 text-sky-400 border-sky-500/40 font-bold'
                : 'bg-[#080C14] text-slate-400 border-border hover:text-white'
            }`}
          >
            {btn.label}
          </button>
        ))}
      </div>

      {/* 3. Assertion Cards */}
      <div className="space-y-4">
        {filtered.map((assertion) => {
          const typeBadge = getTypeBadge(assertion.assertion_type);
          return (
            <div
              key={assertion.assertion_id}
              className="glass-panel p-5 rounded-xl border border-border space-y-3 font-mono text-xs hover:border-slate-700 transition-colors"
            >
              {/* Top Row: Assertion ID, Epistemic Badge, Code */}
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-border/60 pb-2.5">
                <div className="flex items-center gap-2.5">
                  <span className="px-2 py-0.5 rounded bg-[#080C14] border border-border text-sky-400 font-bold">
                    {assertion.assertion_id}
                  </span>
                  <span
                    className={`px-2 py-0.5 rounded text-[10px] font-bold border ${typeBadge.bg} ${typeBadge.text} ${typeBadge.border}`}
                  >
                    {typeBadge.label}
                  </span>
                  <span className="text-slate-400 text-[11px]">
                    Code: <strong className="text-slate-200">{assertion.claim_code}</strong>
                  </span>
                </div>

                <div className="text-[10px] text-slate-500 flex items-center gap-1">
                  <Clock className="w-3 h-3 text-slate-400" />
                  <span>Window: {assertion.observation_window}</span>
                </div>
              </div>

              {/* Title & Description */}
              <div className="space-y-1">
                <h4 className="text-sm font-bold text-white tracking-wide">
                  {assertion.title}
                </h4>
                <p className="text-slate-300 text-xs leading-relaxed">
                  {assertion.description}
                </p>
              </div>

              {/* Source References & Transformation Lineage */}
              <div className="p-3 rounded-lg bg-[#080C14] border border-border space-y-2 text-[11px]">
                <div className="flex flex-wrap items-center gap-x-6 gap-y-1">
                  <div>
                    <span className="text-slate-500 uppercase text-[10px] block">Transformation Lineage:</span>
                    <span className="text-slate-300 font-bold">{assertion.transformation_id}</span>
                  </div>
                  <div>
                    <span className="text-slate-500 uppercase text-[10px] block">Identity Status:</span>
                    <span className="text-sky-400 font-bold">{assertion.identity_resolution_status}</span>
                  </div>
                  <div>
                    <span className="text-slate-500 uppercase text-[10px] block">Dataset Snapshot:</span>
                    <span className="text-slate-300">{assertion.snapshot_id}</span>
                  </div>
                </div>

                {assertion.source_refs && assertion.source_refs.length > 0 && (() => {
                  const totalRefs = assertion.source_refs.length;
                  const isRefsExpanded = Boolean(expandedRefs[assertion.assertion_id]);
                  const visibleRefs =
                    totalRefs > DEFAULT_VISIBLE_SOURCE_REFS && !isRefsExpanded
                      ? assertion.source_refs.slice(0, DEFAULT_VISIBLE_SOURCE_REFS)
                      : assertion.source_refs;

                  return (
                    <div className="pt-2 border-t border-border/50">
                      <span className="text-slate-500 uppercase text-[10px] block mb-1">
                        Direct Ledger Source References ({totalRefs}):
                      </span>
                      <div className="flex flex-wrap gap-1.5">
                        {visibleRefs.map((ref, idx) => (
                          <span
                            key={idx}
                            className="px-2 py-0.5 rounded bg-surface border border-slate-700 text-slate-300 text-[10px] font-mono"
                          >
                            {ref}
                          </span>
                        ))}
                      </div>
                      {totalRefs > DEFAULT_VISIBLE_SOURCE_REFS && (
                        <button
                          type="button"
                          onClick={() =>
                            setExpandedRefs((prev) => ({
                              ...prev,
                              [assertion.assertion_id]: !prev[assertion.assertion_id],
                            }))
                          }
                          className="mt-2 inline-flex items-center px-2.5 py-1 rounded bg-[#0F172A] border border-sky-500/30 text-sky-400 hover:bg-sky-500/10 text-[10px] font-mono transition-colors"
                        >
                          {isRefsExpanded ? 'Show fewer' : `Show all ${totalRefs} source references`}
                        </button>
                      )}
                    </div>
                  );
                })()}
              </div>

              {/* Limitations Notice */}
              <div className="text-amber-200/80 text-[11px] flex items-start gap-1.5 pt-0.5">
                <AlertTriangle className="w-3.5 h-3.5 text-amber-400 flex-shrink-0 mt-0.5" />
                <span>
                  <strong>Limitation:</strong> {assertion.limitations}
                </span>
              </div>
            </div>
          );
        })}
      </div>

      {/* Statutory Lineage Disclaimer */}
      <div className="p-3.5 rounded-xl bg-slate-800/40 border border-slate-700/60 text-xs font-mono text-slate-300 flex items-start gap-2.5">
        <Info className="w-4 h-4 text-sky-400 flex-shrink-0 mt-0.5" />
        <p className="leading-relaxed text-[11px]">
          {manifest.disclaimer}
        </p>
      </div>
    </div>
  );
};
