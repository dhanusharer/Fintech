import React from 'react';
import {
  FileCheck2,
  X,
  Copy,
  Check,
  Hash,
  Database,
  Calendar,
  Layers,
  Scale,
  GitCommit,
} from 'lucide-react';
import { ReplayManifestResponse } from '../../types';

interface ReplayManifestModalProps {
  manifest: ReplayManifestResponse;
  isOpen: boolean;
  onClose: () => void;
}

export const ReplayManifestModal: React.FC<ReplayManifestModalProps> = ({
  manifest,
  isOpen,
  onClose,
}) => {
  const [copiedHash, setCopiedHash] = React.useState<string | null>(null);

  if (!isOpen) return null;

  const handleCopy = (text: string, label: string) => {
    navigator.clipboard.writeText(text);
    setCopiedHash(label);
    setTimeout(() => setCopiedHash(null), 2000);
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/70 backdrop-blur-sm font-mono">
      <div className="glass-panel w-full max-w-2xl rounded-2xl border border-sky-500/30 shadow-2xl p-6 space-y-6 relative max-h-[90vh] overflow-y-auto">
        {/* Header */}
        <div className="flex items-center justify-between pb-4 border-b border-border">
          <div className="flex items-center space-x-2.5">
            <div className="p-2 rounded-lg bg-sky-500/10 text-sky-400 border border-sky-500/20">
              <FileCheck2 className="w-5 h-5" />
            </div>
            <div>
              <h3 className="text-base font-bold text-white">Decision Replay Manifest</h3>
              <p className="text-xs text-slate-400">Pillar 5 Immutable Assessment Lineage</p>
            </div>
          </div>
          <button
            onClick={onClose}
            aria-label="Close modal"
            className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-surface-raised transition-colors"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Status Banner */}
        <div
          className={`p-3 rounded-xl flex items-center justify-between text-xs border ${
            manifest.determinism_verified
              ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
              : 'bg-amber-500/10 border-amber-500/30 text-amber-300'
          }`}
        >
          <div className="flex items-center space-x-2">
            <span
              className={`w-2 h-2 rounded-full ${
                manifest.determinism_verified ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'
              }`}
            />
            <span className="font-bold">
              {manifest.inference_replay_status === 'VERIFIED_MATCH'
                ? '128-Feature Input & Frozen-Model Inference Verified'
                : `Replay Verification: ${manifest.inference_replay_status ?? 'CHECKED'}`}
            </span>
          </div>
          <span className="text-[11px]">
            {manifest.inference_abs_error != null
              ? `Abs Err: ${manifest.inference_abs_error.toExponential(2)}`
              : 'Bit-Identical Replay'}
          </span>
        </div>

        {/* Metadata Grid */}
        <div className="grid grid-cols-2 gap-4 text-xs">
          <div className="bg-surface/60 p-3 rounded-lg border border-border/60">
            <span className="text-[10px] text-slate-500 uppercase flex items-center gap-1">
              <Database className="w-3 h-3 text-sky-400" /> Dataset Snapshot
            </span>
            <span className="font-bold text-slate-200 mt-1 block truncate">
              {manifest.dataset_snapshot_id}
            </span>
          </div>

          <div className="bg-surface/60 p-3 rounded-lg border border-border/60">
            <span className="text-[10px] text-slate-500 uppercase flex items-center gap-1">
              <Calendar className="w-3 h-3 text-sky-400" /> Temporal Cutoff
            </span>
            <span className="font-bold text-slate-200 mt-1 block truncate">
              {manifest.temporal_cutoff}
            </span>
          </div>

          <div className="bg-surface/60 p-3 rounded-lg border border-border/60">
            <span className="text-[10px] text-slate-500 uppercase flex items-center gap-1">
              <Layers className="w-3 h-3 text-amber-400" /> Model & Feature Version
            </span>
            <span className="font-bold text-slate-200 mt-1 block truncate">
              {manifest.model_version} / {manifest.feature_version}
            </span>
          </div>

          <div className="bg-surface/60 p-3 rounded-lg border border-border/60">
            <span className="text-[10px] text-slate-500 uppercase flex items-center gap-1">
              <Scale className="w-3 h-3 text-emerald-400" /> Policy & Graph Engine
            </span>
            <span className="font-bold text-slate-200 mt-1 block truncate">
              {manifest.policy_version} / {manifest.graph_engine_version}
            </span>
          </div>
        </div>

        {/* Cryptographic Hashes */}
        <div className="space-y-3">
          <div className="space-y-1">
            <div className="flex justify-between items-center text-xs">
              <span className="text-slate-400 flex items-center gap-1">
                <Hash className="w-3.5 h-3.5 text-sky-400" /> Input Features Hash (SHA-256)
              </span>
              <button
                onClick={() => handleCopy(manifest.input_features_hash, 'input')}
                className="text-[10px] text-sky-400 hover:text-sky-300 flex items-center gap-1"
              >
                {copiedHash === 'input' ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                {copiedHash === 'input' ? 'Copied' : 'Copy'}
              </button>
            </div>
            <div className="p-2.5 bg-slate-950 rounded border border-border text-[11px] text-slate-300 break-all select-all">
              {manifest.input_features_hash}
            </div>
          </div>

          <div className="space-y-1">
            <div className="flex justify-between items-center text-xs">
              <span className="text-slate-400 flex items-center gap-1">
                <Hash className="w-3.5 h-3.5 text-emerald-400" /> Output Assessment Hash (SHA-256)
              </span>
              <button
                onClick={() => handleCopy(manifest.output_assessment_hash, 'output')}
                className="text-[10px] text-emerald-400 hover:text-emerald-300 flex items-center gap-1"
              >
                {copiedHash === 'output' ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                {copiedHash === 'output' ? 'Copied' : 'Copy'}
              </button>
            </div>
            <div className="p-2.5 bg-slate-950 rounded border border-border text-[11px] text-slate-300 break-all select-all">
              {manifest.output_assessment_hash}
            </div>
          </div>
        </div>

        {/* Reproducibility Note */}
        <div className="p-3 bg-surface rounded-lg border border-border text-xs text-slate-400 space-y-1.5">
          <div className="flex flex-wrap items-center justify-between gap-2 text-slate-300 font-semibold">
            <span className="flex items-center space-x-1.5">
              <GitCommit className="w-3.5 h-3.5 text-slate-400" />
              <span>Code Commit: {manifest.code_commit_hash}</span>
            </span>
            {manifest.git_working_tree_dirty != null && (
              <span
                className={`px-2 py-0.5 rounded text-[10px] border ${
                  manifest.git_working_tree_dirty
                    ? 'bg-amber-500/15 border-amber-500/30 text-amber-300'
                    : 'bg-emerald-500/15 border-emerald-500/30 text-emerald-300'
                }`}
              >
                {manifest.git_working_tree_dirty
                  ? `DIRTY WORKSPACE (${manifest.dirty_file_count ?? '?'} uncommitted)`
                  : 'CLEAN WORKSPACE'}
              </span>
            )}
          </div>
          {manifest.source_code_fingerprint && (
            <p className="text-[11px] text-slate-400 break-all">
              Source Fingerprint (SHA-256): <span className="text-slate-300">{manifest.source_code_fingerprint}</span>
            </p>
          )}
          <p className="text-[11px]">{manifest.reproducibility_notes}</p>
        </div>

        {/* Modal Footer */}
        <div className="flex justify-end pt-2">
          <button
            onClick={onClose}
            className="px-4 py-2 rounded-lg bg-surface border border-border text-xs text-slate-300 hover:bg-surface-raised transition-colors"
          >
            Close Manifest
          </button>
        </div>
      </div>
    </div>
  );
};
