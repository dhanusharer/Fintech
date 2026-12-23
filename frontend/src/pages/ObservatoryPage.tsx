import React, { useState } from 'react';
import { Cpu, Database, Compass, Layers } from 'lucide-react';
import { ModelObservatory } from './ModelObservatory';
import { DatasetAudit } from './DatasetAudit';

export const ObservatoryPage: React.FC = () => {
  const [activeTab, setActiveTab] = useState<'model' | 'dataset'>('model');

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6">
      {/* Tab Switcher */}
      <div className="flex items-center justify-between border-b border-border/80 pb-4">
        <div>
          <h1 className="text-2xl font-bold font-mono tracking-wide text-white flex items-center gap-2">
            <Compass className="w-6 h-6 text-sky-400" />
            Model & Dataset Observatory
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Independent evaluation benchmarks, calibration verification, and raw ledger manifest.
          </p>
        </div>

        <div className="flex items-center space-x-2 bg-[#080C14] p-1 rounded-xl border border-border">
          <button
            onClick={() => setActiveTab('model')}
            className={`px-3 py-1.5 rounded-lg text-xs font-mono font-semibold transition-all flex items-center gap-2 ${
              activeTab === 'model'
                ? 'bg-surface-raised text-sky-400 border border-sky-500/30'
                : 'text-slate-400 hover:text-white'
            }`}
          >
            <Cpu className="w-3.5 h-3.5" />
            <span>Model Observatory</span>
          </button>

          <button
            onClick={() => setActiveTab('dataset')}
            className={`px-3 py-1.5 rounded-lg text-xs font-mono font-semibold transition-all flex items-center gap-2 ${
              activeTab === 'dataset'
                ? 'bg-surface-raised text-sky-400 border border-sky-500/30'
                : 'text-slate-400 hover:text-white'
            }`}
          >
            <Database className="w-3.5 h-3.5" />
            <span>Dataset Audit Log</span>
          </button>
        </div>
      </div>

      {/* Render Active View */}
      {activeTab === 'model' ? <ModelObservatory /> : <DatasetAudit />}
    </div>
  );
};
