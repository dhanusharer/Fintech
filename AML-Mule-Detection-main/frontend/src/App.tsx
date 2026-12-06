import React, { Suspense } from 'react';
import { BrowserRouter as Router, Navigate, Route, Routes } from 'react-router-dom';
import { QueryClientProvider } from '@tanstack/react-query';
import { queryClient } from './app/query-client';
import { AppShell } from './components/layout/AppShell';
import { ErrorBoundary } from './components/common/ErrorBoundary';

const OverviewPage = React.lazy(() =>
  import('./pages/OverviewPage').then((m) => ({ default: m.OverviewPage }))
);
const MuleAccountsPage = React.lazy(() =>
  import('./pages/MuleAccountsPage').then((m) => ({ default: m.MuleAccountsPage }))
);
const AccountDossierViewPage = React.lazy(() =>
  import('./pages/AccountDossierViewPage').then((m) => ({ default: m.AccountDossierViewPage }))
);
const NetworkGraphPage = React.lazy(() =>
  import('./pages/NetworkGraphPage').then((m) => ({ default: m.NetworkGraphPage }))
);
const MoneyFlowPage = React.lazy(() =>
  import('./pages/MoneyFlowPage').then((m) => ({ default: m.MoneyFlowPage }))
);
const TransactionsPage = React.lazy(() =>
  import('./pages/TransactionsPage').then((m) => ({ default: m.TransactionsPage }))
);
const InvestigationsPage = React.lazy(() =>
  import('./pages/InvestigationsPage').then((m) => ({ default: m.InvestigationsPage }))
);
const EvidenceTimelinePage = React.lazy(() =>
  import('./pages/EvidenceTimelinePage').then((m) => ({ default: m.EvidenceTimelinePage }))
);
const LiveMonitoringPage = React.lazy(() =>
  import('./pages/LiveMonitoringPage').then((m) => ({ default: m.LiveMonitoringPage }))
);
const CasesWorkspacePage = React.lazy(() =>
  import('./pages/CasesWorkspacePage').then((m) => ({ default: m.CasesWorkspacePage }))
);
const ModelIntelligencePage = React.lazy(() =>
  import('./pages/ModelIntelligencePage').then((m) => ({ default: m.ModelIntelligencePage }))
);
const LoginPage = React.lazy(() =>
  import('./pages/LoginPage').then((m) => ({ default: m.LoginPage }))
);

const WorkspaceLoader: React.FC = () => (
  <div className="w-full py-24 flex items-center justify-center gap-2.5 font-mono text-[12px] text-[#60646c]">
    <div className="w-4 h-4 rounded-full border-2 border-[#ff3d00] border-t-transparent animate-spin" />
    <span>Loading MULE-X investigation workspace...</span>
  </div>
);

export const App: React.FC = () => {
  return (
    <QueryClientProvider client={queryClient}>
      <Router>
        <ErrorBoundary>
          <AppShell>
            <Suspense fallback={<WorkspaceLoader />}>
              <Routes>
                <Route path="/" element={<Navigate to="/overview" replace />} />
                <Route path="/overview" element={<OverviewPage />} />
                <Route path="/accounts" element={<MuleAccountsPage />} />
                <Route path="/accounts/:id" element={<AccountDossierViewPage />} />
                <Route path="/graph" element={<NetworkGraphPage />} />
                <Route path="/graph/:id" element={<NetworkGraphPage />} />
                <Route path="/money-flow" element={<MoneyFlowPage />} />
                <Route path="/money-flow/:id" element={<MoneyFlowPage />} />
                <Route path="/transactions" element={<TransactionsPage />} />
                <Route path="/investigations" element={<InvestigationsPage />} />
                <Route path="/timeline" element={<EvidenceTimelinePage />} />
                <Route path="/timeline/:id" element={<EvidenceTimelinePage />} />
                <Route path="/monitoring" element={<LiveMonitoringPage />} />
                <Route path="/cases" element={<CasesWorkspacePage />} />
                <Route path="/cases/:caseId" element={<CasesWorkspacePage />} />
                <Route path="/model-intelligence" element={<ModelIntelligencePage />} />
                <Route path="/login" element={<LoginPage />} />

                {/* Safe redirects from legacy routes (never expose confidential model metrics pages) */}
                <Route path="/dashboard" element={<Navigate to="/overview" replace />} />
                <Route path="/triage" element={<Navigate to="/accounts" replace />} />
                <Route path="/observatory" element={<Navigate to="/monitoring" replace />} />
                <Route path="/models" element={<Navigate to="/model-intelligence" replace />} />
                <Route path="/audit" element={<Navigate to="/monitoring" replace />} />
                <Route path="*" element={<Navigate to="/overview" replace />} />
              </Routes>
            </Suspense>
          </AppShell>
        </ErrorBoundary>
      </Router>
    </QueryClientProvider>
  );
};

export default App;
