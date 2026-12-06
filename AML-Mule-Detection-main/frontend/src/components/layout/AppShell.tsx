import React, { useEffect, useRef, useState } from 'react';
import { Link, NavLink, useLocation, useNavigate } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  Activity,
  ArrowLeftRight,
  Bell,
  Briefcase,
  Clock,
  Cpu,
  FileSearch,
  GitBranch,
  Layers,
  LayoutDashboard,
  LogIn,
  LogOut,
  Network,
  Search,
  ShieldAlert,
  UserCircle2,
  Users,
  X,
} from 'lucide-react';
import { MuleXLogo } from '../common/MuleXLogo';
import { operationsApi } from '../../services/operationsApi';
import { useAuthStore } from '../../stores/auth-store';
import { useWorkspaceStore } from '../../stores/workspace-store';
import { mapTierToOperationalStatus } from '../../utils/confidentiality';

interface NavItem {
  label: string;
  to: string;
  icon: React.ReactNode;
  matchPrefix: string;
  featured?: boolean;
}

const PRIMARY_NAV: NavItem[] = [
  { label: 'Overview', to: '/overview', icon: <LayoutDashboard className="w-[16px] h-[16px]" />, matchPrefix: '/overview' },
  { label: 'Mule Accounts', to: '/accounts', icon: <Users className="w-[16px] h-[16px]" />, matchPrefix: '/accounts' },
  { label: 'Network Graph', to: '/graph', icon: <Network className="w-[16px] h-[16px]" />, matchPrefix: '/graph' },
  { label: 'Money Flow', to: '/money-flow', icon: <GitBranch className="w-[16px] h-[16px]" />, matchPrefix: '/money-flow' },
  { label: 'Transactions', to: '/transactions', icon: <ArrowLeftRight className="w-[16px] h-[16px]" />, matchPrefix: '/transactions' },
  { label: 'Investigations', to: '/investigations', icon: <FileSearch className="w-[16px] h-[16px]" />, matchPrefix: '/investigations' },
  { label: 'Evidence Timeline', to: '/timeline', icon: <Clock className="w-[16px] h-[16px]" />, matchPrefix: '/timeline' },
  { label: 'Live Monitoring', to: '/monitoring', icon: <Activity className="w-[16px] h-[16px]" />, matchPrefix: '/monitoring' },
  { label: 'Case Management', to: '/cases', icon: <Briefcase className="w-[16px] h-[16px]" />, matchPrefix: '/cases' },
];

const MODEL_INTELLIGENCE_NAV: NavItem = {
  label: 'Model Intelligence',
  to: '/model-intelligence',
  icon: <Cpu className="w-[16px] h-[16px]" />,
  matchPrefix: '/model-intelligence',
  featured: true,
};

export const AppShell: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const location = useLocation();
  const navigate = useNavigate();
  const { user, clearSession } = useAuthStore();
  const {
    activeAccountId,
    setActiveAccountId,
    selectedStateFilter,
    setSelectedStateFilter,
    toasts,
    dismissToast,
  } = useWorkspaceStore();

  const [workspacesDrawerOpen, setWorkspacesDrawerOpen] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchText, setSearchText] = useState('');
  const searchInputRef = useRef<HTMLInputElement>(null);

  const isGraphRoute = location.pathname.startsWith('/graph') || location.pathname.startsWith('/money-flow');

  const { data: health } = useQuery({
    queryKey: ['health-ready'],
    queryFn: ({ signal }) => operationsApi.checkHealthReady(signal),
    refetchInterval: 30000,
    staleTime: 15000,
  });

  const { data: overview } = useQuery({
    queryKey: ['overview-shell-meta'],
    queryFn: ({ signal }) => operationsApi.getOverview({}, signal),
    staleTime: 60000,
  });

  const { data: searchResults, isFetching: searching } = useQuery({
    queryKey: ['global-account-search', searchText],
    queryFn: ({ signal }) => operationsApi.getAccounts({ search: searchText.trim(), page: 1, page_size: 6 }, signal),
    enabled: searchOpen && searchText.trim().length >= 2,
    staleTime: 15000,
  });

  // Keyboard shortcut: Cmd/Ctrl + K opens global search
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setSearchOpen(true);
        setTimeout(() => searchInputRef.current?.focus(), 40);
      } else if (e.key === 'Escape') {
        setSearchOpen(false);
        setWorkspacesDrawerOpen(false);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const unackCount = overview?.kpis?.unacknowledged_monitoring_events ?? 0;
  const branchStates = overview?.branch_states ?? [];
  const systemReady = health?.status === 'ready' || health?.serving_data_ready;

  const handleJumpAccount = (acctId: string, destination: 'dossier' | 'graph' | 'flow' = 'dossier') => {
    setActiveAccountId(acctId);
    setSearchOpen(false);
    setSearchText('');
    if (destination === 'graph') navigate(`/graph/${acctId}`);
    else if (destination === 'flow') navigate(`/money-flow/${acctId}`);
    else navigate(`/accounts/${acctId}`);
  };

  const resolveNavTarget = (item: NavItem) =>
    item.to === '/graph' || item.to === '/money-flow' || item.to === '/timeline'
      ? `${item.to}/${activeAccountId}`
      : item.to;

  const isNavItemActive = (item: NavItem) =>
    location.pathname === item.to ||
    location.pathname.startsWith(`${item.matchPrefix}/`) ||
    (item.to === '/overview' && location.pathname === '/');

  const allNavItems = [...PRIMARY_NAV, MODEL_INTELLIGENCE_NAV];

  return (
    <div className="w-full max-w-none min-h-screen flex flex-col bg-white text-[#15191e] overflow-x-hidden">
      {/* Sticky 56px Compact Light Top Application Header (Full Width) */}
      <header className="sticky top-0 z-30 h-[56px] bg-white shadow-nav-edge px-3.5 lg:px-5 flex items-center justify-between gap-3 flex-shrink-0">
        {/* Left: Brand Logo + Global Search */}
        <div className="flex items-center gap-3 flex-1 min-w-0">
          <Link to="/overview" className="flex items-center gap-2.5 flex-shrink-0 pr-3 border-r border-[#e3e6ed]">
            <MuleXLogo size={28} className="flex-shrink-0" />
            <div className="hidden sm:block leading-tight">
              <div className="text-[14px] font-semibold tracking-[-0.02em] text-[#15191e]">MULE-X</div>
              <div className="font-mono text-[9px] uppercase tracking-[0.06em] text-[#6f737b]">
                Investigation Core
              </div>
            </div>
          </Link>

          <div className="relative flex-1 min-w-0 max-w-md xl:max-w-lg">
            <div className="flex items-center h-[36px] px-3 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed] focus-within:bg-white focus-within:border-[#ff3d00]/50 transition-colors">
              <Search className="w-4 h-4 text-[#6f737b] flex-shrink-0 mr-2" />
              <input
                ref={searchInputRef}
                type="text"
                value={searchText}
                onFocus={() => setSearchOpen(true)}
                onChange={(e) => {
                  setSearchText(e.target.value);
                  setSearchOpen(true);
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && searchText.trim()) {
                    const val = searchText.trim().toUpperCase();
                    if (val.startsWith('ACCT_')) {
                      handleJumpAccount(val, isGraphRoute ? 'graph' : 'dossier');
                    } else {
                      setSearchOpen(false);
                      navigate(`/accounts?search=${encodeURIComponent(searchText.trim())}`);
                    }
                  }
                }}
                placeholder="Search account ID (e.g. ACCT_097111), branch, or jump to graph..."
                className="w-full bg-transparent text-[13px] text-[#15191e] placeholder-[#6f737b] focus:outline-none"
              />
              <span className="hidden sm:inline-flex items-center px-1.5 py-0.5 rounded bg-white border border-[#e3e6ed] font-mono text-[10px] text-[#6f737b] ml-2">
                ⌘K
              </span>
            </div>

            {/* Instant Search Dropdown */}
            {searchOpen && (searchText.trim().length >= 2 || (overview?.priority_review_accounts?.length ?? 0) > 0) && (
              <>
                <div className="fixed inset-0 z-30" onClick={() => setSearchOpen(false)} />
                <div className="absolute left-0 right-0 top-[42px] z-40 bg-white border border-[#e3e6ed] rounded-[12px] shadow-lg overflow-hidden">
                  <div className="px-3 py-2 bg-[#f3f3f7] border-b border-[#e3e6ed] flex items-center justify-between">
                    <span className="font-mono text-[10px] uppercase tracking-[0.06em] text-[#60646c]">
                      {searchText.trim().length >= 2
                        ? searching
                          ? 'Searching serving index...'
                          : `Matching Accounts (${searchResults?.total ?? 0})`
                        : 'Priority Review Accounts'}
                    </span>
                    <button
                      type="button"
                      onClick={() => setSearchOpen(false)}
                      className="text-[11px] text-[#6f737b] hover:text-[#15191e]"
                    >
                      Esc
                    </button>
                  </div>
                  <div className="max-h-72 overflow-y-auto divide-y divide-[#e3e6ed]">
                    {(searchText.trim().length >= 2
                      ? (searchResults?.items || []).map((a) => ({
                          id: a.account_id,
                          status: mapTierToOperationalStatus(a.risk_tier),
                          meta: `${a.product_family || 'S'} • ${a.scheme_code || 'Standard'} • ${a.account_status}`,
                        }))
                      : (overview?.priority_review_accounts || []).slice(0, 6).map((a) => ({
                          id: a.account_id,
                          status: a.operational_status,
                          meta: `${a.branch_state} • ${a.top_indicator}`,
                        }))
                    ).map((row) => (
                      <div
                        key={row.id}
                        className="px-3 py-2 hover:bg-[#f3f3f7] flex items-center justify-between gap-2"
                      >
                        <button
                          type="button"
                          onClick={() => handleJumpAccount(row.id, 'dossier')}
                          className="text-left min-w-0 flex-1"
                        >
                          <div className="flex items-center gap-2">
                            <span className="mono-id font-bold text-[#15191e]">{row.id}</span>
                            <span className="text-[11px] px-2 py-0.5 rounded-md bg-[#fff3ef] text-[#d93400] border border-[#ff3d00]/20">
                              {row.status}
                            </span>
                          </div>
                          <div className="text-[11.5px] text-[#60646c] truncate mt-0.5">{row.meta}</div>
                        </button>
                        <div className="flex items-center gap-1 flex-shrink-0">
                          <button
                            type="button"
                            onClick={() => handleJumpAccount(row.id, 'graph')}
                            className="px-2 py-1 rounded-[7px] bg-[#000710] text-[#fcfcfd] text-[11px] font-medium hover:bg-[#ff3d00] transition-colors"
                          >
                            Graph
                          </button>
                          <button
                            type="button"
                            onClick={() => handleJumpAccount(row.id, 'flow')}
                            className="px-2 py-1 rounded-[7px] bg-white border border-[#e3e6ed] text-[#15191e] text-[11px] font-medium hover:border-[#ff3d00] hover:text-[#ff3d00] transition-colors"
                          >
                            Flow
                          </button>
                        </div>
                      </div>
                    ))}
                    {searchText.trim().length >= 2 && !searching && (searchResults?.items?.length ?? 0) === 0 && (
                      <div className="p-4 text-center text-[12.5px] text-[#60646c]">
                        No accounts matched <span className="mono-id text-[#15191e]">{searchText}</span>.
                      </div>
                    )}
                  </div>
                </div>
              </>
            )}
          </div>
        </div>

        {/* Right: Active Subject Quick-Context + Region Selector + Connectivity + Notifications + User Role */}
        <div className="flex items-center gap-2 flex-shrink-0">
          {/* Active Subject Pill (Compact inline access moved from old left sidebar) */}
          <div className="hidden xl:flex items-center gap-1.5 h-[34px] px-2.5 rounded-[9px] bg-[#f3f3f7] border border-[#e3e6ed]">
            <span className="w-2 h-2 rounded-full bg-[#ff3d00] flex-shrink-0" title="Active investigation context" />
            <span className="mono-id font-bold text-[11.5px] text-[#15191e] pr-1">{activeAccountId}</span>
            <Link
              to={`/accounts/${activeAccountId}`}
              className="px-1.5 py-0.5 rounded-[6px] bg-white border border-[#e3e6ed] text-[10.5px] font-medium text-[#15191e] hover:border-[#ff3d00]/40 hover:text-[#ff3d00] transition-colors"
            >
              Dossier
            </Link>
            <Link
              to={`/graph/${activeAccountId}`}
              className="px-1.5 py-0.5 rounded-[6px] bg-white border border-[#e3e6ed] text-[10.5px] font-medium text-[#15191e] hover:border-[#ff3d00]/40 hover:text-[#ff3d00] transition-colors"
            >
              Graph
            </Link>
            <Link
              to={`/money-flow/${activeAccountId}`}
              className="px-1.5 py-0.5 rounded-[6px] bg-white border border-[#e3e6ed] text-[10.5px] font-medium text-[#15191e] hover:border-[#ff3d00]/40 hover:text-[#ff3d00] transition-colors"
            >
              Flow
            </Link>
          </div>

          {/* Branch State / Partition Scope Selector */}
          {branchStates.length > 0 && (
            <select
              value={selectedStateFilter}
              onChange={(e) => setSelectedStateFilter(e.target.value)}
              aria-label="Filter region or partition"
              className="hidden lg:block h-[34px] px-2.5 rounded-[9px] bg-white border border-[#e3e6ed] text-[12px] text-[#15191e] focus:outline-none focus:border-[#ff3d00]"
            >
              <option value="ALL">All Regions ({branchStates.length})</option>
              {branchStates.map((st) => (
                <option key={st} value={st}>
                  {st}
                </option>
              ))}
            </select>
          )}

          {/* Connectivity Status Indicator */}
          <Link
            to="/monitoring"
            title="System connectivity and data freshness"
            className="hidden md:inline-flex items-center gap-1.5 h-[34px] px-2.5 rounded-[9px] bg-[#f3f3f7] border border-[#e3e6ed] text-[11px] font-mono text-[#60646c] hover:text-[#15191e] transition-colors"
          >
            <span
              className={`w-2 h-2 rounded-full ${systemReady ? 'bg-emerald-500' : 'bg-amber-500 animate-pulse'}`}
            />
            <span>{systemReady ? 'API ONLINE' : 'CONNECTING'}</span>
          </Link>

          {/* Operational Notification Bell */}
          <Link
            to="/monitoring"
            title="Operational monitoring events"
            className="relative h-[34px] w-[34px] rounded-[9px] bg-white border border-[#e3e6ed] flex items-center justify-center text-[#60646c] hover:text-[#15191e] hover:bg-[#f3f3f7] transition-colors"
          >
            <Bell className="w-4 h-4" />
            {unackCount > 0 && (
              <span className="absolute -top-1 -right-1 min-w-[16px] h-[16px] px-1 rounded-full bg-[#ff3d00] text-white font-mono text-[9.5px] flex items-center justify-center">
                {unackCount}
              </span>
            )}
          </Link>

          {/* Operator Role / Auth Control */}
          {user ? (
            <div className="flex items-center gap-2 pl-2 border-l border-[#e3e6ed]">
              <div className="hidden sm:flex flex-col text-right leading-tight">
                <span className="text-[12px] font-medium text-[#15191e]">{user.full_name}</span>
                <span className="font-mono text-[9.5px] uppercase text-[#ff3d00]">{user.role}</span>
              </div>
              <div className="w-8 h-8 rounded-[9px] bg-[#15191e] text-[#fcfcfd] flex items-center justify-center">
                <UserCircle2 className="w-4 h-4" />
              </div>
              <button
                type="button"
                onClick={() => {
                  clearSession();
                  navigate('/login');
                }}
                title="Sign out"
                className="p-1.5 rounded-lg text-[#60646c] hover:bg-[#f3f3f7] hover:text-[#15191e]"
              >
                <LogOut className="w-4 h-4" />
              </button>
            </div>
          ) : (
            <Link to="/login" className="mulex-btn-primary h-[34px] px-3 text-[12.5px]">
              <LogIn className="w-3.5 h-3.5" />
              <span>Sign In</span>
            </Link>
          )}
        </div>
      </header>

      {/* Main Full-Width Workspace Surface (Zero Left Sidebar — Bottom Dock Clears Automatically) */}
      <main
        className={`flex-1 min-w-0 w-full ${
          isGraphRoute ? 'p-0 pb-[62px] flex flex-col' : 'p-4 lg:p-5 pb-[84px] bg-[#f3f3f7]/55'
        }`}
      >
        {children}
      </main>

      {/* Bottom Workspaces Quick-Launcher Sheet (for compact screens or Workspaces button click) */}
      {workspacesDrawerOpen && (
        <div className="fixed inset-0 z-50 flex items-end justify-center">
          <div className="fixed inset-0 bg-[#000710]/40 backdrop-blur-[1px]" onClick={() => setWorkspacesDrawerOpen(false)} />
          <div className="relative z-10 w-full max-w-4xl mx-4 mb-[72px] bg-white border border-[#e3e6ed] rounded-[16px] shadow-2xl p-4 space-y-3">
            <div className="flex items-center justify-between border-b border-[#e3e6ed] pb-2.5">
              <div className="flex items-center gap-2">
                <Layers className="w-4 h-4 text-[#ff3d00]" />
                <span className="font-mono text-[11px] uppercase tracking-[0.06em] text-[#15191e] font-bold">
                  All MULE-X Workspaces & Model Intelligence
                </span>
              </div>
              <button
                type="button"
                onClick={() => setWorkspacesDrawerOpen(false)}
                className="p-1 rounded-lg text-[#60646c] hover:bg-[#f3f3f7] hover:text-[#15191e]"
                aria-label="Close workspaces launcher"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
              {allNavItems.map((item) => {
                const active = isNavItemActive(item);
                return (
                  <NavLink
                    key={item.to}
                    to={resolveNavTarget(item)}
                    onClick={() => setWorkspacesDrawerOpen(false)}
                    className={`flex items-center gap-2.5 px-3 py-2.5 rounded-[10px] text-[12.5px] font-medium border transition-colors ${
                      active
                        ? 'bg-[#fff3ef] text-[#ff3d00] border-[#ff3d00]/30'
                        : item.featured
                        ? 'bg-[#15191e] text-white border-[#15191e] hover:bg-[#ff3d00] hover:border-[#ff3d00]'
                        : 'bg-[#fcfcfd] text-[#15191e] border-[#e3e6ed] hover:border-[#ff3d00]/30 hover:bg-[#fff3ef]/40'
                    }`}
                  >
                    <span>{item.icon}</span>
                    <span className="truncate">{item.label}</span>
                  </NavLink>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* Persistent Fixed Bottom Workspace Dock (Moved From Left Sidebar to Below Screen) */}
      <nav
        aria-label="Primary Workspace Navigation"
        className="fixed bottom-0 left-0 right-0 z-40 h-[62px] bg-white/95 backdrop-blur-md border-t border-[#e3e6ed] shadow-[0_-4px_20px_rgba(15,23,42,0.06)] px-3 lg:px-5 flex items-center justify-between gap-2"
      >
        {/* Left: Interactive Workspaces Button */}
        <button
          type="button"
          onClick={() => setWorkspacesDrawerOpen((v) => !v)}
          className={`flex-shrink-0 inline-flex items-center gap-1.5 h-[40px] px-3 rounded-[10px] border font-mono text-[10.5px] uppercase tracking-[0.06em] transition-colors ${
            workspacesDrawerOpen
              ? 'bg-[#15191e] text-white border-[#15191e]'
              : 'bg-[#f3f3f7] text-[#15191e] border-[#e3e6ed] hover:border-[#ff3d00]/40 hover:text-[#ff3d00]'
          }`}
          title="Open all workspaces launcher"
        >
          <Layers className="w-3.5 h-3.5 text-[#ff3d00]" />
          <span className="hidden sm:inline">Workspaces</span>
        </button>

        {/* Center: Investigation Workspace Navigation Items */}
        <div className="flex-1 min-w-0 flex items-center justify-center gap-1 overflow-x-auto no-scrollbar py-1">
          {PRIMARY_NAV.map((item) => {
            const active = isNavItemActive(item);
            return (
              <NavLink
                key={item.to}
                to={resolveNavTarget(item)}
                className={`relative group flex-shrink-0 flex flex-col items-center justify-center gap-0.5 px-2.5 xl:px-3 h-[46px] rounded-[10px] transition-all border ${
                  active
                    ? 'bg-[#fff3ef] text-[#ff3d00] border-[#ff3d00]/25 shadow-sm'
                    : 'bg-transparent text-[#60646c] border-transparent hover:bg-[#f3f3f7] hover:text-[#15191e]'
                }`}
              >
                {active && (
                  <span className="absolute -top-[1px] left-3 right-3 h-[2px] rounded-full bg-[#ff3d00]" />
                )}
                <span className={active ? 'text-[#ff3d00]' : 'text-[#6f737b] group-hover:text-[#15191e]'}>
                  {item.icon}
                </span>
                <span className="text-[10.5px] font-medium leading-none whitespace-nowrap">{item.label}</span>
              </NavLink>
            );
          })}
        </div>

        {/* Right: Dedicated Model Intelligence Button (Separated & Highlighted) */}
        <div className="flex-shrink-0 pl-2 border-l border-[#e3e6ed] flex items-center">
          <NavLink
            to={MODEL_INTELLIGENCE_NAV.to}
            className={`relative group inline-flex items-center gap-2 px-3.5 h-[42px] rounded-[10px] border text-[12px] font-medium transition-all whitespace-nowrap ${
              isNavItemActive(MODEL_INTELLIGENCE_NAV)
                ? 'bg-[#ff3d00] text-white border-[#ff3d00] shadow-sm'
                : 'bg-[#15191e] text-white border-[#15191e] hover:bg-[#ff3d00] hover:border-[#ff3d00]'
            }`}
          >
            <Cpu className="w-4 h-4 flex-shrink-0" />
            <span>Model Intelligence</span>
          </NavLink>
        </div>
      </nav>

      {/* Non-intrusive Toast Notification Stack (Positioned cleanly above Bottom Dock) */}
      {toasts.length > 0 && (
        <div className="fixed bottom-[74px] right-4 z-50 space-y-2 max-w-sm w-full pointer-events-none">
          {toasts.map((t) => (
            <div
              key={t.id}
              className="pointer-events-auto bg-white border border-[#e3e6ed] rounded-[12px] shadow-lg p-3.5 flex items-start gap-2.5"
            >
              <ShieldAlert
                className={`w-4 h-4 mt-0.5 flex-shrink-0 ${
                  t.tone === 'error'
                    ? 'text-red-600'
                    : t.tone === 'warning'
                    ? 'text-amber-600'
                    : t.tone === 'success'
                    ? 'text-emerald-600'
                    : 'text-[#ff3d00]'
                }`}
              />
              <div className="flex-1 min-w-0">
                <div className="text-[13px] font-medium text-[#15191e]">{t.title}</div>
                {t.detail && <div className="text-[12px] text-[#60646c] mt-0.5">{t.detail}</div>}
              </div>
              <button
                type="button"
                onClick={() => dismissToast(t.id)}
                className="text-[#6f737b] hover:text-[#15191e]"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
