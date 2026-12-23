import React, { useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import {
  LayoutDashboard,
  ShieldAlert,
  Compass,
  FileCheck2,
  Search,
  Sun,
  Moon,
  Layers,
  Database,
} from 'lucide-react';
import { useQuery } from '@tanstack/react-query';
import { apiClient } from '../../api/client';
import { useTriageStore } from '../../stores/triage-store';
import { useAuthStore } from '../../stores/auth-store';

export const Navbar: React.FC = () => {
  const location = useLocation();
  const navigate = useNavigate();
  const { theme, toggleTheme } = useTriageStore();
  const { user, clearSession } = useAuthStore();
  const [quickSearch, setQuickSearch] = useState('');

  // Live Backend Readiness Query
  const { data: health, isSuccess, isError } = useQuery({
    queryKey: ['health-ready'],
    queryFn: () => apiClient.checkHealthReady(),
    refetchInterval: 20000,
  });

  const handleQuickSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const id = quickSearch.trim().toUpperCase();
    if (!id) return;
    const formattedId = id.startsWith('ACCT_') ? id : `ACCT_${id}`;
    navigate(`/accounts/${formattedId}`);
    setQuickSearch('');
  };

  const navLinks = [
    { name: 'Dashboard', path: '/dashboard', icon: LayoutDashboard },
    { name: 'Investigation Queue', path: '/triage', icon: ShieldAlert },
    { name: 'Observatory', path: '/observatory', icon: Compass },
    { name: 'Cases', path: '/cases', icon: FileCheck2 },
  ];

  return (
    <header className="sticky top-0 z-50 glass-panel border-b border-border bg-[#080C14]/95 backdrop-blur-md">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-4">
        {/* Brand */}
        <Link to="/dashboard" className="flex items-center space-x-3 group flex-shrink-0">
          <div className="w-9 h-9 rounded-lg bg-gradient-to-br from-indigo-500 via-sky-500 to-emerald-500 flex items-center justify-center shadow-lg shadow-sky-500/20 group-hover:scale-105 transition-transform">
            <Layers className="w-5 h-5 text-white" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <span className="font-bold text-lg tracking-wider text-white">MULE-X</span>
              <span className="text-[10px] uppercase font-mono px-1.5 py-0.5 rounded bg-sky-500/20 text-sky-400 border border-sky-500/30">
                PHASE 3
              </span>
            </div>
            <p className="text-[10px] text-slate-400 font-medium">Evidence-First Mule Intelligence</p>
          </div>
        </Link>

        {/* Primary Navigation Links */}
        <nav className="hidden lg:flex items-center space-x-1">
          {navLinks.map((link) => {
            const Icon = link.icon;
            const isActive =
              location.pathname === link.path ||
              (link.path === '/triage' && location.pathname.startsWith('/accounts/'));
            return (
              <Link
                key={link.path}
                to={link.path}
                className={`flex items-center space-x-2 px-3 py-1.5 rounded-md text-sm font-medium transition-all ${
                  isActive
                    ? 'bg-surface-raised text-sky-400 border border-sky-500/30 shadow-sm'
                    : 'text-slate-300 hover:text-white hover:bg-surface/50'
                }`}
              >
                <Icon className={`w-4 h-4 ${isActive ? 'text-sky-400' : 'text-slate-400'}`} />
                <span>{link.name}</span>
              </Link>
            );
          })}
        </nav>

        {/* Global Quick Search */}
        <form onSubmit={handleQuickSearchSubmit} className="hidden md:flex items-center relative max-w-xs w-full">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 pointer-events-none" />
          <input
            type="text"
            placeholder="Jump to Account ID..."
            value={quickSearch}
            onChange={(e) => setQuickSearch(e.target.value)}
            className="w-full pl-9 pr-3 py-1.5 rounded-lg bg-[#0F172A] border border-border text-xs text-white placeholder-slate-500 focus:outline-none focus:border-sky-500 focus:ring-1 focus:ring-sky-500 font-mono"
          />
        </form>

        {/* Right Controls: Health Status & Theme */}
        <div className="flex items-center space-x-3 flex-shrink-0">
          <div className="hidden xl:flex items-center space-x-2 px-2.5 py-1 rounded-full bg-surface border border-border text-xs text-slate-300">
            <Database className="w-3.5 h-3.5 text-indigo-400" />
            <span className="font-mono text-[11px]">RBIH NFPC Phase 2</span>
          </div>

          {/* Health Status Pill */}
          <div
            className={`flex items-center space-x-1.5 px-2.5 py-1 rounded-full border text-xs font-mono font-medium ${
              isSuccess && health?.serving_data_ready
                ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30'
                : isError
                ? 'bg-red-500/10 text-red-400 border-red-500/30'
                : 'bg-amber-500/10 text-amber-400 border-amber-500/30'
            }`}
            title={`Serving Store: ${health?.total_accounts_indexed?.toLocaleString() ?? 0} indexed accounts`}
          >
            <span
              className={`w-2 h-2 rounded-full ${
                isSuccess && health?.serving_data_ready
                  ? 'bg-emerald-400 animate-pulse'
                  : isError
                  ? 'bg-red-400'
                  : 'bg-amber-400'
              }`}
            />
            <span className="hidden sm:inline">
              {isSuccess && health?.serving_data_ready
                ? `System Ready (${(health.total_accounts_indexed ?? 160153).toLocaleString()} Indexed)`
                : isError
                ? 'Backend Offline'
                : 'Connecting...'}
            </span>
          </div>

          {/* Auth Operator Status */}
          {user ? (
            <button
              onClick={() => clearSession()}
              className="hidden sm:flex items-center space-x-1.5 px-2.5 py-1 rounded-full bg-sky-500/10 border border-sky-500/30 text-[11px] font-mono text-sky-300 hover:bg-sky-500/20"
              title="Click to Sign Out"
            >
              <span>{user.username} • {user.role}</span>
            </button>
          ) : (
            <Link
              to="/login"
              className="px-2.5 py-1 rounded-full bg-surface border border-border text-[11px] font-mono text-slate-300 hover:text-white hover:border-sky-500/40"
            >
              Sign In
            </Link>
          )}

          {/* Theme Toggle Button */}
          <button
            onClick={toggleTheme}
            className="p-2 rounded-lg bg-surface border border-border text-slate-300 hover:text-white hover:bg-surface-raised transition-colors"
            title={`Switch to ${theme === 'dark' ? 'Light' : 'Dark'} mode`}
            aria-label="Toggle Theme"
          >
            {theme === 'dark' ? <Sun className="w-4 h-4 text-amber-400" /> : <Moon className="w-4 h-4 text-sky-400" />}
          </button>
        </div>
      </div>
    </header>
  );
};
