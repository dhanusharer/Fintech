import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { AlertCircle, Lock, UserCheck } from 'lucide-react';
import { operationsApi } from '../services/operationsApi';
import { useAuthStore } from '../stores/auth-store';
import { useWorkspaceStore } from '../stores/workspace-store';
import { MuleXLogo } from '../components/common/MuleXLogo';

const DEV_ACCOUNTS = [
  { role: 'Investigator (L1)', user: 'investigator1', pass: 'mulex-dev-inv-2026!' },
  { role: 'Supervisor (Approval Gate)', user: 'supervisor1', pass: 'mulex-dev-sup-2026!' },
  { role: 'Platform Admin', user: 'admin1', pass: 'mulex-dev-adm-2026!' },
];

export const LoginPage: React.FC = () => {
  const navigate = useNavigate();
  const { setSession } = useAuthStore();
  const { pushToast } = useWorkspaceStore();
  const [username, setUsername] = useState('supervisor1');
  const [password, setPassword] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      const res = await operationsApi.login(username.trim(), password);
      setSession(res.access_token, res.user);
      pushToast({
        tone: 'success',
        title: `Signed in as ${res.user.full_name}`,
        detail: `Role: ${res.user.role} • Authenticated JWT session active.`,
      });
      navigate('/cases');
    } catch (err: any) {
      setError(err?.response?.data?.detail || 'Invalid username or password.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="w-full min-h-[calc(100vh-110px)] flex items-center justify-center p-6">
      <div className="mulex-card bg-white max-w-md w-full p-7 space-y-6">
        <div className="flex items-center gap-3">
          <MuleXLogo size={36} />
          <div>
            <h1 className="text-[20px] heading-tight">MULE-X Operator Sign-In</h1>
            <p className="text-[12.5px] text-[#60646c]">JWT & Role-Based Authorization for Investigation Governance</p>
          </div>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label className="block font-mono text-[10.5px] uppercase text-[#60646c] mb-1">Username</label>
            <input
              type="text"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              className="w-full h-10 px-3 rounded-[10px] bg-white border border-[#e3e6ed] mono-id text-[#15191e] focus:outline-none focus:border-[#ff3d00]"
              required
            />
          </div>
          <div>
            <label className="block font-mono text-[10.5px] uppercase text-[#60646c] mb-1">Password</label>
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Enter operator password"
              className="w-full h-10 px-3 rounded-[10px] bg-white border border-[#e3e6ed] mono-id text-[#15191e] focus:outline-none focus:border-[#ff3d00]"
              required
            />
          </div>

          {error && (
            <div className="p-3 rounded-[9px] bg-[#fff3ef] border border-[#ff3d00]/30 text-[12px] text-[#d93400] flex items-center gap-2">
              <AlertCircle className="w-4 h-4 flex-shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <button type="submit" disabled={loading} className="mulex-btn-primary w-full h-11 text-[13.5px] disabled:opacity-50">
            <Lock className="w-4 h-4" />
            <span>{loading ? 'Authenticating...' : 'Sign In'}</span>
          </button>
        </form>

        <div className="p-3.5 rounded-[10px] bg-[#f3f3f7] border border-[#e3e6ed] space-y-2">
          <div className="flex items-center gap-1.5 text-[11.5px] font-medium text-[#15191e]">
            <UserCheck className="w-3.5 h-3.5 text-[#ff3d00]" />
            <span>Local Non-Production Role Accounts (Click to Autofill)</span>
          </div>
          <div className="space-y-1">
            {DEV_ACCOUNTS.map((acc) => (
              <button
                key={acc.user}
                type="button"
                onClick={() => {
                  setUsername(acc.user);
                  setPassword(acc.pass);
                }}
                className="w-full text-left px-2.5 py-1.5 rounded-[7px] bg-white border border-[#e3e6ed] hover:border-[#ff3d00]/50 flex items-center justify-between text-[11.5px]"
              >
                <span className="text-[#15191e] font-medium">{acc.role}</span>
                <span className="mono-id text-[#60646c]">{acc.user}</span>
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
