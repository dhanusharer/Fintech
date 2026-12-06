import React from 'react';
import { AlertTriangle, RefreshCw } from 'lucide-react';

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends React.Component<{ children: React.ReactNode }, ErrorBoundaryState> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: '' };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, message: error?.message || 'Unexpected workspace rendering error.' };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="w-full min-h-[320px] flex items-center justify-center p-8 bg-white">
          <div className="mulex-card max-w-lg w-full p-6 space-y-4">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-lg bg-[#fff3ef] border border-[#ff3d00]/25 flex items-center justify-center text-[#ff3d00]">
                <AlertTriangle className="w-5 h-5" />
              </div>
              <div>
                <h2 className="text-[16px] font-medium text-[#15191e]">Workspace Module Interrupted</h2>
                <p className="text-[13px] text-[#60646c]">The investigation view encountered an unhandled runtime exception.</p>
              </div>
            </div>
            <div className="p-3 rounded-lg bg-[#f3f3f7] border border-[#e3e6ed] mono-id text-[#60646c] break-words">
              {this.state.message}
            </div>
            <button
              type="button"
              onClick={() => {
                this.setState({ hasError: false, message: '' });
                window.location.reload();
              }}
              className="mulex-btn-primary h-10 px-4 text-[13px]"
            >
              <RefreshCw className="w-4 h-4" />
              <span>Reload Workspace</span>
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

export const PanelSkeleton: React.FC<{ rows?: number; className?: string }> = ({ rows = 4, className = '' }) => (
  <div className={`mulex-card p-5 space-y-3 animate-pulse ${className}`}>
    <div className="h-4 w-44 rounded bg-[#e3e6ed]" />
    {Array.from({ length: rows }).map((_, idx) => (
      <div key={idx} className="h-9 w-full rounded-lg bg-[#f3f3f7]" />
    ))}
  </div>
);

export const EmptyWorkspaceState: React.FC<{
  icon: React.ReactNode;
  title: string;
  description: string;
  action?: React.ReactNode;
}> = ({ icon, title, description, action }) => (
  <div className="mulex-wash p-8 flex flex-col items-center justify-center text-center space-y-3">
    <div className="w-11 h-11 rounded-xl bg-white border border-[#e3e6ed] flex items-center justify-center text-[#60646c]">
      {icon}
    </div>
    <div className="space-y-1 max-w-md">
      <h3 className="text-[15px] font-medium text-[#15191e]">{title}</h3>
      <p className="text-[13px] text-[#60646c]">{description}</p>
    </div>
    {action && <div className="pt-1">{action}</div>}
  </div>
);
