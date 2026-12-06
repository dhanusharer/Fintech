import { create } from 'zustand';

export interface ToastNotice {
  id: string;
  tone: 'success' | 'info' | 'warning' | 'error';
  title: string;
  detail?: string;
}

interface WorkspaceState {
  activeAccountId: string;
  selectedStateFilter: string;
  sidebarCollapsed: boolean;
  reducedMotion: boolean;
  toasts: ToastNotice[];
  setActiveAccountId: (id: string) => void;
  setSelectedStateFilter: (state: string) => void;
  toggleSidebar: () => void;
  setSidebarCollapsed: (collapsed: boolean) => void;
  toggleReducedMotion: () => void;
  pushToast: (toast: Omit<ToastNotice, 'id'>) => void;
  dismissToast: (id: string) => void;
}

const DEFAULT_ACCOUNT = 'ACCT_097111';

export const useWorkspaceStore = create<WorkspaceState>((set) => ({
  activeAccountId:
    typeof window !== 'undefined'
      ? localStorage.getItem('mulex_active_account') || DEFAULT_ACCOUNT
      : DEFAULT_ACCOUNT,
  selectedStateFilter: 'ALL',
  sidebarCollapsed: false,
  reducedMotion:
    typeof window !== 'undefined'
      ? window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches ?? false
      : false,
  toasts: [],
  setActiveAccountId: (id) => {
    if (!id) return;
    try {
      localStorage.setItem('mulex_active_account', id);
    } catch {
      // Ignore storage errors
    }
    set({ activeAccountId: id });
  },
  setSelectedStateFilter: (selectedStateFilter) => set({ selectedStateFilter }),
  toggleSidebar: () => set((s) => ({ sidebarCollapsed: !s.sidebarCollapsed })),
  setSidebarCollapsed: (sidebarCollapsed) => set({ sidebarCollapsed }),
  toggleReducedMotion: () => set((s) => ({ reducedMotion: !s.reducedMotion })),
  pushToast: (toast) => {
    const id = `toast-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    set((s) => ({ toasts: [...s.toasts.slice(-3), { ...toast, id }] }));
    if (typeof window !== 'undefined') {
      window.setTimeout(() => {
        set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) }));
      }, 4500);
    }
  },
  dismissToast: (id) => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),
}));
