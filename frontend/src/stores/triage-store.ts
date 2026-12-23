import { create } from 'zustand';

interface TriageState {
  search: string;
  riskTier: string;
  page: number;
  pageSize: number;
  theme: 'dark' | 'light';
  recentAccounts: string[];
  setSearch: (search: string) => void;
  setRiskTier: (tier: string) => void;
  setPage: (page: number) => void;
  setPageSize: (pageSize: number) => void;
  resetFilters: () => void;
  toggleTheme: () => void;
  addRecentAccount: (accountId: string) => void;
}

export const useTriageStore = create<TriageState>((set) => ({
  search: '',
  riskTier: 'ALL',
  page: 1,
  pageSize: 25,
  theme: 'dark',
  recentAccounts: [],
  setSearch: (search) => set({ search, page: 1 }),
  setRiskTier: (riskTier) => set({ riskTier, page: 1 }),
  setPage: (page) => set({ page }),
  setPageSize: (pageSize) => set({ pageSize, page: 1 }),
  resetFilters: () => set({ search: '', riskTier: 'ALL', page: 1 }),
  toggleTheme: () =>
    set((state) => {
      const next = state.theme === 'dark' ? 'light' : 'dark';
      if (next === 'dark') {
        document.documentElement.classList.add('dark');
      } else {
        document.documentElement.classList.remove('dark');
      }
      return { theme: next };
    }),
  addRecentAccount: (accountId) =>
    set((state) => {
      const filtered = state.recentAccounts.filter((id) => id !== accountId);
      return { recentAccounts: [accountId, ...filtered].slice(0, 5) };
    }),
}));
