/**
 * Crisp inline vector SVG icons encoded as data URIs for Cytoscape entity nodes.
 * Zero external image dependencies; sharp rendering at every zoom factor.
 */

function toDataUri(svg: string): string {
  return `data:image/svg+xml;utf8,${encodeURIComponent(svg.trim())}`;
}

export const ENTITY_NODE_ICONS: Record<string, string> = {
  SEED_ACCOUNT: toDataUri(`
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#fcfcfd" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
      <path d="M3 10h18M5 10v8M9 10v8M15 10v8M19 10v8M2 18h20M12 3l9 5H3l9-5z"/>
    </svg>
  `),
  ACCOUNT: toDataUri(`
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#fcfcfd" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
      <rect x="3" y="5" width="18" height="14" rx="2"/>
      <path d="M3 10h18M7 15h4"/>
    </svg>
  `),
  PERSON: toDataUri(`
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#fcfcfd" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round">
      <circle cx="12" cy="8" r="4"/>
      <path d="M5 20c0-3.8 3.1-6 7-6s7 2.2 7 6"/>
    </svg>
  `),
  BRANCH: toDataUri(`
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#fcfcfd" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
      <path d="M4 20V6l8-3 8 3v14M9 20v-5h6v5M9 10h.01M15 10h.01"/>
    </svg>
  `),
  EXTERNAL_COUNTERPARTY: toDataUri(`
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#e2e8f0" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
      <path d="M7 17L17 7M17 7H9M17 7v8"/>
    </svg>
  `),
  FOREIGN_COUNTERPARTY: toDataUri(`
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#f3e8ff" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">
      <circle cx="12" cy="12" r="9"/>
      <path d="M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18"/>
    </svg>
  `),
  UNRESOLVED_ACCOUNT_ENDPOINT: toDataUri(`
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#fef3c7" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
      <circle cx="12" cy="12" r="9"/>
      <path d="M9.5 9.5a2.6 2.6 0 0 1 5 .8c0 1.7-2.5 2-2.5 3.7M12 17.5h.01"/>
    </svg>
  `),
};

// Community palette inspired by Semantic Scholar / dark forensic graphs (restrained, crisp contrast on #000710)
export const COMMUNITY_PALETTE = [
  '#38bdf8',
  '#34d399',
  '#a78bfa',
  '#fbbf24',
  '#fb7185',
  '#2dd4bf',
  '#818cf8',
  '#f472b6',
  '#60a5fa',
  '#4ade80',
];

export function communityColor(communityId?: number | null): string {
  if (communityId === null || communityId === undefined || communityId < 0) return '#64748b';
  return COMMUNITY_PALETTE[Math.abs(communityId) % COMMUNITY_PALETTE.length];
}
