import React from 'react';

interface MuleXLogoProps {
  size?: number;
  className?: string;
}

/**
 * Original minimal MULE-X geometric network-node SVG mark.
 * Uses #15191e ink frame and selective #ff3d00 action-orange signal focal node.
 */
export const MuleXLogo: React.FC<MuleXLogoProps> = ({ size = 28, className = '' }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 32 32"
    fill="none"
    xmlns="http://www.w3.org/2000/svg"
    className={className}
    aria-hidden="true"
  >
    <rect width="32" height="32" rx="8" fill="#15191e" />
    <path
      d="M8.5 22.5V10L16 17.2L23.5 10V22.5"
      stroke="#fcfcfd"
      strokeWidth="2.1"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
    <path d="M16 17.2V23" stroke="#8b8d98" strokeWidth="1.5" strokeLinecap="round" />
    <circle cx="8.5" cy="10" r="2.1" fill="#fcfcfd" />
    <circle cx="23.5" cy="10" r="2.1" fill="#fcfcfd" />
    <circle cx="16" cy="17.2" r="2.8" fill="#ff3d00" />
  </svg>
);
