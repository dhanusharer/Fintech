/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        // Brex-inspired Enterprise Light Palette adapted for MULE-X
        orange: {
          action: "#ff3d00",
          warm: "#ff5900",
          hover: "#ff6b18",
          soft: "#fff3ef",
        },
        night: "#000710",
        "night-panel": "#0c1421",
        "night-raised": "#15191e",
        ink: "#15191e",
        slatebody: "#60646c",
        muted: "#6f737b",
        rule: "#e3e6ed",
        wash: "#f3f3f7",
        reverse: "#fcfcfd",
        canvas: "#ffffff",
        // Legacy aliases preserved safely so existing utility files never break
        background: "#ffffff",
        surface: "#f3f3f7",
        border: "#e3e6ed",
      },
      fontFamily: {
        sans: ['"Inter"', 'system-ui', '-apple-system', 'Arial', 'sans-serif'],
        mono: ['"Space Mono"', 'ui-monospace', 'SFMono-Regular', 'monospace'],
        serif: ['"DM Serif Display"', 'Georgia', 'serif'],
      },
      borderRadius: {
        card: "12px",
        btn: "10px",
        inset: "8px",
      },
      boxShadow: {
        "nav-edge": "rgba(66, 87, 138, 0.15) 0px 1px 0px 0px",
        "form-lift": "rgba(0, 0, 0, 0.04) 0px 1px 1px 0px",
        "panel-subtle": "0 1px 2px rgba(21, 25, 30, 0.04)",
      },
    },
  },
  plugins: [],
};
