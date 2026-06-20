// Lightweight, dependency-free SVG icon set for ASTRAM.
// Stroke-based, 24x24 grid, currentColor — mirrors system font weight so
// icons sit visually level with text instead of competing with it.

const PATHS = {
  // Brand mark — used in the header and as the empty-state glyph
  trafficLight: (
    <>
      <rect x="8" y="2" width="8" height="16" rx="3" />
      <circle cx="12" cy="6" r="1.15" fill="currentColor" stroke="none" />
      <circle cx="12" cy="10" r="1.15" fill="currentColor" stroke="none" opacity="0.45" />
      <circle cx="12" cy="14" r="1.15" fill="currentColor" stroke="none" opacity="0.45" />
      <line x1="9" y1="18" x2="9" y2="21" />
      <line x1="15" y1="18" x2="15" y2="21" />
      <line x1="6.5" y1="21" x2="17.5" y2="21" />
    </>
  ),
  // Manpower
  shield: (
    <>
      <path d="M12 3.2 19 6v5.4c0 4.8-2.9 7.9-7 9.4-4.1-1.5-7-4.6-7-9.4V6l7-2.8z" />
      <path d="M8.7 12.2l2.2 2.2 4.4-4.4" />
    </>
  ),
  // Barricading
  cone: (
    <>
      <path d="M12 3.5l4.3 13.7H7.7L12 3.5z" />
      <path d="M9.4 11.3h5.2" />
      <path d="M8.3 14.8h7.4" />
      <path d="M5.5 20.5h13" />
      <path d="M7.2 17.2h9.6" />
    </>
  ),
  // Diversion / route
  route: (
    <>
      <circle cx="6" cy="18.5" r="2" />
      <circle cx="18" cy="5.5" r="2" />
      <path d="M8 18.5h4.5a4 4 0 0 0 4-4V10" />
      <path d="M13.8 7.3l2.7-2.7 2.7 2.7" />
    </>
  ),
  // Advisory message
  megaphone: (
    <>
      <path d="M3.5 9.8v4.4c0 .7.6 1.3 1.3 1.3h1.6l5 3.7V5l-5 3.7H4.8c-.7 0-1.3.6-1.3 1.1z" />
      <path d="M13.5 8.2a4.2 4.2 0 0 1 0 7.6" />
      <path d="M16.6 5.3a8.4 8.4 0 0 1 0 13.4" />
    </>
  ),
  // Historical insights
  book: (
    <>
      <path d="M4.5 5.2A2.3 2.3 0 0 1 6.8 3H19v15.3H6.8a2.3 2.3 0 0 0-2.3 2.2V5.2z" />
      <path d="M4.5 18.5A2.3 2.3 0 0 1 6.8 16.3H19" />
    </>
  ),
  // Alerts / errors
  alertTriangle: (
    <>
      <path d="M12 3.5l9.5 16.5H2.5L12 3.5z" />
      <line x1="12" y1="9.3" x2="12" y2="13.8" />
      <circle cx="12" cy="16.6" r="0.9" fill="currentColor" stroke="none" />
    </>
  ),
  checkCircle: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M7.7 12.4l2.7 2.7 5.9-5.9" />
    </>
  ),
  xCircle: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M9 9l6 6M15 9l-6 6" />
    </>
  ),
  // ML / learning pipeline
  cpu: (
    <>
      <rect x="6.5" y="6.5" width="11" height="11" rx="2" />
      <rect x="10" y="10" width="4" height="4" rx="0.6" />
      <path d="M9.5 2.5v3M14.5 2.5v3M9.5 18.5v3M14.5 18.5v3M2.5 9.5h3M2.5 14.5h3M18.5 9.5h3M18.5 14.5h3" />
    </>
  ),
  database: (
    <>
      <ellipse cx="12" cy="5.3" rx="7.5" ry="2.6" />
      <path d="M4.5 5.3v6c0 1.4 3.4 2.6 7.5 2.6s7.5-1.2 7.5-2.6v-6" />
      <path d="M4.5 11.3v6c0 1.4 3.4 2.6 7.5 2.6s7.5-1.2 7.5-2.6v-6" />
    </>
  ),
  refreshCw: (
    <>
      <path d="M3.5 12a8.5 8.5 0 0 1 14.1-6.4l2.4 2.1" />
      <path d="M20 3.5v4.6h-4.6" />
      <path d="M20.5 12a8.5 8.5 0 0 1-14.1 6.4l-2.4-2.1" />
      <path d="M4 20.5v-4.6h4.6" />
    </>
  ),
  // Summary tab
  barChart: (
    <>
      <line x1="4" y1="20.5" x2="20.5" y2="20.5" />
      <rect x="6" y="13.5" width="3.2" height="7" rx="0.4" />
      <rect x="10.9" y="9" width="3.2" height="11.5" rx="0.4" />
      <rect x="15.8" y="4.8" width="3.2" height="15.7" rx="0.4" />
    </>
  ),
  map: (
    <>
      <path d="M9 4.2 4.2 6v14L9 18.2l6 2 4.8-1.8v-14L15 6.2 9 4.2z" />
      <path d="M9 4.2v14M15 6.2v14" />
    </>
  ),
  // Predict / generate
  zap: <path d="M13 2 4.5 14h6L9.5 22 19.5 9h-6L14.5 2 13 2z" />,
  // Loading spinner
  spinner: (
    <>
      <circle cx="12" cy="12" r="9" opacity="0.2" />
      <path d="M21 12a9 9 0 0 0-9-9" />
    </>
  ),
  arrowRight: <path d="M5 12h13M13 6l6 6-6 6" />,
};

export default function Icon({ name, size = 18, strokeWidth = 1.8, className = "", style, spin = false }) {
  const content = PATHS[name];
  if (!content) return null;
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={strokeWidth}
      strokeLinecap="round"
      strokeLinejoin="round"
      className={spin ? `${className} astram-spin` : className}
      style={style}
      aria-hidden="true"
      focusable="false"
    >
      {content}
    </svg>
  );
}
