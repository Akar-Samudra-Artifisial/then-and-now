import type { NextConfig } from "next";

const isDev = process.env.NODE_ENV === "development";

/** Origin of the Then & Now API (same env precedence as lib/api.ts). */
function apiOrigin(): string {
  const raw = process.env.NEXT_PUBLIC_API_URL ?? process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000";
  try {
    return new URL(raw).origin;
  } catch {
    return "http://localhost:8000";
  }
}

/** Basemap style, tiles, sprites and glyphs used by components/StationMap.tsx. */
const MAP_ORIGIN = "https://tiles.openfreemap.org";

const API_ORIGIN = apiOrigin();

const csp = [
  "default-src 'self'",
  // Next injects inline bootstrap scripts; dev (React Refresh) also needs eval.
  `script-src 'self' 'unsafe-inline'${isDev ? " 'unsafe-eval'" : ""}`,
  "style-src 'self' 'unsafe-inline'",
  `img-src 'self' blob: data: ${API_ORIGIN} ${MAP_ORIGIN}`,
  "font-src 'self'",
  `connect-src 'self' ${API_ORIGIN} ${MAP_ORIGIN}${isDev ? " ws: wss:" : ""}`,
  // MapLibre spawns its tile workers from a blob: URL.
  "worker-src 'self' blob:",
  "child-src blob:",
  "object-src 'none'",
  "base-uri 'self'",
  "form-action 'self'",
  "frame-ancestors 'none'",
].join("; ");

const securityHeaders = [
  { key: "Content-Security-Policy", value: csp },
  { key: "X-Content-Type-Options", value: "nosniff" },
  { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
  { key: "X-Frame-Options", value: "DENY" },
  {
    key: "Permissions-Policy",
    value: "camera=(), microphone=(), geolocation=(), payment=(), usb=(), interest-cohort=()",
  },
];

const nextConfig: NextConfig = {
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
  async headers() {
    return [{ source: "/(.*)", headers: securityHeaders }];
  },
};

export default nextConfig;
