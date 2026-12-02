import type { NextConfig } from "next";

const backendProxyOrigin = process.env.SAFEPAY_BACKEND_PROXY_ORIGIN;

const nextConfig: NextConfig = {
  async rewrites() {
    if (!backendProxyOrigin) return [];
    return ["/health", "/api/:path*"].map((source) => ({
      source,
      destination: `${backendProxyOrigin}${source}`,
    }));
  },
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
};

export default nextConfig;
