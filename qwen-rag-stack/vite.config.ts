import vinext from "vinext";
import { defineConfig } from "vite";
import hostingConfig from "./.openai/hosting.json";
import { sites } from "./scripts/vite/sites-vite-plugin";

const SITE_CREATOR_PLACEHOLDER_DATABASE_ID =
  "00000000-0000-4000-8000-000000000000";

const { d1, r2 } = hostingConfig;

// macOS Seatbelt blocks FSEvents, so Codex previews need polling for HMR.
const isCodexSeatbeltSandbox = process.env.CODEX_SANDBOX === "seatbelt";

const localBindingConfig = {
  main: "./worker/index.ts",
  compatibility_flags: ["nodejs_compat"],
  d1_databases: d1
    ? [
        {
          binding: d1,
          database_name: "site-creator-d1",
          database_id: SITE_CREATOR_PLACEHOLDER_DATABASE_ID,
        },
      ]
    : [],
  r2_buckets: r2
    ? [
        {
          binding: r2,
          bucket_name: "site-creator-r2",
        },
      ]
    : [],
};

export default defineConfig(async ({ command, mode }) => {
  // The local consultation UI only needs Node and the Python API. Avoid
  // starting the workerd runner on Windows for this development mode.
  const localNode = command === "serve" && mode === "local-node";
  // `npm run public`: one origin for UI + API so a Cloudflare quick tunnel to
  // :5173 serves both; visitors' browsers cannot reach localhost:8000.
  const publicTunnel = localNode && process.env.MEDDIES_PUBLIC_TUNNEL === "1";
  const apiPort = process.env.MEDDIES_API_PORT ?? "8000";
  const apiProxy = { target: `http://127.0.0.1:${apiPort}`, changeOrigin: true };
  // Keep Wrangler and Miniflare state project-local. These are non-secret tool
  // settings; application environment belongs in ignored `.env*` files.
  process.env.WRANGLER_WRITE_LOGS ??= "false";
  process.env.WRANGLER_LOG_PATH ??= ".wrangler/logs";
  process.env.MINIFLARE_REGISTRY_PATH ??= ".wrangler/registry";

  // Wrangler snapshots its log path while the Cloudflare plugin is imported.
  const workerPlugins = localNode ? [] : [
    (await import("@cloudflare/vite-plugin")).cloudflare({
      viteEnvironment: { name: "rsc", childEnvironments: ["ssr"] },
      inspectorPort: false,
      config: localBindingConfig,
    }),
  ];

  return {
    // Keep Node dev dependencies separate from the workerd build cache.
    ...(localNode ? { cacheDir: "node_modules/.vite-local-node" } : {}),
    server: {
      host: "0.0.0.0",
      allowedHosts: publicTunnel ? ["terminal.local", ".trycloudflare.com"] : ["terminal.local"],
      ...(publicTunnel ? { proxy: { "/api": apiProxy, "/ready": apiProxy, "/health": apiProxy } } : {}),
      watch: {
        ignored: ["**/backend/**"],
        ...(isCodexSeatbeltSandbox ? { useFsEvents: false, usePolling: true } : {}),
      },
    },
    plugins: [
      vinext(),
      sites(),
      ...workerPlugins,
    ],
  };
});
