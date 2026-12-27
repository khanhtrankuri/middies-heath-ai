import { spawn } from "node:child_process";
import { join } from "node:path";
import { root, runPython } from "./python-runtime.mjs";

process.env.MEDDIES_LOCAL_FILES_ONLY ??= "true";
// MEDDIES_API_PORT: use another port when 8000 is taken. vite.config.ts reads the same
// variable for its API proxy, so `npm run public` keeps working.
const apiPort = process.env.MEDDIES_API_PORT ?? "8000";
if (!/^\d{2,5}$/.test(apiPort)) throw new Error("MEDDIES_API_PORT must be a port number");
// --public: Vite proxies the API on the same origin and a Cloudflare quick
// tunnel publishes :5173 over HTTPS (needs cloudflared on PATH).
const publicTunnel = process.argv.includes("--public");
if (publicTunnel) {
  process.env.MEDDIES_PUBLIC_TUNNEL = "1";
  process.env.NEXT_PUBLIC_MEDDIES_API_URL = "/";
}
console.log("Meddies local: loading the configured Qwen3 model, BGE-M3, and reranker. First startup may take a minute.");
const children = [];
let stopping = false;
function stop(code = 0) {
  if (stopping) return;
  stopping = true;
  process.exitCode = code;
  for (const child of children) child.kill();
}
try {
  children.push(runPython(["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", apiPort, "--no-proxy-headers"], "baseline"));
  children.push(spawn(process.execPath, [join(root, "node_modules/vite/bin/vite.js"), "--mode", "local-node", "--host", "127.0.0.1", "--port", "5173", "--strictPort"], {
    cwd: root, stdio: "inherit", env: process.env, windowsHide: true,
  }));
  if (publicTunnel) {
    console.log("Opening Cloudflare quick tunnel; the public https://*.trycloudflare.com URL is printed below.");
    // CLOUDFLARED_PATH helps when the install has not reached this shell's PATH yet.
    children.push(spawn(process.env.CLOUDFLARED_PATH ?? "cloudflared", ["tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:5173"], {
      cwd: root, stdio: "inherit", env: process.env, windowsHide: true,
    }));
  }
  for (const child of children) {
    child.on("error", (error) => { console.error(error.message); stop(1); });
    child.on("exit", (code) => { if (!stopping) stop(code ?? 1); });
  }
  for (const signal of ["SIGINT", "SIGTERM"]) process.on(signal, () => stop());
} catch (error) {
  console.error(error.message);
  stop(1);
}
