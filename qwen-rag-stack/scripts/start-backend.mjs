import { runPython } from "./python-runtime.mjs";

const profile = process.argv.includes("--demo") ? "demo" : process.argv.includes("--baseline") ? "baseline" : undefined;
if (profile === "demo") console.log("Demo mode: sample responses only; no model download or GPU required.");
if (profile === "baseline") console.log("Local Qwen baseline: real model, no fine-tuned adapter; requires model weights and a RAG index.");
if (profile === "baseline") process.env.MEDDIES_LOCAL_FILES_ONLY ??= "true";
// MEDDIES_API_PORT: when 8000 is taken. MEDDIES_BEHIND_PROXY=1: the Docker edge
// (Caddy) forwards to this loopback-only port, so trust its X-Forwarded-For.
const port = process.env.MEDDIES_API_PORT ?? "8000";
if (!/^\d{2,5}$/.test(port)) throw new Error("MEDDIES_API_PORT must be a port number");
// One "--opt=*" token: click glob-expands a bare "*" argument on Windows.
const proxyArgs = process.env.MEDDIES_BEHIND_PROXY === "1" ? ["--proxy-headers", "--forwarded-allow-ips=*"] : ["--no-proxy-headers"];
try {
  runPython(["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", port, ...proxyArgs], profile);
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
