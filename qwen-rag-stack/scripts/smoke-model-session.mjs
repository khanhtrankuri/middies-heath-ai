// One reproducible command owns a temporary real-model API and its cleanup.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createServer } from "node:net";
import { once } from "node:events";
import { backend, resolvePython, root, runtimeEnvironment } from "./python-runtime.mjs";

const [choice, adapter, report] = process.argv.slice(2);
if (choice !== "--adapter" || !adapter || !report) throw new Error("Usage: node scripts/smoke-model-session.mjs --adapter backend-relative-adapter report.json");
const reservation = createServer();
reservation.listen(0, "127.0.0.1");
await once(reservation, "listening");
const port = reservation.address().port;
await new Promise((resolve) => reservation.close(resolve));
const env = { ...runtimeEnvironment(), MEDDIES_MODEL_PROVIDER: "transformers", MEDDIES_BASE_MODEL: "Qwen/Qwen3-1.7B",
  MEDDIES_MODEL_PATH: adapter, MEDDIES_LOCAL_FILES_ONLY: "true", MEDDIES_RAG_ENABLED: "false",
  MEDDIES_ALLOW_TEMPLATE_FALLBACK: "false", HF_HUB_OFFLINE: "1", TRANSFORMERS_OFFLINE: "1",
  MEDDIES_CORS_ORIGINS: "http://localhost:5173", SMOKE_BACKEND_URL: `http://127.0.0.1:${port}`,
  SMOKE_EXPECT_ADAPTER: "true", SMOKE_REPORT_PATH: report,
};
const selected = resolvePython(env);
const api = spawn(selected.python, ["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", String(port)], {
  cwd: backend, env: selected.env, windowsHide: true, stdio: ["ignore", "pipe", "pipe"],
});
for (const stream of [api.stdout, api.stderr]) stream.on("data", (chunk) => process.stdout.write(chunk));
const exited = once(api, "exit");
try {
  const deadline = Date.now() + 120000;
  let ready;
  while (Date.now() < deadline) {
    if (api.exitCode !== null) throw new Error("Real-model API exited during startup");
    try {
      const response = await fetch(`${env.SMOKE_BACKEND_URL}/ready`, { signal: AbortSignal.timeout(1000) });
      if (response.ok) { ready = await response.json(); break; }
    } catch { /* Wait for this owned API only. */ }
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  assert.equal(ready?.model, true, "Real adapter did not load");
  console.log(JSON.stringify({ readiness: ready }));
  const smoke = spawn(process.execPath, ["scripts/smoke-model.mjs"], { cwd: root, env, windowsHide: true, stdio: "inherit" });
  const [code] = await once(smoke, "exit");
  assert.equal(code, 0, "Real-model HTTP smoke failed");
} finally {
  api.kill();
  await exited;
}
