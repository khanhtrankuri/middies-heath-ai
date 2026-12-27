// Exercise the real HTTP server with a deliberately missing adapter/index.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createServer } from "node:net";
import { once } from "node:events";
import { backend, resolvePython, runtimeEnvironment } from "./python-runtime.mjs";

const reservation = createServer();
reservation.listen(0, "127.0.0.1");
await once(reservation, "listening");
const port = reservation.address().port;
await new Promise((resolve) => reservation.close(resolve));
const selected = resolvePython({ ...runtimeEnvironment(), MEDDIES_MODEL_PROVIDER: "transformers",
  MEDDIES_MODEL_PATH: "models/intentionally-unavailable-http-smoke", MEDDIES_RAG_ENABLED: "true",
  MEDDIES_RAG_INDEX_PATH: "data/intentionally-unavailable-index", MEDDIES_LOCAL_FILES_ONLY: "true",
  HF_HUB_OFFLINE: "1", TRANSFORMERS_OFFLINE: "1", MEDDIES_ALLOW_TEMPLATE_FALLBACK: "false",
});
const child = spawn(selected.python, ["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", String(port)], {
  cwd: backend, env: selected.env, windowsHide: true, stdio: ["ignore", "pipe", "pipe"],
});
let output = "";
for (const stream of [child.stdout, child.stderr]) stream.on("data", (chunk) => { output += chunk; });
const exited = once(child, "exit");
try {
  const deadline = Date.now() + 60000;
  let ready;
  while (Date.now() < deadline) {
    if (child.exitCode !== null) throw new Error(`API exited before startup: ${output}`);
    try {
      const response = await fetch(`http://127.0.0.1:${port}/ready`, { signal: AbortSignal.timeout(1000) });
      if (response.ok) { ready = await response.json(); break; }
    } catch { /* Poll only the process we just started. */ }
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  assert.equal(ready?.model, false, output);
  assert.equal(ready.rag, false);
  const post = (route, body) => fetch(`http://127.0.0.1:${port}${route}`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: AbortSignal.timeout(10000),
  });
  const consult = (messages) => post("/api/v1/consultation", { messages });
  const emergency = await consult([{ role: "user", content: "Tôi không đau ngực" },
    { role: "assistant", content: "Bạn còn triệu chứng gì?" }, { role: "user", content: "Bây giờ tôi đau ngực dữ dội" }]);
  assert.equal(emergency.status, 200);
  assert.equal((await emergency.json()).action, "EMERGENCY");
  const scope = await consult([{ role: "user", content: "Viết chương trình Python" }]);
  assert.equal((await scope.json()).action, "OUT_OF_SCOPE");
  const unavailable = await consult([{ role: "user", content: "Tôi đau bụng" }]);
  assert.equal(unavailable.status, 503);
  assert.doesNotMatch(await unavailable.text(), /CUDA|models\/|Traceback/);
  const rag = await post("/api/v1/rag/search", { query: "Đau đầu là gì?" });
  assert.equal(rag.status, 503);
  const information = await consult([{ role: "user", content: "Migraine là gì?" }]);
  assert.equal(information.status, 200);
  const degraded = await information.json();
  assert.equal(degraded.grounding_status, "degraded");
  assert.equal(degraded.provider, "planner-template");
  assert.deepEqual(degraded.citations, []);
  console.log(JSON.stringify({ passed: true, checks: 6, mode: "unavailable_model_and_rag_http",
    readiness: ready, emergency: "EMERGENCY", model_failure: 503, rag_failure: 503 }));
} finally {
  child.kill();
  await exited;
}
