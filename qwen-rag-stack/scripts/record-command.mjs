// Immutable execution receipts: command, actual exit, log hash and source tree.
import { createHash } from "node:crypto";
import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";

const [output, executable, ...args] = process.argv.slice(2);
if (!output || !executable) throw new Error("Usage: node scripts/record-command.mjs receipt.json node|npm <args>");
const receipt = resolve(output);
const logPath = receipt.replace(/\.json$/, "") + ".log";
if (existsSync(receipt) || existsSync(logPath)) throw new Error("Use a new receipt path; evidence is immutable");
mkdirSync(dirname(receipt), { recursive: true });
const git = (...argv) => spawnSync("git", argv, { encoding: "utf8", windowsHide: true }).stdout?.trim();
const repository = git("rev-parse", "--show-toplevel");
const codeCommit = git("rev-parse", "HEAD");
const hash = (value) => createHash("sha256").update(value).digest("hex");
const files = (git("ls-files", "--cached", "--others", "--exclude-standard") ?? "").split("\n").filter(Boolean);
const sourceHashes = Object.fromEntries(files.filter((path) => existsSync(resolve(path))).map((path) => [path, hash(readFileSync(path))]));
const started = new Date();
const command = executable === "npm" && process.platform === "win32"
  ? [process.execPath, join(dirname(process.execPath), "node_modules/npm/bin/npm-cli.js"), ...args]
  : [executable === "node" ? process.execPath : executable, ...args];
const child = spawn(command[0], command.slice(1), { windowsHide: true, env: process.env, stdio: ["ignore", "pipe", "pipe"] });
const chunks = [];
for (const stream of [child.stdout, child.stderr]) stream.on("data", (chunk) => {
  chunks.push(chunk); (stream === child.stdout ? process.stdout : process.stderr).write(chunk);
});
child.once("error", (error) => { chunks.push(Buffer.from(error.message)); });
child.once("close", (code, signal) => {
  const log = Buffer.concat(chunks);
  writeFileSync(logPath, log, { flag: "wx" });
  writeFileSync(receipt, JSON.stringify({ receipt_version: 2, command: [executable, ...args], cwd: process.cwd(),
    repository, code_commit: codeCommit, end_code_commit: git("rev-parse", "HEAD"), source_sha256: sourceHashes,
    started_at: started.toISOString(), ended_at: new Date().toISOString(),
    elapsed_seconds: (Date.now() - started.getTime()) / 1000, exit_code: code, signal,
    log: logPath, log_sha256: hash(log), node: process.version,
  }, null, 2) + "\n", { flag: "wx" });
  process.exitCode = code ?? 1;
});
for (const signal of ["SIGINT", "SIGTERM"]) process.on(signal, () => child.kill(signal));
