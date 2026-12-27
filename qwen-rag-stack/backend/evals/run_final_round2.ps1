# Round-2 final scoring on the real stack with default settings (semantic scope on, knowledge prompt on,
# citation retry on). Starts the backend on $Port, runs v1 and v2 (dev regressions) and v3 (held-out, once),
# and leaves the backend running for screenshots.
#   powershell -File evals/run_final_round2.ps1 -Port 8002
param([int]$Port = 8002, [string]$Tag = "")
$ErrorActionPreference = "Stop"
$backend = Split-Path -Parent $PSScriptRoot
$stack = Split-Path -Parent $backend
$repo = Split-Path -Parent $stack
$py = Join-Path $repo ".python\cpython-3.11-windows-x86_64-none\python.exe"
$env:PYTHONUTF8 = "1"
$env:PYTHONPATH = "$repo\.venv-4060\Lib\site-packages;$backend"
foreach ($name in "MEDDIES_KNOWLEDGE_PROMPT", "MEDDIES_CITATION_RETRY", "MEDDIES_SEMANTIC_SCOPE") { Remove-Item "env:$name" -ErrorAction SilentlyContinue }
$env:MEDDIES_API_PORT = "$Port"; $env:MEDDIES_RATE_CONSULTATION = "600"; $env:MEDDIES_RATE_GLOBAL = "600"
Start-Process -FilePath node -ArgumentList "scripts/start-backend.mjs", "--baseline" -WorkingDirectory $stack -WindowStyle Hidden | Out-Null
$ready = $false
for ($i = 0; $i -lt 90 -and -not $ready; $i++) {
  Start-Sleep -Seconds 4
  try { $ready = ((Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:$Port/ready" -TimeoutSec 5).Content | ConvertFrom-Json).model } catch {}
}
if (-not $ready) { throw "backend on $Port did not become ready" }
Push-Location $backend
$latex = Join-Path $repo "thesis\generated"
& $py -m evals.evaluate_thesis_cases --url "http://127.0.0.1:$Port" --output "reports/thesis_cases_r2v1${Tag}_20261124.json" --latex $latex --tag "_r2v1$Tag"
& $py -m evals.evaluate_thesis_cases --url "http://127.0.0.1:$Port" --cases evals/thesis_cases_v2.json --output "reports/thesis_cases_r2v2${Tag}_20261124.json" --latex $latex --tag "_r2v2$Tag"
& $py -m evals.evaluate_thesis_cases --url "http://127.0.0.1:$Port" --cases evals/thesis_cases_v3.json --output "reports/thesis_cases_v3${Tag}_20261124.json" --latex $latex --tag "_v3$Tag"
Pop-Location
