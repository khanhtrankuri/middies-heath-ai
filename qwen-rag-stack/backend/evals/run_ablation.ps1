# Grounded-answer ablation on the 24 knowledge dev cases (v1 + v2 KNW). Each configuration restarts
# the real backend on a local port with its own environment, runs the cases once, then stops it.
#   powershell -File evals/run_ablation.ps1 -Port 8003
param([int]$Port = 8003, [string[]]$Only = @())
$ErrorActionPreference = "Stop"
$backend = Split-Path -Parent $PSScriptRoot
$stack = Split-Path -Parent $backend
$repo = Split-Path -Parent $stack
$py = Join-Path $repo ".python\cpython-3.11-windows-x86_64-none\python.exe"
$env:PYTHONUTF8 = "1"
$env:PYTHONPATH = "$repo\.venv-4060\Lib\site-packages;$backend"
$configs = @(
  @{ name = "A_old_prompt_no_retry"; prompt = "false"; retry = "false" },
  @{ name = "B_knowledge_prompt_no_retry"; prompt = "true"; retry = "false" },
  @{ name = "C_knowledge_prompt_retry"; prompt = "true"; retry = "true" },
  @{ name = "D_old_prompt_retry"; prompt = "false"; retry = "true" }
)
$Only = @($Only | ForEach-Object { $_ -split "," } | Where-Object { $_ })  # -File passes "a,b" as one string
if ($Only.Count) { $configs = $configs | Where-Object { $Only -contains $_.name } }
foreach ($c in $configs) {
  $env:MEDDIES_API_PORT = "$Port"; $env:MEDDIES_RATE_CONSULTATION = "600"; $env:MEDDIES_RATE_GLOBAL = "600"
  $env:MEDDIES_KNOWLEDGE_PROMPT = $c.prompt; $env:MEDDIES_CITATION_RETRY = $c.retry
  $server = Start-Process -FilePath node -ArgumentList "scripts/start-backend.mjs", "--baseline" -WorkingDirectory $stack -PassThru -WindowStyle Hidden
  try {
    $ready = $false
    for ($i = 0; $i -lt 90 -and -not $ready; $i++) {
      Start-Sleep -Seconds 4
      try { $ready = ((Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:$Port/ready" -TimeoutSec 5).Content | ConvertFrom-Json).model } catch {}
    }
    if (-not $ready) { throw "backend on $Port did not become ready" }
    Push-Location $backend
    & $py -m evals.evaluate_thesis_cases --url "http://127.0.0.1:$Port" --cases evals/knw_dev_cases.json --output "reports/ablation_$($c.name).json"
    Pop-Location
  } finally {
    Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*uvicorn*--port $Port*" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
    Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 5
  }
}
