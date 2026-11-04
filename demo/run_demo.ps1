# RLVR-TestGen live demo. Needs Docker Desktop running; no GPU, no internet.
#   powershell -ExecutionPolicy Bypass -File demo\run_demo.ps1
# Step 3 takes about a minute per function on a 4-core laptop CPU.
$repo = Split-Path -Parent $PSScriptRoot
$root = Split-Path -Parent $repo
Set-Location $repo

Write-Host "`n=== 1. Why coverage is not enough: a suite with NO assertions ===" -ForegroundColor Cyan
uv run python scripts/demo_coverage_gap.py

Write-Host "`n=== 2. Starting the local model (llama.cpp, CPU) ===" -ForegroundColor Cyan
$server = Start-Process -PassThru -WindowStyle Hidden `
    -FilePath "$root\_tools\llama-b11900\llama-server.exe" `
    -ArgumentList "--model `"$root\_models\qwen2.5-coder-1.5b-instruct-q4_k_m.gguf`" --host 127.0.0.1 --port 8089 --ctx-size 4096 --threads 4 --parallel 1 --no-webui"
do {
    Start-Sleep -Seconds 2
    try { $ready = (Invoke-RestMethod http://127.0.0.1:8089/health).status -eq "ok" } catch { $ready = $false }
} until ($ready)

try {
    Write-Host "`n=== 3. Generate tests, RUN them in the sandbox, report the evidence ===" -ForegroundColor Cyan
    uv run python scripts/generate_tests.py demo\shop.py shipping_band
} finally {
    Stop-Process -Id $server.Id -Force
}
