# RLVR-TestGen web app: starts the local model and the page, then opens the browser.
#   powershell -ExecutionPolicy Bypass -File demo\run_app.ps1
# Needs Docker Desktop for the live screens. The Results screen works without it.
# Press Ctrl+C in this window to stop. A model server this script started is stopped too.
param(
    [int]$Port = 8000,
    [switch]$NoBrowser,
    [switch]$NoModel
)
$repo = Split-Path -Parent $PSScriptRoot
$root = Split-Path -Parent $repo
Set-Location $repo

function Test-Model {
    try { return (Invoke-RestMethod -TimeoutSec 2 http://127.0.0.1:8089/health).status -eq "ok" } catch { return $false }
}

Write-Host "`n=== 1. Docker ===" -ForegroundColor Cyan
docker info *> $null
if ($LASTEXITCODE -eq 0) {
    Write-Host "Docker is running."
} else {
    Write-Host "Docker is not running. Start Docker Desktop for the live screens; the page updates by itself." -ForegroundColor Yellow
}

$server = $null
Write-Host "`n=== 2. Local model (llama.cpp, CPU) ===" -ForegroundColor Cyan
if ($NoModel) {
    Write-Host "Skipped. Try it stays disabled until a model server is running."
} elseif (Test-Model) {
    Write-Host "Already running on port 8089."
} else {
    $exe = "$root\_tools\llama-b11900\llama-server.exe"
    $model = "$root\_models\qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"
    if ((Test-Path $exe) -and (Test-Path $model)) {
        # The trained adapters, if converted. They add 17 MB each and are off until a run asks.
        $adapterDir = "$root\_models\adapters"
        if (-not (Test-Path "$adapterDir\*.gguf")) {
            Write-Host "Converting the trained adapters (first run only)."
            uv run python scripts/convert_adapters_to_gguf.py
        }
        $adapters = (Get-ChildItem "$adapterDir\*.gguf" -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName }) -join ","
        $lora = if ($adapters) { " --lora `"$adapters`" --lora-init-without-apply" } else { "" }
        $server = Start-Process -PassThru -WindowStyle Hidden -FilePath $exe `
            -ArgumentList "--model `"$model`" --host 127.0.0.1 --port 8089 --ctx-size 4096 --threads 4 --parallel 1 --no-webui$lora"
        Write-Host "Loading" -NoNewline
        $tries = 0
        while (-not (Test-Model) -and $tries -lt 60) {
            Start-Sleep -Seconds 2
            Write-Host "." -NoNewline
            $tries++
        }
        Write-Host ""
        if (Test-Model) {
            # The server's default is to apply loaded adapters. Off, so only a named policy uses one.
            $loaded = @(Invoke-RestMethod http://127.0.0.1:8089/lora-adapters | ForEach-Object { $_ })
            if ($loaded.Count -gt 0) {
                $off = ConvertTo-Json -InputObject @($loaded | ForEach-Object { @{ id = $_.id; scale = 0 } })
                Invoke-RestMethod -Method Post -ContentType "application/json" -Body $off http://127.0.0.1:8089/lora-adapters | Out-Null
            }
            Write-Host "Ready, with $($loaded.Count) trained adapters available."
        } else { Write-Host "It did not become ready. The header on the page shows its status." -ForegroundColor Yellow }
    } else {
        Write-Host "Not found at $exe or $model. Try it stays disabled; the other screens still work." -ForegroundColor Yellow
    }
}

Write-Host "`n=== 3. Web page ===" -ForegroundColor Cyan
if (-not (Test-Path "frontend\dist\index.html")) {
    Write-Host "Building the page (first run only)."
    Push-Location frontend
    if (-not (Test-Path "node_modules")) { npm install }
    npm run build
    Pop-Location
}

$url = "http://127.0.0.1:$Port"
Write-Host "Open $url" -ForegroundColor Green
if (-not $NoBrowser) {
    # Waits for the server, then opens the page without blocking this window.
    Start-Job -ArgumentList $url {
        param($target)
        for ($i = 0; $i -lt 60; $i++) {
            try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 "$target/api/status" | Out-Null; Start-Process $target; return } catch { Start-Sleep -Seconds 1 }
        }
    } | Out-Null
}

try {
    uv run uvicorn rlvr_testgen.serving.app:app --host 127.0.0.1 --port $Port --log-level warning
} finally {
    if ($server) { Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue }
}
