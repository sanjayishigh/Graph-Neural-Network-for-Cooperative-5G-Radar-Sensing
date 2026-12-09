# Cooperative 5G-Radar Sensing Platform Launcher (PowerShell)
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host " Cooperative 5G-Radar Sensing Intelligence Platform (Residual GCN)" -ForegroundColor Cyan
Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host ""

Write-Host "[1/2] Starting FastAPI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Green
Start-Process -FilePath "cmd.exe" -ArgumentList "/k cd backend && python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload"

Write-Host "[2/2] Starting Vite Frontend on http://localhost:3000 ..." -ForegroundColor Green
Start-Process -FilePath "cmd.exe" -ArgumentList "/k cd frontend && npm run dev"

Start-Sleep -Seconds 3
Write-Host "Launching web browser at http://localhost:3000 ..." -ForegroundColor Yellow
Start-Process "http://localhost:3000"

Write-Host "`nBoth services are running. Leave the backend and frontend terminal windows open." -ForegroundColor Cyan

