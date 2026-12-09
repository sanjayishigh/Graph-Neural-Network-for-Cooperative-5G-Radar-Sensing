@echo off
title Cooperative 5G-Radar Sensing Platform Launcher
echo =====================================================================
echo  Cooperative 5G-Radar Sensing Intelligence Platform (Residual GCN)
echo =====================================================================
echo.

cd /d "%~dp0"

echo [1/2] Starting FastAPI Backend on http://127.0.0.1:8000 ...
start "Cooperative Radar Backend (FastAPI)" cmd /k "cd backend && python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload"

echo [2/2] Starting Vite Frontend on http://localhost:3000 ...
start "Cooperative Radar Frontend (Vite)" cmd /k "cd frontend && npm run dev"

timeout /t 3 /nobreak >nul
echo.
echo Launching web browser at http://localhost:3000 ...
start http://localhost:3000

echo.
echo Both services are running. Leave the backend and frontend terminal windows open.
pause

