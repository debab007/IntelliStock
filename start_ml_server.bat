@echo off
title IntelliStock ML Server

echo ============================================================
echo   IntelliStock ML Service — Startup
echo ============================================================
echo.

REM ── Open Windows Firewall for port 8000 (requires admin once) ──
netsh advfirewall firewall show rule name="IntelliStock ML Port 8000" >nul 2>&1
if %errorlevel% neq 0 (
    echo [INFO] Adding firewall rule for port 8000...
    netsh advfirewall firewall add rule name="IntelliStock ML Port 8000" ^
        protocol=TCP dir=in localport=8000 action=allow >nul 2>&1
    if %errorlevel% equ 0 (
        echo [OK]   Firewall rule added.
    ) else (
        echo [WARN] Could not add firewall rule — run as Administrator if teammate cannot connect.
    )
) else (
    echo [OK]   Firewall rule already exists.
)
echo.

REM ── Print your local IP so you can share it with your teammate ──
echo ── YOUR LOCAL IP ADDRESS ──────────────────────────────────────
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /i "IPv4"') do (
    set RAW=%%a
    setlocal enabledelayedexpansion
    set IP=!RAW: =!
    echo   !IP!
    endlocal
)
echo.
echo  Share this with your teammate:
echo    Same WiFi  →  http://<your IPv4 above>:8000
echo    Diff WiFi  →  run "ngrok http 8000" and share the https URL
echo.
echo ──────────────────────────────────────────────────────────────
echo  Teammate sets this in their Express .env:
echo    ML_SERVICE_URL=http://<your-ip>:8000
echo ──────────────────────────────────────────────────────────────
echo.

REM ── Start the ML service ──────────────────────────────────────
echo [INFO] Starting docker-compose...
echo        Press Ctrl+C to stop the server.
echo.

cd /d "%~dp0"
docker-compose up
