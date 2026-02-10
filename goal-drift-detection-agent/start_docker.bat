@echo off
title Goal Drift Detection Agent - Docker Setup
color 0B

echo.
echo ========================================
echo   Goal Drift Detection Agent
echo   Docker Setup Launcher
echo ========================================
echo.

REM Check if Docker is running
docker info >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Docker is not running
    echo Please start Docker Desktop first
    pause
    exit /b 1
)
echo [SUCCESS] Docker is running

REM Check if docker-compose is available
docker-compose --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] docker-compose is not installed
    echo Please install docker-compose first
    pause
    exit /b 1
)
echo [SUCCESS] docker-compose is available

REM Create necessary directories
if not exist "app\data" mkdir app\data
if not exist "webapp_data" mkdir webapp_data

echo.
echo [INFO] Starting Endee OSS Vector Database...
start /B python run_endee_server.py

REM Wait for Endee OSS to start
echo [INFO] Waiting for Endee OSS to initialize...
timeout /t 5 /nobreak >nul

REM Check if Endee OSS is running
curl -s http://localhost:8080/health >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Failed to start Endee OSS server
    pause
    exit /b 1
)
echo [SUCCESS] Endee OSS is running on http://localhost:8080

echo.
echo [INFO] Building and starting Docker containers...
docker-compose -f docker-compose-app-only.yml up -d --build

if errorlevel 1 (
    echo [ERROR] Failed to start Docker containers
    pause
    exit /b 1
)

echo [SUCCESS] Docker containers started!

REM Wait for web app to be healthy
echo [INFO] Waiting for web application to initialize...
timeout /t 10 /nobreak >nul

REM Check if web app is running
curl -s http://localhost:5000 >nul 2>&1
if errorlevel 1 (
    echo [WARNING] Web app might still be starting...
    timeout /t 10 /nobreak >nul
)

echo.
echo [SUCCESS] Goal Drift Detection Agent is running!
echo.
echo 📍 Access Points:
echo    - Web App: http://localhost:5000
echo    - Endee OSS: http://localhost:8080
echo.
echo 📝 To view logs:
echo    docker logs goal-drift-app
echo.
echo 🛑 To stop services:
echo    docker-compose -f docker-compose-app-only.yml down
echo.

REM Open browser
echo [INFO] Opening browser...
start http://localhost:5000

echo [INFO] Press any key to stop all services...
pause >nul

echo.
echo [INFO] Stopping services...
docker-compose -f docker-compose-app-only.yml down

REM Stop Endee OSS server
echo [INFO] Stopping Endee OSS server...
taskkill /f /im python.exe >nul 2>&1

echo [SUCCESS] All services stopped!
pause
