@echo off
title Goal Drift Detection Agent - Web Application
color 0A

echo.
echo ========================================
echo   Goal Drift Detection Agent
echo   Web Application Launcher
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH
    echo Please install Python 3.8 or higher
    echo Download from: https://www.python.org/downloads/
    pause
    exit /b 1
)

echo [INFO] Python detected
python --version

REM Check if required packages are installed
echo.
echo [INFO] Checking dependencies...

python -c "import flask, flask_socketio, plotly, pandas" >nul 2>&1
if errorlevel 1 (
    echo [WARNING] Some dependencies are missing
    echo [INFO] Installing required packages...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies
        pause
        exit /b 1
    )
    echo [SUCCESS] Dependencies installed successfully
) else (
    echo [SUCCESS] All dependencies are available
)

REM Create necessary directories
if not exist "templates" mkdir templates
if not exist "webapp_data" mkdir webapp_data
if not exist "..\app\data" mkdir "..\app\data"

echo.
echo [INFO] Starting Goal Drift Detection Web Application...
echo [INFO] Please wait for the server to initialize...
echo.

REM Start the web application in background
start /B python app.py

REM Wait for server to start (AI model loading takes time)
echo [INFO] Waiting for server to initialize (AI model loading)...
timeout /t 35 /nobreak >nul

REM Open the browser automatically
echo [INFO] Opening browser...
start http://localhost:5000

echo [SUCCESS] Web application started and browser opened!
echo [INFO] The application is running at http://localhost:5000
echo [INFO] Press Ctrl+C in the console window to stop the server
echo.

REM Keep the window open
echo [INFO] Server is running. Close this window to stop the server.
pause >nul
