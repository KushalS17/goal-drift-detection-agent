#!/bin/bash

echo "========================================"
echo "  Goal Drift Detection Agent"
echo "  Docker Setup Launcher"
echo "========================================"
echo

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo "[ERROR] Docker is not running"
    echo "Please start Docker Desktop first"
    exit 1
fi
echo "[SUCCESS] Docker is running"

# Check if docker-compose is available
if ! command -v docker-compose &> /dev/null; then
    echo "[ERROR] docker-compose is not installed"
    echo "Please install docker-compose first"
    exit 1
fi
echo "[SUCCESS] docker-compose is available"

# Create necessary directories
mkdir -p app/data
mkdir -p webapp_data

echo
echo "[INFO] Starting Endee OSS Vector Database..."
python run_endee_server.py &
ENDEE_PID=$!

# Wait for Endee OSS to start
echo "[INFO] Waiting for Endee OSS to initialize..."
sleep 5

# Check if Endee OSS is running
if ! curl -s http://localhost:8080/health > /dev/null; then
    echo "[ERROR] Failed to start Endee OSS server"
    kill $ENDEE_PID 2>/dev/null
    exit 1
fi
echo "[SUCCESS] Endee OSS is running on http://localhost:8080"

echo
echo "[INFO] Building and starting Docker containers..."
docker-compose -f docker-compose-app-only.yml up -d --build

if [ $? -ne 0 ]; then
    echo "[ERROR] Failed to start Docker containers"
    kill $ENDEE_PID 2>/dev/null
    exit 1
fi

echo "[SUCCESS] Docker containers started!"

# Wait for web app to be healthy
echo "[INFO] Waiting for web application to initialize..."
sleep 10

# Check if web app is running
if ! curl -s http://localhost:5000 > /dev/null; then
    echo "[WARNING] Web app might still be starting..."
    sleep 10
fi

echo
echo "[SUCCESS] Goal Drift Detection Agent is running!"
echo
echo "📍 Access Points:"
echo "   - Web App: http://localhost:5000"
echo "   - Endee OSS: http://localhost:8080"
echo
echo "📝 To view logs:"
echo "   docker logs goal-drift-app"
echo
echo "🛑 To stop services:"
echo "   docker-compose -f docker-compose-app-only.yml down"
echo

# Open browser (works on macOS and Linux)
echo "[INFO] Opening browser..."
if command -v open &> /dev/null; then
    open http://localhost:5000
elif command -v xdg-open &> /dev/null; then
    xdg-open http://localhost:5000
fi

echo "[INFO] Press Ctrl+C to stop all services..."

# Wait for interrupt signal
trap 'echo; echo "[INFO] Stopping services..."; docker-compose -f docker-compose-app-only.yml down; kill $ENDEE_PID 2>/dev/null; echo "[SUCCESS] All services stopped!"; exit 0' INT

# Keep script running
while true; do
    sleep 1
done
