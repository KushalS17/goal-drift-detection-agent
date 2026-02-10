# Goal Drift Detection Agent

AI-Powered Goal Tracking with Real-time Drift Detection Using Vector Similarity

---

## Quick Start

### Docker Setup (Recommended)

```bash
# Start all services
start_docker.bat

# Access the application
# Web App: http://localhost:5000
# Vector DB API: http://localhost:8080
```

### Manual Setup

```bash
# 1. Start vector database
python run_endee_server.py

# 2. Start web application
docker-compose -f docker-compose-app-only.yml up -d --build

# 3. Open browser
# Navigate to http://localhost:5000
```

---

## Project Overview

The Goal Drift Detection Agent is an AI-powered system that helps you stay aligned with your goals by detecting when your daily actions drift away from your intended objectives. Using advanced sentence transformers and cosine similarity algorithms, it provides real-time feedback on how well your actions support your goals.

### Core Components

- **AI Model**: sentence-transformers/all-MiniLM-L6-v2 (384-dimensional embeddings)
- **Vector Database**: Endee OSS with HTTP API
- **Backend**: Python Flask with Socket.IO for real-time updates
- **Frontend**: Bootstrap 5 + Plotly.js for interactive charts
- **Algorithm**: Cosine similarity with configurable drift threshold

### How It Works

1. **Set Goals**: Define your objectives using natural language
2. **Log Actions**: Record daily activities and progress
3. **AI Analysis**: System analyzes semantic similarity between goals and actions
4. **Drift Detection**: Get alerts when actions deviate from goals
5. **Real-time Feedback**: Live dashboard with metrics and trends

---

## Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   AI Model     │    │ Vector DB      │    │  Web App       │
│                │    │                │    │                │
│ • Sentence     │    │ • Endee OSS    │    │ • Flask        │
│   Transformers  │    │ • 384-dim      │    │ • Socket.IO     │
│ • 384-dim      │    │   vectors       │    │ • Bootstrap 5   │
│   embeddings   │    │ • Cosine sim    │    │ • Plotly.js    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         └───────────────────────┴───────────────────────┘
                     Goal Drift Detection
```

---

## API Endpoints

### Web Application (Port 5000)

```http
# Get all goals
GET /api/goals
Response: {"goals": [...]}

# Add new goal
POST /api/goals
Content-Type: application/json
Body: {
    "text": "Learn Python",
    "priority": "high",
    "category": "career"
}
Response: {"success": true, "goal": {...}}

# Get all actions
GET /api/actions
Response: {"actions": [...]}

# Log new action
POST /api/actions
Content-Type: application/json
Body: {
    "text": "Completed tutorial",
    "priority": "medium",
    "category": "learning"
}
Response: {"success": true, "action": {...}}

# Detect drift
POST /api/detect_drift
Response: {"success": true, "drift": {...}}
```

### Vector Database (Port 8080)

```http
# Health check
GET /health
Response: {"service":"endee-oss","status":"healthy","version":"1.0.0"}

# Get statistics
GET /stats
Response: {"dimension":384,"status":"running","total_vectors":5,"type_distribution":{"action":2,"goal":3}}

# Add vector
POST /vectors
Content-Type: application/json
Body: {
    "vector": [0.1, 0.2, 0.3],
    "metadata": {"type": "goal"}
}
Response: {"id":"uuid","message":"Vector added successfully"}

# Search vectors
POST /search
Content-Type: application/json
Body: {
    "vector": [0.1, 0.2, 0.3],
    "top_k": 5
}
Response: {"count":1,"results":[...]}
```

---

## Usage Examples

### Web Interface

1. Open http://localhost:5000
2. Set goals with priority and category
3. Log daily actions
4. Monitor drift detection alerts
5. View similarity trends and analytics

### Programmatic Usage

```python
from app.unified_agent import UnifiedGoalDriftAgent

# Initialize agent
agent = UnifiedGoalDriftAgent()

# Set a goal
goal_id = agent.set_goal(
    "Learn Python programming", 
    priority="high", 
    category="career"
)

# Log actions
action_id = agent.log_action(
    "Completed Python tutorial chapter 1",
    category="learning",
    priority="medium"
)

# Detect drift
is_drift, similarity, metrics = agent.detect_drift()
print(f"Drift detected: {is_drift}")
print(f"Similarity score: {similarity:.3f}")
```

---

## Configuration

### Environment Variables

```bash
# Endee OSS Configuration
ENDEE_HOST=localhost          # Default: localhost
ENDEE_PORT=8080            # Default: 8080
ENDEE_AUTH_TOKEN=           # Default: empty

# Flask Configuration
FLASK_ENV=production         # Default: production
FLASK_DEBUG=False           # Default: False
```

### Custom Threshold

```python
# Initialize with custom drift threshold
agent = UnifiedGoalDriftAgent(
    data_dir="./my_data",
    drift_threshold=0.60  # Higher = more sensitive
)
```

---

## Run Commands

### Start Services

```bash
# Windows (Recommended)
start_docker.bat

# Linux/Mac
./start_docker.sh

# Manual Docker
docker-compose -f docker-compose-app-only.yml up -d --build

# Local Development
python run_endee_server.py
cd webapp && python app.py
```

### Stop Services

```bash
# Stop Docker containers
docker-compose -f docker-compose-app-only.yml down

# Stop local servers
# Press Ctrl+C in terminal
```

### Monitor Services

```bash
# Check Docker containers
docker ps

# View container logs
docker logs goal-drift-app

# Check vector database
curl http://localhost:8080/health
curl http://localhost:8080/stats
```

---

## Troubleshooting

### Common Issues

**Problem**: Port 5000 not accessible
```bash
# Check container status
docker ps

# Check container logs
docker logs goal-drift-app

# Restart container
docker-compose -f docker-compose-app-only.yml restart
```

**Problem**: Port 8080 not accessible
```bash
# Check if Endee OSS is running
curl http://localhost:8080/health

# Restart Endee OSS
python run_endee_server.py
```

**Problem**: Drift detection not working
```bash
# Verify both goals and actions exist
curl http://localhost:5000/api/goals
curl http://localhost:5000/api/actions

# Check vector database
curl http://localhost:8080/stats
```

---

## License

This project is licensed under the MIT License - see LICENSE file for details.
