# Goal Drift Detection Agent

Advanced AI-powered goal alignment monitoring system with real-time drift detection.

## 🚀 Features

- **Real-time Drift Detection**: Monitors alignment between goals and actions using advanced semantic similarity
- **AI-Powered Analysis**: Leverages sentence transformers for intelligent text understanding
- **Docker Integration**: Full containerized deployment with Endee OSS vector database
- **RESTful API**: Complete HTTP API for integration with external systems
- **Web Dashboard**: Interactive web interface for monitoring and management
- **WebSocket Support**: Real-time updates and notifications

## 📋 Prerequisites

- Python 3.9+
- Docker Desktop (for containerized deployment)
- Git

## 🛠️ Installation

### Option 1: Docker Deployment (Recommended)

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd goal-drift-detection-agent
   ```

2. **Start Endee OSS Vector Database**:
   ```bash
   python run_endee_server.py
   ```
   This starts the vector database on http://localhost:8080

3. **Start the Web Application**:
   ```bash
   docker-compose -f docker-compose-app-only.yml up -d --build
   ```
   The web app will be available at http://localhost:5000

### Option 2: Local Development

1. **Install dependencies**:
   ```bash
   pip install -r webapp/requirements.txt
   ```

2. **Run the application**:
   ```bash
   python webapp/app.py
   ```

## 🏗️ Architecture

```
┌─────────────────┐    HTTP     ┌─────────────────┐
│  Web App        │ ◄─────────► │  Endee OSS      │
│  (Flask)        │            │  Vector DB      │
│  Port: 5000     │            │  Port: 8080     │
└─────────────────┘            └─────────────────┘
        │                               │
        ▼                               ▼
┌─────────────────┐            ┌─────────────────┐
│  Session Data   │            │  Vector Data    │
│  (local mount)  │            │  (Docker vol)   │
└─────────────────┘            └─────────────────┘
```

## 📚 API Documentation

### Goals

#### Add a Goal
```http
POST /api/goals
Content-Type: application/json

{
  "text": "Learn machine learning",
  "priority": "high",
  "category": "learning"
}
```

#### Get All Goals
```http
GET /api/goals
```

#### Delete a Goal
```http
DELETE /api/goals/{goal_id}
```

### Actions

#### Log an Action
```http
POST /api/actions
Content-Type: application/json

{
  "text": "Completed ML course module",
  "priority": "medium",
  "category": "learning"
}
```

#### Get All Actions
```http
GET /api/actions
```

### Drift Detection

#### Detect Drift
```http
POST /api/detect_drift
```

#### Get Drift History
```http
GET /api/drift/history
```

## 🎯 Usage Examples

### Using the Web Interface

1. Open http://localhost:5000 in your browser
2. Add goals using the form
3. Log actions as you complete them
4. Monitor drift detection alerts
5. View analytics and trends

### Using the API

```python
import requests

# Add a goal
response = requests.post('http://localhost:5000/api/goals', json={
    'text': 'Master Python programming',
    'priority': 'high',
    'category': 'learning'
})
goal = response.json()

# Log an action
response = requests.post('http://localhost:5000/api/actions', json={
    'text': 'Completed Python tutorial',
    'priority': 'medium',
    'category': 'learning'
})
action = response.json()

# Detect drift
response = requests.post('http://localhost:5000/api/detect_drift')
drift = response.json()
```

## 🔧 Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `FLASK_ENV` | `production` | Flask environment |
| `ENDEE_HOST` | `localhost` | Endee OSS host |
| `ENDEE_PORT` | `8080` | Endee OSS port |
| `ENDEE_AUTH_TOKEN` | `""` | Authentication token |

### Docker Configuration

The system uses Docker Compose for containerized deployment:

- **goal-drift-app**: Flask web application
- **endee-oss**: Vector database (local deployment)

## 📊 Monitoring

### Health Checks

- **Web App**: http://localhost:5000
- **Endee OSS**: http://localhost:8080/health

### Logs

```bash
# View application logs
docker logs goal-drift-app

# View Endee OSS logs (if running in container)
docker logs endee-oss
```

## 🧪 Testing

### Run Tests

```bash
python -m pytest tests/
```

### API Testing

```bash
# Test health endpoint
curl http://localhost:5000

# Test API endpoints
curl -X POST http://localhost:5000/api/goals \
  -H "Content-Type: application/json" \
  -d '{"text":"Test goal","priority":"medium","category":"test"}'
```

## 🔒 Security

- All API endpoints use session-based authentication
- CORS is configured for cross-origin requests
- Docker containers run in isolated environments
- No sensitive data is logged

## 🚀 Deployment

### Production Deployment

1. **Configure environment variables**:
   ```bash
   export FLASK_ENV=production
   export ENDEE_HOST=your-endee-host
   ```

2. **Deploy with Docker Compose**:
   ```bash
   docker-compose -f docker-compose.yml up -d
   ```

3. **Set up reverse proxy** (nginx/Apache) for HTTPS

### Scaling

- Horizontal scaling: Deploy multiple app containers
- Vector database scaling: Use Endee OSS clustering
- Load balancing: Configure with nginx or HAProxy

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🆘 Troubleshooting

### Common Issues

1. **Container won't start**:
   - Check Docker Desktop is running
   - Verify ports 5000 and 8080 are available
   - Check logs: `docker logs goal-drift-app`

2. **Connection refused**:
   - Ensure Endee OSS is running on port 8080
   - Check firewall settings
   - Verify network connectivity

3. **Drift detection errors**:
   - Ensure you have both goals and actions
   - Check vector database connection
   - Review logs for specific errors

### Getting Help

- Check the [logs](#monitoring) for error messages
- Review the [API documentation](#api-documentation)
- Open an issue on GitHub

## 🔄 Version History

- **v2.0.0**: Docker integration with Endee OSS
- **v1.0.0**: Initial release with basic functionality

## 🙏 Acknowledgments

- [Sentence Transformers](https://github.com/UKPLab/sentence-transformers) for text embeddings
- [Flask](https://flask.palletsprojects.com/) for web framework
- [Endee OSS](https://github.com/endee-labs/endee) for vector database
- [Docker](https://www.docker.com/) for containerization

## 📞 Support

For support and questions:
- Create an issue on GitHub
- Email: support@goal-drift-detection.com
- Documentation: [Wiki](https://github.com/your-repo/wiki)
