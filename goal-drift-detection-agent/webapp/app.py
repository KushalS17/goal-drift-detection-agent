"""
Flask Web Application for Goal Drift Detection Agent
Professional web interface with real-time monitoring and analytics
"""

import os
import sys
import json
import time
from datetime import datetime, timedelta
from flask import Flask, render_template, request, jsonify, session
from flask_socketio import SocketIO, emit
import plotly.graph_objs as go
import plotly.utils
import pandas as pd

# Add the parent directory to the path to import the agent
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'app'))

from unified_agent import UnifiedGoalDriftAgent

app = Flask(__name__)
app.config['SECRET_KEY'] = 'goal-drift-detection-agent-secret-key'
socketio = SocketIO(app, cors_allowed_origins="*")

# Get Endee OSS configuration from environment variables
ENDEE_HOST = os.getenv('ENDEE_HOST', 'localhost')
ENDEE_PORT = int(os.getenv('ENDEE_PORT', 8080))
ENDEE_AUTH_TOKEN = os.getenv('ENDEE_AUTH_TOKEN', '')

# Initialize the agent with Docker configuration
agent = UnifiedGoalDriftAgent(
    data_dir="./webapp_data",
    endee_host=ENDEE_HOST,
    endee_port=ENDEE_PORT,
    endee_auth_token=ENDEE_AUTH_TOKEN
)

# Store session data
sessions = {}

class WebSession:
    """Web session manager for the agent"""
    
    def __init__(self, session_id):
        self.session_id = session_id
        self.agent = UnifiedGoalDriftAgent(
            data_dir=f"./webapp_data/{session_id}",
            endee_host=ENDEE_HOST,
            endee_port=ENDEE_PORT,
            endee_auth_token=ENDEE_AUTH_TOKEN
        )
        self.goals = []
        self.actions = []
        self.drift_history = []
        self.created_at = datetime.now()
    
    def add_goal(self, goal_text, priority="medium", category="general"):
        """Add a goal and track it"""
        goal_id = self.agent.set_goal(goal_text, priority, category)
        goal_data = {
            'id': goal_id[:8],
            'text': goal_text,
            'priority': priority,
            'category': category,
            'timestamp': datetime.now().isoformat(),
            'actions_count': 0
        }
        self.goals.append(goal_data)
        
        # Auto-detect drift after adding goal
        if len(self.goals) > 0 and len(self.actions) > 0:
            drift_data = self.detect_drift()
            return goal_data, drift_data
        
        return goal_data
    
    def add_action(self, action_text, category="general", priority="medium"):
        """Add an action and track it"""
        action_id = self.agent.log_action(action_text, category, priority)
        action_data = {
            'id': action_id[:8],
            'text': action_text,
            'category': category,
            'priority': priority,
            'timestamp': datetime.now().isoformat()
        }
        self.actions.append(action_data)
        
        # Update action count for goals
        if self.goals:
            self.goals[-1]['actions_count'] += 1
        
        # Auto-detect drift after adding action
        if len(self.goals) > 0 and len(self.actions) > 0:
            drift_data = self.detect_drift()
            return action_data, drift_data
        
        return action_data
    
    def detect_drift(self):
        """Detect drift and store history"""
        is_drift, similarity, metrics = self.agent.detect_drift()
        
        # Handle case where there's no data for drift detection
        if similarity is None:
            similarity = 0.0
            is_drift = False
            metrics = {
                'trend': 'stable',
                'confidence': 0.0,
                'prediction': {},
                'current_similarity': 0.0,
                'running_average': 0.0
            }
        
        drift_data = {
            'timestamp': datetime.now().isoformat(),
            'is_drift': bool(is_drift),
            'similarity': float(similarity),
            'trend': str(metrics.get('trend', 'stable')),
            'confidence': float(metrics.get('confidence', 0.0)),
            'prediction': dict(metrics.get('prediction', {}))
        }
        
        self.drift_history.append(drift_data)
        
        # Keep only last 50 entries
        if len(self.drift_history) > 50:
            self.drift_history = self.drift_history[-50:]
        
        return drift_data
    
    def get_stats(self):
        """Get comprehensive statistics"""
        stats = self.agent.get_comprehensive_stats()
        
        # Add web-specific stats
        stats['web'] = {
            'goals_count': len(self.goals),
            'actions_count': len(self.actions),
            'drift_checks': len(self.drift_history),
            'session_duration': str(datetime.now() - self.created_at),
            'last_activity': datetime.now().isoformat()
        }
        
        return stats

def get_or_create_session():
    """Get or create a web session"""
    if 'session_id' not in session:
        session['session_id'] = f"session_{int(time.time())}_{os.urandom(4).hex()}"
        sessions[session['session_id']] = WebSession(session['session_id'])
    else:
        # Check if session exists in sessions dict, recreate if not
        if session['session_id'] not in sessions:
            sessions[session['session_id']] = WebSession(session['session_id'])
    
    return sessions[session['session_id']]

@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('index.html')

@app.route('/api/goals', methods=['GET', 'POST'])
def handle_goals():
    """Handle goals API"""
    web_session = get_or_create_session()
    
    if request.method == 'POST':
        data = request.json
        result = web_session.add_goal(
            data.get('text', ''),
            data.get('priority', 'medium'),
            data.get('category', 'general')
        )
        
        # Handle both single goal return and tuple return (with drift data)
        if isinstance(result, tuple):
            goal, drift_data = result
            # Emit drift detected event if drift was calculated
            if drift_data:
                socketio.emit('drift_detected', drift_data, room=session['session_id'])
        else:
            goal = result
        
        # Emit real-time update to all clients in the session
        socketio.emit('goal_added', goal, room=session['session_id'])
        
        return jsonify({'success': True, 'goal': goal})
    
    else:
        return jsonify({'goals': web_session.goals})

@app.route('/api/actions', methods=['GET', 'POST'])
def handle_actions():
    """Handle actions API"""
    web_session = get_or_create_session()
    
    if request.method == 'POST':
        data = request.json
        result = web_session.add_action(
            data.get('text', ''),
            data.get('category', 'general'),
            data.get('priority', 'medium')
        )
        
        # Handle both single action return and tuple return (with drift data)
        if isinstance(result, tuple):
            action, drift_data = result
            # Emit drift detected event if drift was calculated
            if drift_data:
                socketio.emit('drift_detected', drift_data, room=session['session_id'])
        else:
            action = result
        
        # Emit real-time update to all clients in the session
        socketio.emit('action_added', action, room=session['session_id'])
        
        return jsonify({'success': True, 'action': action})
    
    else:
        return jsonify({'actions': web_session.actions})

@app.route('/api/detect_drift', methods=['POST'])
def detect_drift():
    """Detect drift API"""
    web_session = get_or_create_session()
    drift_data = web_session.detect_drift()
    
    # Emit real-time update to all clients in the session
    socketio.emit('drift_detected', drift_data, room=session['session_id'])
    
    return jsonify({'success': True, 'drift': drift_data})

@app.route('/api/stats')
def get_stats():
    """Get statistics API"""
    web_session = get_or_create_session()
    stats = web_session.get_stats()
    return jsonify(stats)

@app.route('/api/charts/similarity')
def get_similarity_chart():
    """Get similarity trend chart data"""
    web_session = get_or_create_session()
    
    if not web_session.drift_history:
        return jsonify({'chart': None})
    
    # Create plotly chart
    timestamps = [datetime.fromisoformat(d['timestamp']) for d in web_session.drift_history]
    similarities = [d['similarity'] for d in web_session.drift_history]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=timestamps,
        y=similarities,
        mode='lines+markers',
        name='Similarity Score',
        line=dict(color='#2E86AB', width=3),
        marker=dict(size=6)
    ))
    
    # Add threshold line
    fig.add_hline(y=0.55, line_dash="dash", line_color="red", 
                  annotation_text="Drift Threshold (0.55)")
    
    fig.update_layout(
        title="Goal-Action Similarity Trend",
        xaxis_title="Time",
        yaxis_title="Similarity Score",
        yaxis=dict(range=[0, 1]),
        template="plotly_white",
        height=400,
        margin=dict(l=50, r=50, t=50, b=50)
    )
    
    chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    return jsonify({'chart': chart_json})

@app.route('/api/charts/categories')
def get_categories_chart():
    """Get categories distribution chart"""
    web_session = get_or_create_session()
    
    # Count categories
    goal_categories = {}
    action_categories = {}
    
    for goal in web_session.goals:
        goal_categories[goal['category']] = goal_categories.get(goal['category'], 0) + 1
    
    for action in web_session.actions:
        action_categories[action['category']] = action_categories.get(action['category'], 0) + 1
    
    fig = go.Figure()
    
    # Add goals
    if goal_categories:
        fig.add_trace(go.Bar(
            name='Goals',
            x=list(goal_categories.keys()),
            y=list(goal_categories.values()),
            marker_color='#2E86AB'
        ))
    
    # Add actions
    if action_categories:
        fig.add_trace(go.Bar(
            name='Actions',
            x=list(action_categories.keys()),
            y=list(action_categories.values()),
            marker_color='#A23B72'
        ))
    
    fig.update_layout(
        title="Goals and Actions by Category",
        xaxis_title="Category",
        yaxis_title="Count",
        template="plotly_white",
        height=400,
        barmode='group',
        margin=dict(l=50, r=50, t=50, b=50)
    )
    
    chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    return jsonify({'chart': chart_json})

@app.route('/api/export')
def export_data():
    """Export session data"""
    web_session = get_or_create_session()
    
    # Convert boolean values to strings for JSON serialization
    export_data = {
        'session_id': session['session_id'],
        'export_time': datetime.now().isoformat(),
        'goals': web_session.goals,
        'actions': web_session.actions,
        'drift_history': [
            {
                'timestamp': d['timestamp'],
                'is_drift': str(d['is_drift']),
                'similarity': d['similarity'],
                'trend': d['trend'],
                'confidence': d['confidence'],
                'prediction': d['prediction']
            } for d in web_session.drift_history
        ],
        'stats': web_session.get_stats()
    }
    
    return jsonify(export_data)

@socketio.on('connect')
def handle_connect():
    """Handle WebSocket connection"""
    session_id = session.get('session_id')
    if not session_id:
        # Create session if it doesn't exist
        session_id = f"session_{int(time.time())}_{os.urandom(4).hex()}"
        session['session_id'] = session_id
        sessions[session_id] = WebSession(session_id)
    
    # Join room for this session
    from flask_socketio import join_room
    join_room(session_id)
    
    print(f"Client connected to session: {session_id}")
    emit('connected', {'session_id': session_id})

@socketio.on('disconnect')
def handle_disconnect():
    """Handle WebSocket disconnection"""
    print(f"Client disconnected: {session.get('session_id')}")

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static/css', exist_ok=True)
    os.makedirs('static/js', exist_ok=True)
    
    print("🌐 Starting Goal Drift Detection Web Application...")
    print("📊 Open http://localhost:5000 in your browser")
    
    socketio.run(app, debug=False, host='0.0.0.0', port=5000, allow_unsafe_werkzeug=True)
