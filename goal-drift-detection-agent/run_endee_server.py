"""
Run Endee OSS server locally
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'endee'))

from simple_server import app

if __name__ == '__main__':
    print("🚀 Starting Endee OSS server locally...")
    print("📍 Available at: http://localhost:8080")
    app.run(host='0.0.0.0', port=8080, debug=False)
