"""
Endee OSS HTTP Server
Provides HTTP API for Endee vector database
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import traceback
import argparse
import os
import signal
import sys
from .db import EndeeDB, VectorResult

app = Flask(__name__)
CORS(app)

# Global database instance
db = None

def init_db(dimension=384, data_dir="./data"):
    """Initialize database"""
    global db
    if db is None:
        print(f"Initializing EndeeDB with dimension={dimension}, data_dir={data_dir}")
        db = EndeeDB(dimension=dimension, data_dir=data_dir)
    return db

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy", 
        "service": "endee-oss",
        "version": "1.0.0"
    })

@app.route('/api/v1/heartbeat', methods=['GET'])
def api_heartbeat():
    """API heartbeat for Chroma compatibility"""
    return jsonify({
        "status": "healthy",
        "timestamp": str(np.datetime64('now'))
    })

@app.route('/vectors', methods=['POST'])
def add_vector():
    """Add a vector to database"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400
            
        vector = data.get('vector')
        metadata = data.get('metadata', {})
        
        if not vector:
            return jsonify({"error": "Vector is required"}), 400
            
        vector_id = db.add_vector(vector, metadata)
        
        return jsonify({
            "id": vector_id,
            "message": "Vector added successfully"
        }), 201
        
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        print(f"Error adding vector: {e}")
        traceback.print_exc()
        return jsonify({"error": "Internal server error"}), 500

@app.route('/vectors/batch', methods=['POST'])
def add_vectors_batch():
    """Add multiple vectors to database"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400
            
        vectors = data.get('vectors', [])
        metadata_list = data.get('metadata', [])
        
        if len(vectors) != len(metadata_list):
            return jsonify({"error": "Vectors and metadata count must match"}), 400
            
        if not vectors:
            return jsonify({"error": "No vectors provided"}), 400
        
        ids = []
        for vector, metadata in zip(vectors, metadata_list):
            vector_id = db.add_vector(vector, metadata)
            ids.append(vector_id)
        
        return jsonify({
            "ids": ids,
            "message": f"Successfully added {len(ids)} vectors"
        }), 201
        
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        print(f"Error adding batch vectors: {e}")
        traceback.print_exc()
        return jsonify({"error": "Internal server error"}), 500

@app.route('/search', methods=['POST'])
def search_vectors():
    """Search for similar vectors"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400
            
        vector = data.get('vector')
        top_k = data.get('top_k', 5)
        filter_dict = data.get('filter', None)
        
        if vector is None:
            # Return all vectors if no query vector
            results = db.search(vector=None, top_k=top_k, filter=filter_dict)
        else:
            results = db.search(vector=vector, top_k=top_k, filter=filter_dict)
        
        # Convert results to JSON-serializable format
        json_results = []
        for result in results:
            json_results.append({
                "id": result.id,
                "vector": result.vector.tolist(),
                "metadata": result.metadata,
                "distance": float(result.distance),
                "similarity": float(1.0 - result.distance)  # Convert back to similarity
            })
        
        return jsonify({
            "results": json_results,
            "count": len(json_results)
        })
        
    except Exception as e:
        print(f"Error searching vectors: {e}")
        traceback.print_exc()
        return jsonify({"error": "Internal server error"}), 500

@app.route('/vectors/<vector_id>', methods=['GET'])
def get_vector(vector_id):
    """Get a specific vector by ID"""
    try:
        result = db.get_vector(vector_id)
        
        if result is None:
            return jsonify({"error": "Vector not found"}), 404
        
        return jsonify({
            "id": result.id,
            "vector": result.vector.tolist(),
            "metadata": result.metadata,
            "distance": float(result.distance)
        })
        
    except Exception as e:
        print(f"Error getting vector {vector_id}: {e}")
        traceback.print_exc()
        return jsonify({"error": "Internal server error"}), 500

@app.route('/vectors/<vector_id>', methods=['DELETE'])
def delete_vector(vector_id):
    """Delete a vector by ID"""
    try:
        success = db.delete_vector(vector_id)
        
        if not success:
            return jsonify({"error": "Vector not found"}), 404
        
        return jsonify({
            "message": "Vector deleted successfully",
            "id": vector_id
        })
        
    except Exception as e:
        print(f"Error deleting vector {vector_id}: {e}")
        traceback.print_exc()
        return jsonify({"error": "Internal server error"}), 500

@app.route('/stats', methods=['GET'])
def get_stats():
    """Get database statistics"""
    try:
        stats = db.get_stats()
        return jsonify(stats)
        
    except Exception as e:
        print(f"Error getting stats: {e}")
        traceback.print_exc()
        return jsonify({"error": "Internal server error"}), 500

@app.route('/collections', methods=['GET'])
def list_collections():
    """List collections (for compatibility)"""
    return jsonify({
        "collections": [
            {
                "id": "default",
                "name": "default",
                "metadata": {}
            }
        ]
    })

@app.route('/api/v1/collections', methods=['POST'])
def create_collection():
    """Create collection (for compatibility)"""
    return jsonify({
        "id": "default",
        "name": "default",
        "metadata": {}
    })

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500

def signal_handler(sig, frame):
    """Handle shutdown gracefully"""
    print("\nShutting down Endee OSS server...")
    if db:
        db._save_data()
    sys.exit(0)

if __name__ == '__main__':
    # Register signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    parser = argparse.ArgumentParser(description='Endee OSS HTTP Server')
    parser.add_argument('--host', default='0.0.0.0', help='Host to bind to')
    parser.add_argument('--port', type=int, default=8080, help='Port to bind to')
    parser.add_argument('--data-dir', default='./data', help='Data directory')
    parser.add_argument('--dimension', type=int, default=384, help='Vector dimension')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    
    args = parser.parse_args()
    
    # Initialize database
    init_db(dimension=args.dimension, data_dir=args.data_dir)
    
    print(f"🚀 Starting Endee OSS server")
    print(f"📍 Host: {args.host}")
    print(f"🔌 Port: {args.port}")
    print(f"📁 Data directory: {args.data_dir}")
    print(f"📊 Vector dimension: {args.dimension}")
    print(f"🔗 API endpoints:")
    print(f"   - Health: http://{args.host}:{args.port}/health")
    print(f"   - Add vector: POST http://{args.host}:{args.port}/vectors")
    print(f"   - Search: POST http://{args.host}:{args.port}/search")
    print(f"   - Stats: GET http://{args.host}:{args.port}/stats")
    print()
    
    try:
        app.run(host=args.host, port=args.port, debug=args.debug)
    except KeyboardInterrupt:
        signal_handler(None, None)
