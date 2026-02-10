"""
Simple Endee OSS Server for Docker
Minimal implementation for quick deployment
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import os
import uuid
from datetime import datetime

app = Flask(__name__)
CORS(app)

# In-memory storage
vectors = {}
metadata = {}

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
    """API heartbeat for compatibility"""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
    })

@app.route('/vectors', methods=['POST'])
def add_vector():
    """Add a vector to database"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400
            
        vector = data.get('vector')
        meta = data.get('metadata', {})
        
        if not vector:
            return jsonify({"error": "Vector is required"}), 400
            
        vector_id = str(uuid.uuid4())
        vectors[vector_id] = np.array(vector, dtype=np.float32)
        metadata[vector_id] = meta
        
        return jsonify({
            "id": vector_id,
            "message": "Vector added successfully"
        }), 201
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/vectors/batch', methods=['POST'])
def add_vectors_batch():
    """Add multiple vectors to database"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400
            
        vectors_list = data.get('vectors', [])
        metadata_list = data.get('metadata', [])
        
        if len(vectors_list) != len(metadata_list):
            return jsonify({"error": "Vectors and metadata count must match"}), 400
            
        ids = []
        for vector, meta in zip(vectors_list, metadata_list):
            vector_id = str(uuid.uuid4())
            vectors[vector_id] = np.array(vector, dtype=np.float32)
            metadata[vector_id] = meta
            ids.append(vector_id)
        
        return jsonify({
            "ids": ids,
            "message": f"Successfully added {len(ids)} vectors"
        }), 201
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/search', methods=['POST'])
def search_vectors():
    """Search for similar vectors"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400
            
        query_vector = data.get('vector')
        top_k = data.get('top_k', 5)
        filter_dict = data.get('filter', None)
        
        if not vectors:
            return jsonify({"results": [], "count": 0})
        
        # Simple similarity search
        results = []
        for vid, vec in vectors.items():
            # Apply filter if provided
            if filter_dict:
                meta = metadata.get(vid, {})
                if not all(meta.get(k) == v for k, v in filter_dict.items()):
                    continue
            
            # Calculate cosine similarity if query vector provided
            if query_vector is not None:
                query = np.array(query_vector, dtype=np.float32)
                similarity = cosine_similarity(query, vec)
                distance = 1.0 - similarity
            else:
                similarity = 1.0
                distance = 0.0
            
            results.append({
                "id": vid,
                "vector": vec.tolist(),
                "metadata": metadata.get(vid, {}),
                "distance": float(distance),
                "similarity": float(similarity)
            })
        
        # Sort by similarity (descending)
        results.sort(key=lambda x: x['similarity'], reverse=True)
        
        return jsonify({
            "results": results[:top_k],
            "count": min(len(results), top_k)
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/stats', methods=['GET'])
def get_stats():
    """Get database statistics"""
    try:
        type_counts = {}
        for meta in metadata.values():
            vec_type = meta.get("type", "unknown")
            type_counts[vec_type] = type_counts.get(vec_type, 0) + 1
        
        return jsonify({
            "total_vectors": len(vectors),
            "dimension": 384,
            "type_distribution": type_counts,
            "status": "running"
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

def cosine_similarity(a, b):
    """Calculate cosine similarity between two vectors"""
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    
    if norm_a == 0 or norm_b == 0:
        return 0.0
    
    return dot_product / (norm_a * norm_b)

if __name__ == '__main__':
    print("🚀 Starting Simple Endee OSS Server")
    print("📍 Available endpoints:")
    print("   - Health: GET /health")
    print("   - Add vector: POST /vectors")
    print("   - Search: POST /search")
    print("   - Stats: GET /stats")
    print()
    
    app.run(host='0.0.0.0', port=8080, debug=False)
