"""
🎯 Unified Goal Drift Detection Agent
Combines original functionality with all performance optimizations
Minimal file size with maximum features
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from endee_client import EndeeOSSClient, VectorResult
from sentence_transformers import SentenceTransformer
import numpy as np
import time
import threading
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass
from collections import deque
import uuid
from datetime import datetime
import json

@dataclass
class VectorResult:
    """Vector search result"""
    id: str
    vector: np.ndarray
    metadata: Dict[str, Any]
    distance: float
    similarity: float = 0.0

class UnifiedEndeeDB:
    """Endee OSS Docker client wrapper with performance optimizations"""
    
    def __init__(self, dimension: int = 384, data_dir: str = "./data", host: str = "localhost", port: int = 8080, auth_token: str = ""):
        self.client = EndeeOSSClient(host=host, port=port, auth_token=auth_token)
        self.embedding_cache = {}
        self.cache_max_size = 1000
        self.cache_access_order = deque(maxlen=self.cache_max_size)
        self.lock = threading.RLock()
        self.dimension = dimension
        
        # Wait for service to be ready
        max_retries = 30
        for i in range(max_retries):
            if self.client.health_check():
                print(f"✅ Endee OSS service is ready after {i+1} attempts")
                break
            if i == max_retries - 1:
                raise ConnectionError("Endee OSS service is not responding. Please ensure the Docker container is running.")
            time.sleep(1)
    
    def get_embedding_cached(self, text: str, model) -> np.ndarray:
        """Get cached embedding or create new one"""
        text_hash = hash(text)
        
        with self.lock:
            if text_hash in self.embedding_cache:
                # Move to end (most recently used)
                if text_hash in self.cache_access_order:
                    self.cache_access_order.remove(text_hash)
                self.cache_access_order.append(text_hash)
                return self.embedding_cache[text_hash].copy()
            
            # Generate new embedding
            embedding = model.encode(text)
            
            # Cache management
            if len(self.embedding_cache) >= self.cache_max_size and text_hash not in self.embedding_cache:
                oldest = self.cache_access_order.popleft()
                if oldest in self.embedding_cache:
                    del self.embedding_cache[oldest]
            
            self.embedding_cache[text_hash] = embedding.copy()
            if text_hash not in self.cache_access_order:
                self.cache_access_order.append(text_hash)
            
            return embedding
    
    def batch_cosine_similarity(self, goal_vector: np.ndarray, action_vectors: np.ndarray) -> np.ndarray:
        """Vectorized batch similarity calculation"""
        goal_norm = np.linalg.norm(goal_vector)
        action_norms = np.linalg.norm(action_vectors, axis=1)
        
        if goal_norm == 0 or np.any(action_norms == 0):
            return np.zeros(len(action_vectors))
        
        dot_products = np.dot(action_vectors, goal_vector)
        similarities = dot_products / (goal_norm * action_norms)
        
        return similarities
    
    def add_vector(self, vector: np.ndarray, metadata: Dict[str, Any]) -> str:
        """Add single vector"""
        return self.client.add_vector(vector, metadata)
    
    def add_vectors_batch(self, vectors: List[np.ndarray], metadata_list: List[Dict[str, Any]]) -> List[str]:
        """Add multiple vectors in batch"""
        return self.client.add_vectors_batch(vectors, metadata_list)
    
    def search(self, vector: np.ndarray = None, top_k: int = 5, filter: Optional[Dict] = None) -> List[VectorResult]:
        """Search vectors"""
        return self.client.search(vector, top_k, filter)

class UnifiedVectorStore:
    """Unified vector store with optimizations"""
    
    def __init__(self, data_dir: str = "./data", endee_host: str = "localhost", 
                 endee_port: int = 8080, endee_auth_token: str = ""):
        self.db = UnifiedEndeeDB(
            data_dir=data_dir,
            host=endee_host,
            port=endee_port,
            auth_token=endee_auth_token
        )
        self.operation_times = {'add': [], 'search': [], 'batch': []}
    
    def add_vector(self, vector: np.ndarray, metadata: Dict[str, Any]) -> str:
        """Add single vector"""
        start = time.time()
        result = self.db.add_vector(vector, metadata)
        self.operation_times['add'].append(time.time() - start)
        return result
    
    def add_vectors_batch(self, vectors: List[np.ndarray], metadata_list: List[Dict[str, Any]]) -> List[str]:
        """Add multiple vectors in batch"""
        start = time.time()
        results = self.db.add_vectors_batch(vectors, metadata_list)
        self.operation_times['batch'].append(time.time() - start)
        return results
    
    def search(self, vector: np.ndarray = None, top_k: int = 5, filter: Optional[Dict] = None) -> List[VectorResult]:
        """Search with performance tracking"""
        start = time.time()
        results = self.db.search(vector, top_k, filter)
        self.operation_times['search'].append(time.time() - start)
        return results
    
    def get_all_goals(self):
        """Get all goals"""
        results = self.search(filter={"type": "goal"}, top_k=1000)
        return [{'id': r.id, 'text': r.metadata.get('content', ''), 'metadata': r.metadata} for r in results]
    
    def get_all_actions(self):
        """Get all actions"""
        results = self.search(filter={"type": "action"}, top_k=1000)
        return [{'id': r.id, 'text': r.metadata.get('content', ''), 'metadata': r.metadata} for r in results]
    
    def get_stats(self):
        """Get statistics"""
        stats = self.db.get_stats()
        stats['performance'] = {
            'avg_add_time': np.mean(self.operation_times['add']) if self.operation_times['add'] else 0,
            'avg_search_time': np.mean(self.operation_times['search']) if self.operation_times['search'] else 0,
            'cache_size': len(self.db.embedding_cache)
        }
        return stats

class UnifiedGoalManager:
    """Unified goal manager with optimizations"""
    
    def __init__(self, vector_store):
        self.store = vector_store
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
    
    def set_goal(self, goal_text, priority="medium", category="general"):
        """Set a goal"""
        embedding = self.store.db.get_embedding_cached(goal_text, self.model)
        return self.store.add_vector(embedding, {
            "type": "goal",
            "content": goal_text,
            "priority": priority,
            "category": category,
            "timestamp": str(time.time())
        })
    
    def set_goals_batch(self, goals_data):
        """Set multiple goals"""
        texts = [goal['text'] for goal in goals_data]
        embeddings = []
        for text in texts:
            embedding = self.store.db.get_embedding_cached(text, self.model)
            embeddings.append(embedding)
        
        metadata_list = []
        for i, goal in enumerate(goals_data):
            metadata_list.append({
                "type": "goal",
                "content": goal['text'],
                "priority": goal.get('priority', 'medium'),
                "category": goal.get('category', 'general'),
                "timestamp": str(time.time())
            })
        
        return self.store.add_vectors_batch(embeddings, metadata_list)

class UnifiedActionLogger:
    """Unified action logger with optimizations"""
    
    def __init__(self, vector_store):
        self.store = vector_store
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.action_stream = deque(maxlen=1000)
    
    def log_action(self, action_text, category="general", priority="medium"):
        """Log an action"""
        embedding = self.store.db.get_embedding_cached(action_text, self.model)
        metadata = {
            "type": "action",
            "content": action_text,
            "category": category,
            "priority": priority,
            "timestamp": str(time.time())
        }
        
        action_id = self.store.add_vector(embedding, metadata)
        
        # Add to stream
        self.action_stream.append({
            'id': action_id,
            'text': action_text,
            'metadata': metadata,
            'timestamp': time.time()
        })
        
        return action_id
    
    def log_actions_batch(self, actions_data):
        """Log multiple actions"""
        texts = [action['text'] for action in actions_data]
        embeddings = []
        for text in texts:
            embedding = self.store.db.get_embedding_cached(text, self.model)
            embeddings.append(embedding)
        
        metadata_list = []
        for i, action in enumerate(actions_data):
            metadata_list.append({
                "type": "action",
                "content": action['text'],
                "category": action.get('category', 'general'),
                "priority": action.get('priority', 'medium'),
                "timestamp": str(time.time())
            })
        
        action_ids = self.store.add_vectors_batch(embeddings, metadata_list)
        
        # Add to stream
        for i, (action, action_id) in enumerate(zip(actions_data, action_ids)):
            self.action_stream.append({
                'id': action_id,
                'text': action['text'],
                'metadata': metadata_list[i],
                'timestamp': time.time()
            })
        
        return action_ids

class UnifiedDriftDetector:
    """Unified drift detector with optimizations"""
    
    def __init__(self, vector_store, threshold=0.55):
        self.store = vector_store
        self.threshold = threshold
        self.running_similarity = 0.0
        self.similarity_count = 0
        self.similarity_sum = 0.0
        self.similarity_history = deque(maxlen=100)
        self.lock = threading.RLock()
    
    def update_drift_score_incremental(self, new_action_embedding, goal_embedding):
        """Update drift score incrementally"""
        with self.lock:
            similarity = self._cosine_similarity(goal_embedding, new_action_embedding)
            
            self.similarity_sum += similarity
            self.similarity_count += 1
            self.running_similarity = self.similarity_sum / self.similarity_count
            
            self.similarity_history.append(similarity)
            
            return self.running_similarity
    
    def detect_drift(self):
        """Detect drift with comprehensive analysis"""
        with self.lock:
            goals = self.store.search(filter={"type": "goal"}, top_k=10)
            actions = self.store.search(filter={"type": "action"}, top_k=10)
            
            if not goals or not actions:
                return False, None, {}
            
            goal_vec = goals[0].vector
            similarities = []
            
            for action in actions:
                sim = self._cosine_similarity(goal_vec, action.vector)
                similarities.append(sim)
            
            avg_similarity = sum(similarities) / len(similarities)
            is_drift = avg_similarity < self.threshold
            
            # Advanced metrics
            metrics = {
                'current_similarity': avg_similarity,
                'running_average': self.running_similarity,
                'trend': self._get_trend(),
                'confidence': self._calculate_confidence(),
                'prediction': self._predict_future_drift()
            }
            
            return is_drift, avg_similarity, metrics
    
    def _cosine_similarity(self, a, b):
        """Calculate cosine similarity"""
        dot_product = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        return dot_product / (norm_a * norm_b)
    
    def _get_trend(self):
        """Get trend description"""
        if len(self.similarity_history) < 3:
            return "stable"
        
        recent = list(self.similarity_history)[-5:]
        if len(recent) < 2:
            return "stable"
        
        slope = (recent[-1] - recent[0]) / len(recent)
        
        if abs(slope) < 0.01:
            return "stable"
        elif slope > 0:
            return "improving"
        else:
            return "declining"
    
    def _calculate_confidence(self):
        """Calculate confidence score"""
        if self.similarity_count < 10:
            return 0.5
        
        data_confidence = min(1.0, self.similarity_count / 50.0)
        
        if len(self.similarity_history) > 1:
            variance = np.var(list(self.similarity_history))
            variance_confidence = max(0.0, 1.0 - variance)
        else:
            variance_confidence = 0.5
        
        return (data_confidence + variance_confidence) / 2.0
    
    def _predict_future_drift(self):
        """Predict future drift"""
        if len(self.similarity_history) < 5:
            return {"probability": 0.0, "confidence": 0.0}
        
        recent = list(self.similarity_history)[-10:]
        if len(recent) < 2:
            return {"probability": 0.0, "confidence": 0.0}
        
        # Simple linear prediction
        slope = (recent[-1] - recent[0]) / len(recent)
        future_similarity = recent[-1] + slope * 5  # 5 steps ahead
        
        drift_probability = max(0.0, (self.threshold - future_similarity) / self.threshold)
        confidence = min(1.0, len(recent) / 20.0)
        
        return {"probability": drift_probability, "confidence": confidence}

class UnifiedGoalDriftAgent:
    """Unified Goal Drift Detection Agent - All features in one minimal package"""
    
    def __init__(self, data_dir="./data", drift_threshold=0.55, 
                 endee_host="localhost", endee_port=8080, endee_auth_token=""):
        """Initialize the unified agent"""
        print("🚀 Initializing Unified Goal Drift Detection Agent...")
        
        self.store = UnifiedVectorStore(
            data_dir=data_dir,
            endee_host=endee_host,
            endee_port=endee_port,
            endee_auth_token=endee_auth_token
        )
        self.goal_manager = UnifiedGoalManager(self.store)
        self.action_logger = UnifiedActionLogger(self.store)
        self.drift_detector = UnifiedDriftDetector(self.store, drift_threshold)
        
        # Initialize sentence transformer with error handling
        try:
            import torch
            # Set device to CPU to avoid CUDA issues in Docker
            device = 'cpu'
            if torch.cuda.is_available():
                device = 'cuda'
            
            self.model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
        except Exception as e:
            print(f"Warning: Failed to initialize SentenceTransformer with device: {e}")
            print("Falling back to CPU...")
            self.model = SentenceTransformer("all-MiniLM-L6-v2")
        
        self.start_time = time.time()
        
        print("✅ Unified Agent initialized successfully!")
    
    def set_goal(self, goal_text, priority="medium", category="general"):
        """Set a goal"""
        return self.goal_manager.set_goal(goal_text, priority, category)
    
    def log_action(self, action_text, category="general", priority="medium"):
        """Log an action"""
        return self.action_logger.log_action(action_text, category, priority)
    
    def detect_drift(self):
        """Detect drift with comprehensive analysis"""
        return self.drift_detector.detect_drift()
    
    def batch_set_goals(self, goals_data):
        """Set multiple goals"""
        return self.goal_manager.set_goals_batch(goals_data)
    
    def batch_log_actions(self, actions_data):
        """Log multiple actions"""
        return self.action_logger.log_actions_batch(actions_data)
    
    def get_comprehensive_stats(self):
        """Get comprehensive statistics"""
        stats = self.store.get_stats()
        
        # Add agent-specific stats
        stats['agent'] = {
            'runtime': time.time() - self.start_time,
            'goals_count': len(self.store.get_all_goals()),
            'actions_count': len(self.store.get_all_actions()),
            'drift_detector': {
                'similarity_count': self.drift_detector.similarity_count,
                'running_similarity': self.drift_detector.running_similarity,
                'history_size': len(self.drift_detector.similarity_history)
            }
        }
        
        return stats
    
    def run_demo(self):
        """Run a complete demonstration"""
        print("\n🎯 UNIFIED GOAL DRIFT DETECTION DEMO")
        print("=" * 50)
        
        # Set goal
        print("🎯 Setting goal: Master machine learning")
        goal_id = self.set_goal("Master machine learning", "high", "career")
        
        # Log actions
        print("\n📝 Logging actions...")
        actions = [
            "Studied neural networks and deep learning",
            "Built ML project portfolio",
            "Attended AI conference",
            "Watched random TV shows",
            "Played video games"
        ]
        
        for action in actions:
            self.log_action(action, "learning" if "ML" in action else "entertainment")
        
        # Detect drift
        print("\n🔍 Detecting drift...")
        is_drift, similarity, metrics = self.detect_drift()
        
        if is_drift:
            print(f"⚠️ DRIFT DETECTED! Similarity: {similarity:.3f}")
        else:
            print(f"✅ NO DRIFT. Similarity: {similarity:.3f}")
        
        # Show metrics
        print(f"\n📊 Metrics:")
        print(f"   Trend: {metrics.get('trend', 'unknown')}")
        print(f"   Confidence: {metrics.get('confidence', 0):.2f}")
        prediction = metrics.get('prediction', {})
        print(f"   Future drift risk: {prediction.get('probability', 0):.2f}")
        
        # Show stats
        stats = self.get_comprehensive_stats()
        print(f"\n💾 Statistics:")
        print(f"   Goals: {stats['agent']['goals_count']}")
        print(f"   Actions: {stats['agent']['actions_count']}")
        print(f"   Cache size: {stats['performance']['cache_size']}")
        print(f"   Avg search time: {stats['performance']['avg_search_time']*1000:.2f}ms")
        
        return {
            'drift_detected': is_drift,
            'similarity': similarity,
            'metrics': metrics,
            'stats': stats
        }

def main():
    """Main function - run the unified agent"""
    print("🎯 UNIFIED GOAL DRIFT DETECTION AGENT")
    print("All features in one minimal package")
    print("=" * 50)
    
    # Initialize agent
    agent = UnifiedGoalDriftAgent()
    
    # Run demo
    results = agent.run_demo()
    
    print(f"\n🎉 Demo completed successfully!")
    print(f"   Drift detected: {results['drift_detected']}")
    print(f"   Similarity score: {results['similarity']:.3f}")
    print(f"   Total runtime: {results['stats']['agent']['runtime']:.2f}s")

if __name__ == "__main__":
    main()
