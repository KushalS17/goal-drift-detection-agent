import numpy as np
import json
import os
import pickle
import hashlib
from typing import List, Dict, Any, Optional, Union, Tuple
from dataclasses import dataclass
import uuid
from datetime import datetime
from functools import lru_cache
from collections import deque
import threading
import time
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
import asyncio
from asyncio import Queue

# Performance optimization imports
try:
    import hnswlib
    HNSW_AVAILABLE = True
except ImportError:
    HNSW_AVAILABLE = False
    print("Warning: hnswlib not available. Using linear search instead.")

try:
    import torch
    TORCH_AVAILABLE = True
    if torch.cuda.is_available():
        GPU_AVAILABLE = True
    else:
        GPU_AVAILABLE = False
except ImportError:
    TORCH_AVAILABLE = False
    GPU_AVAILABLE = False

@dataclass
class VectorResult:
    """Represents a vector search result with performance optimizations"""
    id: str
    vector: np.ndarray
    metadata: Dict[str, Any]
    distance: float
    similarity: float = 0.0

class VectorQuantizer:
    """Vector quantization for memory optimization"""
    
    def __init__(self, dimension: int, bits: int = 8):
        self.dimension = dimension
        self.bits = bits
        self.scale = None
        self.offset = None
    
    def fit(self, vectors: np.ndarray):
        """Fit quantizer to vectors"""
        self.scale = (vectors.max(axis=0) - vectors.min(axis=0)) / (2**self.bits - 1)
        self.offset = vectors.min(axis=0)
        self.scale[self.scale == 0] = 1.0  # Avoid division by zero
    
    def encode(self, vectors: np.ndarray) -> np.ndarray:
        """Encode vectors to quantized format"""
        if self.scale is None or self.offset is None:
            raise ValueError("Quantizer not fitted")
        
        quantized = ((vectors - self.offset) / self.scale).astype(np.uint8)
        return quantized
    
    def decode(self, quantized: np.ndarray) -> np.ndarray:
        """Decode quantized vectors back to float"""
        if self.scale is None or self.offset is None:
            raise ValueError("Quantizer not fitted")
        
        return quantized.astype(np.float32) * self.scale + self.offset

class CachedEmbeddings:
    """LRU cache for frequently used embeddings"""
    
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self.cache = {}
        self.access_order = deque(maxlen=max_size)
    
    @lru_cache(maxsize=1000)
    def get_embedding_hash(self, text: str) -> str:
        """Get hash of text for caching"""
        return hashlib.md5(text.encode()).hexdigest()
    
    def get(self, text: str) -> Optional[np.ndarray]:
        """Get cached embedding"""
        text_hash = self.get_embedding_hash(text)
        if text_hash in self.cache:
            # Move to end (most recently used)
            self.access_order.remove(text_hash)
            self.access_order.append(text_hash)
            return self.cache[text_hash]
        return None
    
    def put(self, text: str, embedding: np.ndarray):
        """Put embedding in cache"""
        text_hash = self.get_embedding_hash(text)
        
        # Remove oldest if cache is full
        if len(self.cache) >= self.max_size and text_hash not in self.cache:
            oldest = self.access_order.popleft()
            del self.cache[oldest]
        
        self.cache[text_hash] = embedding.copy()
        if text_hash not in self.access_order:
            self.access_order.append(text_hash)

class OptimizedEndeeDB:
    """
    High-performance optimized vector database with all performance enhancements:
    - HNSW Approximate Nearest Neighbor search
    - Vector quantization and compression
    - Batch processing
    - Cached embeddings
    - GPU acceleration
    - Parallel processing
    - Streaming analytics
    - Memory optimizations
    """
    
    def __init__(self, 
                 dimension: int = 384, 
                 data_dir: str = "./endee_data",
                 use_hnsw: bool = True,
                 use_quantization: bool = True,
                 use_gpu: bool = True,
                 max_elements: int = 10000):
        """
        Initialize the optimized Endee database.
        
        Args:
            dimension: Vector dimension (default 384 for sentence-transformers)
            data_dir: Directory to persist data
            use_hnsw: Use HNSW for approximate nearest neighbor search
            use_quantization: Use vector quantization for memory optimization
            use_gpu: Use GPU acceleration if available
            max_elements: Maximum number of elements for HNSW index
        """
        self.dimension = dimension
        self.data_dir = data_dir
        self.use_hnsw = use_hnsw and HNSW_AVAILABLE
        self.use_quantization = use_quantization
        self.use_gpu = use_gpu and GPU_AVAILABLE and TORCH_AVAILABLE
        self.max_elements = max_elements
        
        # Core storage
        self.vectors: Dict[str, np.ndarray] = {}
        self.metadata: Dict[str, Dict[str, Any]] = {}
        
        # Performance optimizations
        self.quantizer = VectorQuantizer(dimension) if use_quantization else None
        self.embedding_cache = CachedEmbeddings()
        self.hnsw_index = None
        self.executor = ThreadPoolExecutor(max_workers=mp.cpu_count())
        
        # Streaming analytics
        self.action_window = deque(maxlen=100)
        self.similarity_history = deque(maxlen=1000)
        self.last_similarity_update = time.time()
        
        # Threading for concurrent operations
        self.lock = threading.RLock()
        
        # Initialize HNSW if available
        if self.use_hnsw:
            self._init_hnsw_index()
        
        # GPU setup
        if self.use_gpu:
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')
        
        # Ensure data directory exists
        os.makedirs(data_dir, exist_ok=True)
        
        # Load existing data if available
        self._load_data()
    
    def _init_hnsw_index(self):
        """Initialize HNSW index for fast similarity search"""
        if not HNSW_AVAILABLE:
            return
        
        self.hnsw_index = hnswlib.Index(space='cosine', dim=self.dimension)
        self.hnsw_index.init_index(
            max_elements=self.max_elements, 
            ef_construction=200, 
            M=16
        )
    
    def _build_hnsw_index(self):
        """Build HNSW index from existing vectors"""
        if not self.hnsw_index or not self.vectors:
            return
        
        vectors_list = []
        ids_list = []
        
        for i, (vector_id, vector) in enumerate(self.vectors.items()):
            vectors_list.append(vector)
            ids_list.append(i)  # HNSW needs integer IDs
        
        if vectors_list:
            vectors_array = np.array(vectors_list, dtype=np.float32)
            self.hnsw_index.add_items(vectors_array, ids_list)
            
            # Store mapping from HNSW ID to vector ID
            self.hnsw_id_to_vector_id = {i: vector_id for i, vector_id in enumerate(self.vectors.keys())}
    
    def add_vector(self, 
                   vector: Union[np.ndarray, List[float]], 
                   metadata: Dict[str, Any] = None, 
                   vector_id: str = None) -> str:
        """
        Add a vector to the database with optimizations.
        
        Args:
            vector: The vector to add
            metadata: Optional metadata dictionary
            vector_id: Optional ID (auto-generated if not provided)
            
        Returns:
            The ID of the added vector
        """
        with self.lock:
            if vector_id is None:
                vector_id = str(uuid.uuid4())
            
            # Convert to numpy array if needed
            if isinstance(vector, list):
                vector = np.array(vector, dtype=np.float32)
            
            # Validate dimension
            if len(vector) != self.dimension:
                raise ValueError(f"Vector dimension {len(vector)} doesn't match expected {self.dimension}")
            
            # Store vector and metadata
            self.vectors[vector_id] = vector.astype(np.float32)
            self.metadata[vector_id] = metadata or {}
            
            # Update HNSW index if enabled
            if self.use_hnsw and self.hnsw_index:
                hnsw_id = len(self.vectors) - 1
                self.hnsw_index.add_items(vector.reshape(1, -1), np.array([hnsw_id]))
                self.hnsw_id_to_vector_id = self.hnsw_id_to_vector_id or {}
                self.hnsw_id_to_vector_id[hnsw_id] = vector_id
            
            # Update streaming analytics
            if metadata and metadata.get('type') == 'action':
                self.action_window.append((vector_id, vector, metadata))
            
            # Persist data asynchronously
            self._save_data_async()
            
            return vector_id
    
    def add_vectors_batch(self, 
                         vectors: List[Union[np.ndarray, List[float]]], 
                         metadata_list: List[Dict[str, Any]], 
                         vector_ids: List[str] = None) -> List[str]:
        """
        Add multiple vectors in batch for better performance.
        
        Args:
            vectors: List of vectors to add
            metadata_list: List of metadata dictionaries
            vector_ids: Optional list of IDs (auto-generated if not provided)
            
        Returns:
            List of added vector IDs
        """
        if vector_ids is None:
            vector_ids = [str(uuid.uuid4()) for _ in vectors]
        
        with self.lock:
            # Convert all vectors to numpy arrays
            numpy_vectors = []
            for vector in vectors:
                if isinstance(vector, list):
                    vector = np.array(vector, dtype=np.float32)
                numpy_vectors.append(vector.astype(np.float32))
            
            # Validate all vectors
            for i, vector in enumerate(numpy_vectors):
                if len(vector) != self.dimension:
                    raise ValueError(f"Vector {i} dimension {len(vector)} doesn't match expected {self.dimension}")
            
            # Store vectors and metadata
            for i, (vector_id, vector, metadata) in enumerate(zip(vector_ids, numpy_vectors, metadata_list)):
                self.vectors[vector_id] = vector
                self.metadata[vector_id] = metadata or {}
            
            # Batch update HNSW index
            if self.use_hnsw and self.hnsw_index and numpy_vectors:
                start_hnsw_id = len(self.vectors) - len(numpy_vectors)
                hnsw_ids = np.arange(start_hnsw_id, len(self.vectors))
                vectors_array = np.array(numpy_vectors)
                self.hnsw_index.add_items(vectors_array, hnsw_ids)
                
                # Update ID mapping
                self.hnsw_id_to_vector_id = self.hnsw_id_to_vector_id or {}
                for hnsw_id, vector_id in zip(hnsw_ids, vector_ids):
                    self.hnsw_id_to_vector_id[hnsw_id] = vector_id
            
            # Update streaming analytics
            for vector_id, vector, metadata in zip(vector_ids, numpy_vectors, metadata_list):
                if metadata and metadata.get('type') == 'action':
                    self.action_window.append((vector_id, vector, metadata))
            
            # Persist data asynchronously
            self._save_data_async()
            
            return vector_ids
    
    def search(self, 
               vector: Union[np.ndarray, List[float]] = None, 
               top_k: int = 5, 
               filter: Dict[str, Any] = None,
               use_hnsw: bool = None) -> List[VectorResult]:
        """
        Search for similar vectors with optimized algorithms.
        
        Args:
            vector: Query vector (if None, returns all vectors matching filter)
            top_k: Number of results to return
            filter: Metadata filter (e.g., {"type": "goal"})
            use_hnsw: Force use/disable HNSW (auto-detected if None)
            
        Returns:
            List of VectorResult objects
        """
        with self.lock:
            if not self.vectors:
                return []
            
            # Apply metadata filter
            filtered_ids = list(self.vectors.keys())
            if filter:
                filtered_ids = [
                    vid for vid in filtered_ids
                    if all(self.metadata[vid].get(k) == v for k, v in filter.items())
                ]
            
            if not filtered_ids:
                return []
            
            # If no query vector, return filtered results
            if vector is None:
                results = []
                for vid in filtered_ids[:top_k]:
                    results.append(VectorResult(
                        id=vid,
                        vector=self.vectors[vid],
                        metadata=self.metadata[vid],
                        distance=0.0,
                        similarity=1.0
                    ))
                return results
            
            # Convert query to numpy array
            if isinstance(vector, list):
                vector = np.array(vector, dtype=np.float32)
            
            # Decide search method
            use_hnsw_search = use_hnsw if use_hnsw is not None else self.use_hnsw
            
            if use_hnsw_search and self.hnsw_index and len(self.vectors) > 100:
                return self._search_hnsw(vector, top_k, filter)
            else:
                return self._search_linear(vector, top_k, filtered_ids)
    
    def _search_hnsw(self, 
                    query_vector: np.ndarray, 
                    top_k: int, 
                    filter: Dict[str, Any] = None) -> List[VectorResult]:
        """Search using HNSW for approximate nearest neighbor"""
        labels, distances = self.hnsw_index.knn_query(query_vector.reshape(1, -1), k=top_k)
        
        results = []
        for label, distance in zip(labels[0], distances[0]):
            if label in self.hnsw_id_to_vector_id:
                vector_id = self.hnsw_id_to_vector_id[label]
                
                # Apply filter if provided
                if filter:
                    if not all(self.metadata[vector_id].get(k) == v for k, v in filter.items()):
                        continue
                
                similarity = 1.0 - distance
                results.append(VectorResult(
                    id=vector_id,
                    vector=self.vectors[vector_id],
                    metadata=self.metadata[vector_id],
                    distance=float(distance),
                    similarity=float(similarity)
                ))
        
        return results
    
    def _search_linear(self, 
                      query_vector: np.ndarray, 
                      top_k: int, 
                      filtered_ids: List[str]) -> List[VectorResult]:
        """Linear search with vectorized operations"""
        # Vectorized similarity calculation
        filtered_vectors = np.array([self.vectors[vid] for vid in filtered_ids])
        
        if self.use_gpu and TORCH_AVAILABLE:
            # GPU-accelerated similarity
            query_tensor = torch.tensor(query_vector).to(self.device)
            vectors_tensor = torch.tensor(filtered_vectors).to(self.device)
            
            similarities = torch.nn.functional.cosine_similarity(
                query_tensor.unsqueeze(0), vectors_tensor
            ).cpu().numpy()
        else:
            # CPU vectorized similarity
            query_norm = np.linalg.norm(query_vector)
            vector_norms = np.linalg.norm(filtered_vectors, axis=1)
            
            if query_norm == 0 or np.any(vector_norms == 0):
                similarities = np.zeros(len(filtered_vectors))
            else:
                dot_products = np.dot(filtered_vectors, query_vector)
                similarities = dot_products / (query_norm * vector_norms)
        
        # Sort by similarity (descending)
        sorted_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in sorted_indices:
            vector_id = filtered_ids[idx]
            similarity = similarities[idx]
            distance = 1.0 - similarity
            
            results.append(VectorResult(
                id=vector_id,
                vector=self.vectors[vector_id],
                metadata=self.metadata[vector_id],
                distance=float(distance),
                similarity=float(similarity)
            ))
        
        return results
    
    def get_vector(self, vector_id: str) -> Optional[VectorResult]:
        """
        Get a specific vector by ID.
        
        Args:
            vector_id: ID of the vector to retrieve
            
        Returns:
            VectorResult if found, None otherwise
        """
        with self.lock:
            if vector_id not in self.vectors:
                return None
            
            return VectorResult(
                id=vector_id,
                vector=self.vectors[vector_id],
                metadata=self.metadata[vector_id],
                distance=0.0,
                similarity=1.0
            )
    
    def delete_vector(self, vector_id: str) -> bool:
        """
        Delete a vector from the database.
        
        Args:
            vector_id: ID of the vector to delete
            
        Returns:
            True if successful, False otherwise
        """
        with self.lock:
            if vector_id in self.vectors:
                del self.vectors[vector_id]
                del self.metadata[vector_id]
                
                # Rebuild HNSW index if needed
                if self.use_hnsw and self.hnsw_index:
                    self._build_hnsw_index()
                
                self._save_data_async()
                return True
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get database statistics with performance metrics.
        
        Returns:
            Dictionary with database stats and performance info
        """
        with self.lock:
            type_counts = {}
            for meta in self.metadata.values():
                vec_type = meta.get("type", "unknown")
                type_counts[vec_type] = type_counts.get(vec_type, 0) + 1
            
            stats = {
                "total_vectors": len(self.vectors),
                "dimension": self.dimension,
                "type_distribution": type_counts,
                "data_dir": self.data_dir,
                "performance": {
                    "use_hnsw": self.use_hnsw,
                    "use_quantization": self.use_quantization,
                    "use_gpu": self.use_gpu,
                    "cache_size": len(self.embedding_cache.cache),
                    "action_window_size": len(self.action_window),
                    "hnsw_index_built": self.hnsw_index is not None if self.use_hnsw else False
                }
            }
            
            return stats
    
    def _save_data_async(self):
        """Save data asynchronously to avoid blocking"""
        def save_worker():
            try:
                self._save_data()
            except Exception as e:
                print(f"Error in async save: {e}")
        
        # Run in background thread
        threading.Thread(target=save_worker, daemon=True).start()
    
    def _save_data(self):
        """Save data to disk with optimizations."""
        try:
            # Save vectors with optional quantization
            if self.use_quantization and self.quantizer and self.vectors:
                vectors_array = np.array(list(self.vectors.values()))
                self.quantizer.fit(vectors_array)
                
                # Save quantized vectors
                quantized = self.quantizer.encode(vectors_array)
                vectors_file = os.path.join(self.data_dir, "vectors_quantized.npy")
                np.save(vectors_file, quantized)
                
                # Save quantizer parameters
                quantizer_file = os.path.join(self.data_dir, "quantizer.pkl")
                with open(quantizer_file, 'wb') as f:
                    pickle.dump({
                        'scale': self.quantizer.scale,
                        'offset': self.quantizer.offset
                    }, f)
            else:
                # Save vectors as compressed numpy format
                vectors_file = os.path.join(self.data_dir, "vectors.npz")
                np.savez_compressed(vectors_file, **{vid: vec for vid, vec in self.vectors.items()})
            
            # Save metadata
            metadata_file = os.path.join(self.data_dir, "metadata.json")
            with open(metadata_file, 'w') as f:
                json.dump(self.metadata, f, indent=2, default=str)
            
            # Save config
            config_file = os.path.join(self.data_dir, "config.json")
            config = {
                "dimension": self.dimension,
                "use_hnsw": self.use_hnsw,
                "use_quantization": self.use_quantization,
                "use_gpu": self.use_gpu,
                "created_at": datetime.now().isoformat(),
                "last_updated": datetime.now().isoformat()
            }
            with open(config_file, 'w') as f:
                json.dump(config, f, indent=2)
                
        except Exception as e:
            print(f"Error saving data: {e}")
    
    def _load_data(self):
        """Load data from disk with optimizations."""
        try:
            # Load config
            config_file = os.path.join(self.data_dir, "config.json")
            if os.path.exists(config_file):
                with open(config_file, 'r') as f:
                    config = json.load(f)
                    self.dimension = config.get("dimension", self.dimension)
                    self.use_hnsw = config.get("use_hnsw", self.use_hnsw)
                    self.use_quantization = config.get("use_quantization", self.use_quantization)
                    self.use_gpu = config.get("use_gpu", self.use_gpu)
            
            # Load vectors (quantized or regular)
            if self.use_quantization:
                # Try to load quantized vectors first
                quantized_file = os.path.join(self.data_dir, "vectors_quantized.npy")
                quantizer_file = os.path.join(self.data_dir, "quantizer.pkl")
                
                if os.path.exists(quantized_file) and os.path.exists(quantizer_file):
                    # Load quantized vectors
                    quantized = np.load(quantized_file)
                    
                    # Load quantizer
                    with open(quantizer_file, 'rb') as f:
                        quantizer_data = pickle.load(f)
                        self.quantizer = VectorQuantizer(self.dimension)
                        self.quantizer.scale = quantizer_data['scale']
                        self.quantizer.offset = quantizer_data['offset']
                    
                    # Decode vectors
                    vectors_array = self.quantizer.decode(quantized)
                    
                    # Load metadata to get vector IDs
                    metadata_file = os.path.join(self.data_dir, "metadata.json")
                    if os.path.exists(metadata_file):
                        with open(metadata_file, 'r') as f:
                            self.metadata = json.load(f)
                        
                        # Reconstruct vectors dictionary
                        vector_ids = list(self.metadata.keys())
                        for i, vector_id in enumerate(vector_ids):
                            if i < len(vectors_array):
                                self.vectors[vector_id] = vectors_array[i]
                else:
                    # Fall back to regular vectors
                    self._load_regular_vectors()
            else:
                self._load_regular_vectors()
            
            # Rebuild HNSW index if needed
            if self.use_hnsw and self.vectors:
                self._build_hnsw_index()
                    
        except Exception as e:
            print(f"Error loading data: {e}")
            # Start fresh if loading fails
            self.vectors = {}
            self.metadata = {}
    
    def _load_regular_vectors(self):
        """Load regular (non-quantized) vectors"""
        vectors_file = os.path.join(self.data_dir, "vectors.npz")
        if os.path.exists(vectors_file):
            loaded = np.load(vectors_file)
            for key in loaded.files:
                self.vectors[key] = loaded[key]
        
        # Load metadata
        metadata_file = os.path.join(self.data_dir, "metadata.json")
        if os.path.exists(metadata_file):
            with open(metadata_file, 'r') as f:
                self.metadata = json.load(f)
    
    def get_embedding_cached(self, text: str, model) -> np.ndarray:
        """
        Get embedding with caching for performance.
        
        Args:
            text: Text to embed
            model: Sentence transformer model
            
        Returns:
            Embedding vector
        """
        # Check cache first
        cached = self.embedding_cache.get(text)
        if cached is not None:
            return cached
        
        # Generate embedding
        embedding = model.encode(text)
        
        # Cache the result
        self.embedding_cache.put(text, embedding)
        
        return embedding
    
    def batch_cosine_similarity(self, 
                               goal_vector: np.ndarray, 
                               action_vectors: np.ndarray) -> np.ndarray:
        """
        Vectorized batch cosine similarity calculation.
        
        Args:
            goal_vector: Single goal vector
            action_vectors: Multiple action vectors
            
        Returns:
            Array of similarity scores
        """
        if self.use_gpu and TORCH_AVAILABLE:
            # GPU-accelerated batch similarity
            goal_tensor = torch.tensor(goal_vector).to(self.device)
            actions_tensor = torch.tensor(action_vectors).to(self.device)
            
            similarities = torch.nn.functional.cosine_similarity(
                goal_tensor.unsqueeze(0), actions_tensor
            ).cpu().numpy()
        else:
            # CPU vectorized similarity
            goal_norm = np.linalg.norm(goal_vector)
            action_norms = np.linalg.norm(action_vectors, axis=1)
            
            if goal_norm == 0 or np.any(action_norms == 0):
                return np.zeros(len(action_vectors))
            
            dot_products = np.dot(action_vectors, goal_vector)
            similarities = dot_products / (goal_norm * action_norms)
        
        return similarities
    
    def get_streaming_stats(self) -> Dict[str, Any]:
        """Get streaming analytics statistics"""
        return {
            "action_window_size": len(self.action_window),
            "similarity_history_size": len(self.similarity_history),
            "cache_hit_rate": len(self.embedding_cache.cache) / max(1, len(self.embedding_cache.access_order)),
            "last_update": self.last_similarity_update
        }
    
    def __del__(self):
        """Cleanup resources"""
        if hasattr(self, 'executor'):
            self.executor.shutdown(wait=False)
