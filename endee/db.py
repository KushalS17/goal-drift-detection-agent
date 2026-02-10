import numpy as np
import json
import os
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass
import uuid
from datetime import datetime

@dataclass
class VectorResult:
    """Represents a vector search result"""
    id: str
    vector: np.ndarray
    metadata: Dict[str, Any]
    distance: float

class EndeeDB:
    """
    High-performance vector database for goal drift detection.
    Provides in-memory vector storage with similarity search capabilities.
    """
    
    def __init__(self, dimension: int = 384, data_dir: str = "./endee_data"):
        """
        Initialize the Endee database.
        
        Args:
            dimension: Vector dimension (default 384 for sentence-transformers)
            data_dir: Directory to persist data
        """
        self.dimension = dimension
        self.data_dir = data_dir
        self.vectors: Dict[str, np.ndarray] = {}
        self.metadata: Dict[str, Dict[str, Any]] = {}
        
        # Ensure data directory exists
        os.makedirs(data_dir, exist_ok=True)
        
        # Load existing data if available
        self._load_data()
    
    def add_vector(self, vector: Union[np.ndarray, List[float]], metadata: Dict[str, Any] = None, vector_id: str = None) -> str:
        """
        Add a vector to the database.
        
        Args:
            vector: The vector to add (numpy array or list)
            metadata: Optional metadata dictionary
            vector_id: Optional ID (auto-generated if not provided)
            
        Returns:
            The ID of the added vector
        """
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
        
        # Persist data
        self._save_data()
        
        return vector_id
    
    def search(self, vector: Union[np.ndarray, List[float]] = None, top_k: int = 5, filter: Dict[str, Any] = None) -> List[VectorResult]:
        """
        Search for similar vectors.
        
        Args:
            vector: Query vector (if None, returns all vectors)
            top_k: Number of results to return
            filter: Metadata filter (e.g., {"type": "goal"})
            
        Returns:
            List of VectorResult objects
        """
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
                    distance=0.0
                ))
            return results
        
        # Convert query to numpy array
        if isinstance(vector, list):
            vector = np.array(vector, dtype=np.float32)
        
        # Calculate similarities
        similarities = []
        for vid in filtered_ids:
            stored_vector = self.vectors[vid]
            similarity = self._cosine_similarity(vector, stored_vector)
            distance = 1.0 - similarity  # Convert to distance
            
            similarities.append((vid, distance, stored_vector, self.metadata[vid]))
        
        # Sort by distance (ascending)
        similarities.sort(key=lambda x: x[1])
        
        # Return top_k results
        results = []
        for vid, distance, vec, meta in similarities[:top_k]:
            results.append(VectorResult(
                id=vid,
                vector=vec,
                metadata=meta,
                distance=distance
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
        if vector_id not in self.vectors:
            return None
        
        return VectorResult(
            id=vector_id,
            vector=self.vectors[vector_id],
            metadata=self.metadata[vector_id],
            distance=0.0
        )
    
    def delete_vector(self, vector_id: str) -> bool:
        """
        Delete a vector from the database.
        
        Args:
            vector_id: ID of the vector to delete
            
        Returns:
            True if successful, False otherwise
        """
        if vector_id in self.vectors:
            del self.vectors[vector_id]
            del self.metadata[vector_id]
            self._save_data()
            return True
        return False
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get database statistics.
        
        Returns:
            Dictionary with database stats
        """
        type_counts = {}
        for meta in self.metadata.values():
            vec_type = meta.get("type", "unknown")
            type_counts[vec_type] = type_counts.get(vec_type, 0) + 1
        
        return {
            "total_vectors": len(self.vectors),
            "dimension": self.dimension,
            "type_distribution": type_counts,
            "data_dir": self.data_dir
        }
    
    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        dot_product = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        return dot_product / (norm_a * norm_b)
    
    def _save_data(self):
        """Save data to disk."""
        try:
            # Save vectors
            vectors_file = os.path.join(self.data_dir, "vectors.npy")
            if self.vectors:
                # Create a structured array for saving
                vector_data = []
                for vid, vec in self.vectors.items():
                    vector_data.append((vid, vec))
                
                # Save as numpy compressed format
                np.savez_compressed(vectors_file, **{vid: vec for vid, vec in self.vectors.items()})
            
            # Save metadata
            metadata_file = os.path.join(self.data_dir, "metadata.json")
            with open(metadata_file, 'w') as f:
                json.dump(self.metadata, f, indent=2, default=str)
            
            # Save config
            config_file = os.path.join(self.data_dir, "config.json")
            config = {
                "dimension": self.dimension,
                "created_at": datetime.now().isoformat(),
                "last_updated": datetime.now().isoformat()
            }
            with open(config_file, 'w') as f:
                json.dump(config, f, indent=2)
                
        except Exception as e:
            print(f"Error saving data: {e}")
    
    def _load_data(self):
        """Load data from disk."""
        try:
            # Load config
            config_file = os.path.join(self.data_dir, "config.json")
            if os.path.exists(config_file):
                with open(config_file, 'r') as f:
                    config = json.load(f)
                    self.dimension = config.get("dimension", self.dimension)
            
            # Load vectors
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
                    
        except Exception as e:
            print(f"Error loading data: {e}")
            # Start fresh if loading fails
            self.vectors = {}
            self.metadata = {}