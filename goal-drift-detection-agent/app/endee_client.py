"""
Endee OSS Docker Client
HTTP client for interacting with Endee OSS running in Docker container
"""

import requests
import json
import numpy as np
import time
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

@dataclass
class VectorResult:
    """Vector search result from Endee OSS"""
    id: str
    vector: np.ndarray
    metadata: Dict[str, Any]
    distance: float
    similarity: float = 0.0

class EndeeOSSClient:
    """Client for Endee OSS Docker container"""
    
    def __init__(self, host: str = "localhost", port: int = 8080, auth_token: str = ""):
        self.base_url = f"http://{host}:{port}"
        self.auth_token = auth_token
        self.session = requests.Session()
        
        # Set auth header if token provided
        if auth_token:
            self.session.headers.update({"Authorization": f"Bearer {auth_token}"})
        
        self.session.headers.update({"Content-Type": "application/json"})
    
    def health_check(self) -> bool:
        """Check if the Endee OSS service is running"""
        try:
            response = self.session.get(f"{self.base_url}/health", timeout=5)
            return response.status_code == 200
        except requests.exceptions.RequestException as e:
            logger.error(f"Health check failed: {e}")
            return False
    
    def add_vector(self, vector: np.ndarray, metadata: Dict[str, Any]) -> str:
        """Add a vector to the database"""
        try:
            payload = {
                "vector": vector.tolist(),
                "metadata": metadata
            }
            
            response = self.session.post(f"{self.base_url}/vectors", json=payload)
            response.raise_for_status()
            
            result = response.json()
            return result.get("id")
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to add vector: {e}")
            raise
    
    def add_vectors_batch(self, vectors: List[np.ndarray], metadata_list: List[Dict[str, Any]]) -> List[str]:
        """Add multiple vectors in batch"""
        try:
            payload = {
                "vectors": [v.tolist() for v in vectors],
                "metadata": metadata_list
            }
            
            response = self.session.post(f"{self.base_url}/vectors/batch", json=payload)
            response.raise_for_status()
            
            result = response.json()
            return result.get("ids", [])
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to add batch vectors: {e}")
            raise
    
    def search(self, vector: np.ndarray = None, top_k: int = 5, filter_dict: Optional[Dict] = None) -> List[VectorResult]:
        """Search for similar vectors"""
        try:
            payload = {
                "top_k": top_k
            }
            
            if vector is not None:
                payload["vector"] = vector.tolist()
            
            if filter_dict:
                payload["filter"] = filter_dict
            
            response = self.session.post(f"{self.base_url}/search", json=payload)
            response.raise_for_status()
            
            results = response.json()
            search_results = []
            
            for item in results.get("results", []):
                search_results.append(VectorResult(
                    id=item["id"],
                    vector=np.array(item["vector"]),
                    metadata=item["metadata"],
                    distance=item["distance"],
                    similarity=item.get("similarity", 0.0)
                ))
            
            return search_results
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to search vectors: {e}")
            raise
    
    def get_vector(self, vector_id: str) -> Optional[VectorResult]:
        """Get a specific vector by ID"""
        try:
            response = self.session.get(f"{self.base_url}/vectors/{vector_id}")
            response.raise_for_status()
            
            result = response.json()
            return VectorResult(
                id=result["id"],
                vector=np.array(result["vector"]),
                metadata=result["metadata"],
                distance=result.get("distance", 0.0),
                similarity=result.get("similarity", 0.0)
            )
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to get vector {vector_id}: {e}")
            return None
    
    def delete_vector(self, vector_id: str) -> bool:
        """Delete a vector by ID"""
        try:
            response = self.session.delete(f"{self.base_url}/vectors/{vector_id}")
            return response.status_code == 200
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to delete vector {vector_id}: {e}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get database statistics"""
        try:
            response = self.session.get(f"{self.base_url}/stats")
            response.raise_for_status()
            return response.json()
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to get stats: {e}")
            return {}
