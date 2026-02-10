"""
Tests for the Unified Goal Drift Detection Agent
"""

import unittest
import tempfile
import shutil
import os
import sys
from unittest.mock import patch, MagicMock

# Add the parent directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from app.unified_agent import (
    UnifiedGoalDriftAgent,
    UnifiedEndeeDB,
    UnifiedVectorStore,
    UnifiedGoalManager,
    UnifiedActionLogger,
    UnifiedDriftDetector,
    VectorResult
)


class TestUnifiedGoalDriftAgent(unittest.TestCase):
    """Test cases for the main UnifiedGoalDriftAgent class"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
        self.agent = UnifiedGoalDriftAgent(data_dir=self.temp_dir)
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_initialization(self):
        """Test agent initialization"""
        self.assertIsNotNone(self.agent)
        self.assertIsNotNone(self.agent.store)
        self.assertIsNotNone(self.agent.goal_manager)
        self.assertIsNotNone(self.agent.action_logger)
        self.assertIsNotNone(self.agent.drift_detector)
    
    def test_set_goal(self):
        """Test goal setting"""
        goal_id = self.agent.set_goal("Test goal", "high", "test")
        self.assertIsNotNone(goal_id)
        self.assertIsInstance(goal_id, str)
    
    def test_log_action(self):
        """Test action logging"""
        action_id = self.agent.log_action("Test action", "test", "medium")
        self.assertIsNotNone(action_id)
        self.assertIsInstance(action_id, str)
    
    def test_detect_drift(self):
        """Test drift detection"""
        # Set a goal
        self.agent.set_goal("Master machine learning")
        
        # Log aligned action
        self.agent.log_action("Studied neural networks")
        
        # Detect drift
        is_drift, similarity, metrics = self.agent.detect_drift()
        
        self.assertIsInstance(is_drift, bool)
        self.assertIsInstance(similarity, float)
        self.assertIsInstance(metrics, dict)
        self.assertGreaterEqual(similarity, 0.0)
        self.assertLessEqual(similarity, 1.0)
    
    def test_batch_operations(self):
        """Test batch operations"""
        goals = [
            {"text": "Goal 1", "priority": "high"},
            {"text": "Goal 2", "priority": "medium"}
        ]
        
        actions = [
            {"text": "Action 1", "category": "test"},
            {"text": "Action 2", "category": "test"}
        ]
        
        goal_ids = self.agent.batch_set_goals(goals)
        action_ids = self.agent.batch_log_actions(actions)
        
        self.assertEqual(len(goal_ids), 2)
        self.assertEqual(len(action_ids), 2)
    
    def test_get_comprehensive_stats(self):
        """Test comprehensive statistics"""
        # Add some data
        self.agent.set_goal("Test goal")
        self.agent.log_action("Test action")
        
        stats = self.agent.get_comprehensive_stats()
        
        self.assertIsInstance(stats, dict)
        self.assertIn('agent', stats)
        self.assertIn('performance', stats)
        self.assertGreater(stats['agent']['goals_count'], 0)
        self.assertGreater(stats['agent']['actions_count'], 0)


class TestUnifiedEndeeDB(unittest.TestCase):
    """Test cases for UnifiedEndeeDB"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
        self.db = UnifiedEndeeDB(data_dir=self.temp_dir)
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_embedding_cache(self):
        """Test embedding caching functionality"""
        # Mock the sentence transformer
        with patch('app.unified_agent.SentenceTransformer') as mock_transformer:
            mock_model = MagicMock()
            mock_transformer.return_value = mock_model
            mock_model.encode.return_value = [0.1, 0.2, 0.3]
            
            # Test caching
            embedding1 = self.db.get_embedding_cached("test text", mock_model)
            embedding2 = self.db.get_embedding_cached("test text", mock_model)
            
            # Should only call encode once due to caching
            mock_model.encode.assert_called_once()
            self.assertEqual(embedding1.tolist(), embedding2.tolist())


class TestUnifiedVectorStore(unittest.TestCase):
    """Test cases for UnifiedVectorStore"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
        self.store = UnifiedVectorStore(self.temp_dir)
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_add_vector(self):
        """Test vector addition"""
        vector = [0.1, 0.2, 0.3]
        metadata = {"type": "test", "content": "test"}
        
        result = self.store.add_vector(vector, metadata)
        self.assertIsNotNone(result)
    
    def test_search(self):
        """Test vector search"""
        # Add a vector first
        vector = [0.1, 0.2, 0.3]
        metadata = {"type": "test", "content": "test"}
        self.store.add_vector(vector, metadata)
        
        # Search
        results = self.store.search(vector, top_k=5)
        self.assertIsInstance(results, list)


class TestUnifiedGoalManager(unittest.TestCase):
    """Test cases for UnifiedGoalManager"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
        self.store = UnifiedVectorStore(self.temp_dir)
        self.manager = UnifiedGoalManager(self.store)
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_set_goal(self):
        """Test goal setting"""
        with patch('app.unified_agent.SentenceTransformer') as mock_transformer:
            mock_model = MagicMock()
            mock_transformer.return_value = mock_model
            mock_model.encode.return_value = [0.1, 0.2, 0.3]
            
            goal_id = self.manager.set_goal("Test goal")
            self.assertIsNotNone(goal_id)


class TestUnifiedActionLogger(unittest.TestCase):
    """Test cases for UnifiedActionLogger"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
        self.store = UnifiedVectorStore(self.temp_dir)
        self.logger = UnifiedActionLogger(self.store)
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_log_action(self):
        """Test action logging"""
        with patch('app.unified_agent.SentenceTransformer') as mock_transformer:
            mock_model = MagicMock()
            mock_transformer.return_value = mock_model
            mock_model.encode.return_value = [0.1, 0.2, 0.3]
            
            action_id = self.logger.log_action("Test action")
            self.assertIsNotNone(action_id)


class TestUnifiedDriftDetector(unittest.TestCase):
    """Test cases for UnifiedDriftDetector"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
        self.store = UnifiedVectorStore(self.temp_dir)
        self.detector = UnifiedDriftDetector(self.store)
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_cosine_similarity(self):
        """Test cosine similarity calculation"""
        vec1 = [1.0, 0.0, 0.0]
        vec2 = [0.0, 1.0, 0.0]
        vec3 = [1.0, 0.0, 0.0]
        
        # Orthogonal vectors should have similarity 0
        sim1 = self.detector._cosine_similarity(vec1, vec2)
        self.assertAlmostEqual(sim1, 0.0, places=5)
        
        # Identical vectors should have similarity 1
        sim2 = self.detector._cosine_similarity(vec1, vec3)
        self.assertAlmostEqual(sim2, 1.0, places=5)
    
    def test_trend_analysis(self):
        """Test trend analysis"""
        # Test with insufficient data
        trend = self.detector._get_trend()
        self.assertEqual(trend, "stable")
    
    def test_confidence_calculation(self):
        """Test confidence calculation"""
        confidence = self.detector._calculate_confidence()
        self.assertIsInstance(confidence, float)
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)


class TestVectorResult(unittest.TestCase):
    """Test cases for VectorResult dataclass"""
    
    def test_vector_result_creation(self):
        """Test VectorResult creation"""
        result = VectorResult(
            id="test_id",
            vector=[0.1, 0.2, 0.3],
            metadata={"type": "test"},
            distance=0.5,
            similarity=0.5
        )
        
        self.assertEqual(result.id, "test_id")
        self.assertEqual(result.vector, [0.1, 0.2, 0.3])
        self.assertEqual(result.metadata, {"type": "test"})
        self.assertEqual(result.distance, 0.5)
        self.assertEqual(result.similarity, 0.5)


if __name__ == '__main__':
    unittest.main()
