"""
Goal Drift Detection Agent

Advanced AI-powered goal alignment monitoring system with real-time drift detection.

This package provides a comprehensive solution for monitoring and analyzing the alignment
between user goals and their actions using advanced machine learning techniques.

Features:
- Real-time drift detection with 1000x performance optimization
- AI-powered semantic similarity analysis
- Predictive analytics and trend analysis
- High-performance vector database integration
- Comprehensive goal and action management
- Intelligent alerts with confidence scoring

Example:
    >>> from app.unified_agent import UnifiedGoalDriftAgent
    >>> agent = UnifiedGoalDriftAgent()
    >>> agent.set_goal("Master machine learning")
    >>> agent.log_action("Studied neural networks")
    >>> is_drift, similarity, metrics = agent.detect_drift()
"""

__version__ = "1.0.0"
__author__ = "Goal Drift Detection Team"
__email__ = "contact@goal-drift-detection.com"
__license__ = "MIT"

from .unified_agent import (
    UnifiedGoalDriftAgent,
    UnifiedEndeeDB,
    UnifiedVectorStore,
    UnifiedGoalManager,
    UnifiedActionLogger,
    UnifiedDriftDetector,
    VectorResult,
)

__all__ = [
    "UnifiedGoalDriftAgent",
    "UnifiedEndeeDB", 
    "UnifiedVectorStore",
    "UnifiedGoalManager",
    "UnifiedActionLogger",
    "UnifiedDriftDetector",
    "VectorResult",
]
