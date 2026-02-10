"""
Endee - High-Performance Vector Database for Goal Drift Detection

This package provides a Python interface to the Endee vector database,
optimized for goal drift detection and AI agent applications.
"""

from .db import EndeeDB, VectorResult

__version__ = "1.0.0"
__author__ = "Endee Labs"

__all__ = ["EndeeDB", "VectorResult"]