"""
Base recommender module for PopcornAI recommender system.
Abstract base class for all recommender systems.
"""

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Tuple, Dict, Any


class BaseRecommender(ABC):
    """Abstract base class for recommender systems."""

    def __init__(self, model_name: str):
        """
        Initialize base recommender.

        Args:
            model_name: Name identifier for the model
        """
        self.model_name = model_name
        self.is_trained = False
        self.logger = logging.getLogger(self.__class__.__name__)

    @abstractmethod
    def fit(self, *args, **kwargs) -> None:
        """
        Train the model.

        Raises:
            NotImplementedError: Must be implemented by subclasses
        """
        pass

    @abstractmethod
    def recommend(
        self,
        query_id: int,
        n: int = 10,
        filter_seen: bool = True
    ) -> List[Tuple[int, float]]:
        """
        Generate top-N recommendations.

        Args:
            query_id: Query identifier (userId for collaborative, movieId for content-based)
            n: Number of recommendations
            filter_seen: Whether to filter out seen items

        Returns:
            List of (item_id, score) tuples sorted by score (descending)

        Raises:
            NotImplementedError: Must be implemented by subclasses
        """
        pass

    @abstractmethod
    def save(self, path: Path) -> None:
        """
        Save model to disk.

        Args:
            path: Directory path to save model artifacts

        Raises:
            NotImplementedError: Must be implemented by subclasses
        """
        pass

    @abstractmethod
    def load(self, path: Path) -> None:
        """
        Load model from disk.

        Args:
            path: Directory path containing model artifacts

        Raises:
            NotImplementedError: Must be implemented by subclasses
        """
        pass

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get model information.

        Returns:
            Dictionary with model metadata
        """
        return {
            'model_name': self.model_name,
            'is_trained': self.is_trained,
            'model_class': self.__class__.__name__
        }

    def __repr__(self) -> str:
        """String representation of the model."""
        return f"{self.__class__.__name__}(name='{self.model_name}', trained={self.is_trained})"
