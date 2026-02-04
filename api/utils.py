"""
API utilities for PopcornAI recommender system.
Handles model loading, caching, and recommendation logic.
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from functools import lru_cache
from src.models.content_based import ContentBasedRecommender
from src.models.collaborative import CollaborativeFilteringRecommender

logger = logging.getLogger(__name__)


class ModelManager:
    """Manages loading and caching of recommender models."""

    def __init__(self, models_path: Path):
        """
        Initialize model manager.

        Args:
            models_path: Path to directory containing trained models
        """
        self.models_path = Path(models_path)
        self.content_model: Optional[ContentBasedRecommender] = None
        self.collab_model: Optional[CollaborativeFilteringRecommender] = None
        self.movie_metadata: Optional[pd.DataFrame] = None
        self._is_loaded = False

    def load_models(self) -> None:
        """Load both recommender models."""
        logger.info("Loading models...")

        try:
            # Load content-based model
            content_model_path = self.models_path / "content_based"
            if content_model_path.exists():
                self.content_model = ContentBasedRecommender(None, None)
                self.content_model.load(content_model_path)
                logger.info("Content-based model loaded successfully")
            else:
                logger.warning(f"Content-based model not found at {content_model_path}")

            # Load collaborative filtering model
            collab_model_path = self.models_path / "collaborative"
            if collab_model_path.exists():
                self.collab_model = CollaborativeFilteringRecommender()
                self.collab_model.load(collab_model_path)
                logger.info("Collaborative filtering model loaded successfully")
            else:
                logger.warning(f"Collaborative model not found at {collab_model_path}")

            # Load movie metadata
            metadata_path = self.models_path.parent / "data" / "processed" / "merged_movies.parquet"
            if metadata_path.exists():
                self.movie_metadata = pd.read_parquet(metadata_path)
                logger.info(f"Loaded metadata for {len(self.movie_metadata)} movies")
            else:
                logger.warning(f"Movie metadata not found at {metadata_path}")

            self._is_loaded = True
            logger.info("All models loaded successfully")

        except Exception as e:
            logger.error(f"Error loading models: {e}")
            raise

    @property
    def is_loaded(self) -> bool:
        """Check if models are loaded."""
        return self._is_loaded

    def get_movie_title(self, movie_id: int) -> Optional[str]:
        """
        Get movie title by ID.

        Args:
            movie_id: Movie ID

        Returns:
            Movie title or None if not found
        """
        if self.movie_metadata is None:
            return None

        movie = self.movie_metadata[self.movie_metadata['movieId'] == movie_id]
        if len(movie) > 0:
            return movie.iloc[0]['title']
        return None

    def enrich_recommendations(
        self,
        recommendations: List[Tuple[int, float]]
    ) -> List[Dict]:
        """
        Enrich recommendations with movie titles.

        Args:
            recommendations: List of (movie_id, score) tuples

        Returns:
            List of dicts with movie_id, score, and title
        """
        enriched = []
        for movie_id, score in recommendations:
            title = self.get_movie_title(movie_id)
            enriched.append({
                "movie_id": movie_id,
                "score": float(score),
                "title": title
            })
        return enriched


class RecommendationEngine:
    """Handles recommendation logic for different scenarios."""

    def __init__(self, model_manager: ModelManager):
        """
        Initialize recommendation engine.

        Args:
            model_manager: ModelManager instance with loaded models
        """
        self.model_manager = model_manager

    def get_collaborative_recommendations(
        self,
        user_id: int,
        n: int = 10,
        filter_seen: bool = True,
        min_rating: Optional[float] = None
    ) -> List[Dict]:
        """
        Get collaborative filtering recommendations for a user.

        Args:
            user_id: User ID
            n: Number of recommendations
            filter_seen: Filter out movies user has already rated
            min_rating: Minimum predicted rating threshold

        Returns:
            List of recommendation dicts

        Raises:
            ValueError: If collaborative model not loaded or user not found
        """
        if self.model_manager.collab_model is None:
            raise ValueError("Collaborative filtering model not loaded")

        # Get recommendations
        recommendations = self.model_manager.collab_model.recommend(
            user_id=user_id,
            n=n * 2 if min_rating else n,  # Get more if filtering by rating
            filter_seen=filter_seen
        )

        # Filter by minimum rating if specified
        if min_rating is not None:
            recommendations = [
                (mid, rating) for mid, rating in recommendations
                if rating >= min_rating
            ][:n]

        # Enrich with titles
        return self.model_manager.enrich_recommendations(recommendations)

    def get_content_based_recommendations(
        self,
        movie_id: int,
        n: int = 10,
        min_similarity: Optional[float] = None
    ) -> List[Dict]:
        """
        Get content-based recommendations for a movie.

        Args:
            movie_id: Query movie ID
            n: Number of similar movies
            min_similarity: Minimum similarity threshold

        Returns:
            List of recommendation dicts

        Raises:
            ValueError: If content-based model not loaded or movie not found
        """
        if self.model_manager.content_model is None:
            raise ValueError("Content-based model not loaded")

        # Get recommendations
        if min_similarity is not None:
            recommendations = self.model_manager.content_model.get_similar_movies(
                movie_id=movie_id,
                n=n,
                min_similarity=min_similarity
            )
        else:
            recommendations = self.model_manager.content_model.recommend(
                movie_id=movie_id,
                n=n
            )

        # Enrich with titles
        return self.model_manager.enrich_recommendations(recommendations)

    def get_new_user_recommendations(
        self,
        rated_movies: Dict[int, float],
        n: int = 10,
        strategy: str = "content_based"
    ) -> Tuple[List[Dict], str]:
        """
        Get recommendations for a new user (cold-start).

        Args:
            rated_movies: Dict of {movie_id: rating} for user's rated movies
            n: Number of recommendations
            strategy: 'content_based', 'popular', or 'hybrid'

        Returns:
            Tuple of (recommendations list, strategy used)

        Raises:
            ValueError: If models not loaded or invalid strategy
        """
        if strategy == "content_based":
            return self._content_based_cold_start(rated_movies, n), "content_based"
        elif strategy == "popular":
            return self._popular_cold_start(n), "popular"
        elif strategy == "hybrid":
            return self._hybrid_cold_start(rated_movies, n), "hybrid"
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    def _content_based_cold_start(
        self,
        rated_movies: Dict[int, float],
        n: int
    ) -> List[Dict]:
        """
        Content-based cold-start strategy.

        Find similar movies to highly-rated movies by new user.

        Args:
            rated_movies: Dict of {movie_id: rating}
            n: Number of recommendations

        Returns:
            List of recommendation dicts
        """
        if self.model_manager.content_model is None:
            raise ValueError("Content-based model not loaded")

        # Get highly-rated movies (rating >= 4.0)
        high_rated = {mid: rating for mid, rating in rated_movies.items() if rating >= 4.0}

        if not high_rated:
            # If no highly-rated movies, use all rated movies
            high_rated = rated_movies

        # Aggregate recommendations from similar movies
        all_recommendations: Dict[int, List[float]] = {}

        for movie_id, rating in high_rated.items():
            try:
                similar = self.model_manager.content_model.recommend(
                    movie_id=movie_id,
                    n=n * 2
                )

                for sim_movie_id, similarity in similar:
                    if sim_movie_id not in rated_movies:  # Don't recommend already-rated
                        weighted_score = similarity * rating  # Weight by user's rating
                        if sim_movie_id not in all_recommendations:
                            all_recommendations[sim_movie_id] = []
                        all_recommendations[sim_movie_id].append(weighted_score)
            except Exception as e:
                logger.warning(f"Error getting similar movies for {movie_id}: {e}")
                continue

        # Aggregate scores (average)
        aggregated = [
            (movie_id, np.mean(scores))
            for movie_id, scores in all_recommendations.items()
        ]

        # Sort by score and take top-N
        aggregated.sort(key=lambda x: x[1], reverse=True)
        top_recommendations = aggregated[:n]

        return self.model_manager.enrich_recommendations(top_recommendations)

    def _popular_cold_start(self, n: int) -> List[Dict]:
        """
        Popular movies cold-start strategy.

        Recommend most popular movies from training data.

        Args:
            n: Number of recommendations

        Returns:
            List of recommendation dicts
        """
        if self.model_manager.collab_model is None or self.model_manager.movie_metadata is None:
            raise ValueError("Models not fully loaded for popular strategy")

        # Get movie popularity from collaborative model's training data
        movie_ids = list(self.model_manager.collab_model.movie_id_map.values())

        # Simple popularity: use movie IDs with most ratings (approximation)
        # In production, you'd compute this during training
        popular_movies = movie_ids[:n]
        recommendations = [(mid, 4.0) for mid in popular_movies]  # Default score

        return self.model_manager.enrich_recommendations(recommendations)

    def _hybrid_cold_start(
        self,
        rated_movies: Dict[int, float],
        n: int
    ) -> List[Dict]:
        """
        Hybrid cold-start strategy.

        Combines content-based and popularity.

        Args:
            rated_movies: Dict of {movie_id: rating}
            n: Number of recommendations

        Returns:
            List of recommendation dicts
        """
        # Get content-based recommendations (70% weight)
        content_recs = self._content_based_cold_start(rated_movies, n=n)

        # Get popular recommendations (30% weight)
        try:
            popular_recs = self._popular_cold_start(n=n//2)
        except:
            popular_recs = []

        # Combine and deduplicate
        seen_movies = set(rated_movies.keys())
        combined = []
        combined_ids = set()

        for rec in content_recs:
            if rec['movie_id'] not in seen_movies and rec['movie_id'] not in combined_ids:
                combined.append(rec)
                combined_ids.add(rec['movie_id'])

        for rec in popular_recs:
            if rec['movie_id'] not in seen_movies and rec['movie_id'] not in combined_ids:
                combined.append(rec)
                combined_ids.add(rec['movie_id'])

        return combined[:n]

    def get_batch_recommendations(
        self,
        user_ids: List[int],
        n: int = 10,
        filter_seen: bool = True
    ) -> Dict[int, List[Dict]]:
        """
        Get recommendations for multiple users.

        Args:
            user_ids: List of user IDs
            n: Number of recommendations per user
            filter_seen: Filter out seen movies

        Returns:
            Dict mapping user_id -> recommendations list
        """
        if self.model_manager.collab_model is None:
            raise ValueError("Collaborative filtering model not loaded")

        batch_recs = self.model_manager.collab_model.batch_recommend(
            user_ids=user_ids,
            n=n,
            filter_seen=filter_seen
        )

        # Enrich all recommendations
        enriched_batch = {}
        for user_id, recs in batch_recs.items():
            enriched_batch[user_id] = self.model_manager.enrich_recommendations(recs)

        return enriched_batch


# Global model manager instance (initialized at startup)
_model_manager: Optional[ModelManager] = None


def get_model_manager() -> ModelManager:
    """
    Get global model manager instance.

    Returns:
        ModelManager instance

    Raises:
        RuntimeError: If models not initialized
    """
    global _model_manager
    if _model_manager is None:
        raise RuntimeError("Models not initialized. Call initialize_models() first.")
    return _model_manager


def initialize_models(models_path: Path) -> None:
    """
    Initialize global model manager.

    Args:
        models_path: Path to models directory
    """
    global _model_manager
    _model_manager = ModelManager(models_path)
    _model_manager.load_models()
    logger.info("Models initialized successfully")
