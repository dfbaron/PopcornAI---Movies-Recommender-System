"""
Content-based recommender module for PopcornAI recommender system.
Implements content-based filtering using cosine similarity on movie features.
"""

import numpy as np
import scipy.sparse as sp
import joblib
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from sklearn.metrics.pairwise import cosine_similarity
from src.models.base_recommender import BaseRecommender
from src.utils.memory_utils import log_memory_usage


class ContentBasedRecommender(BaseRecommender):
    """Content-based recommender using item features and cosine similarity."""

    def __init__(
        self,
        feature_matrix: sp.csr_matrix,
        movie_ids: np.ndarray,
        similarity_metric: str = 'cosine'
    ):
        """
        Initialize content-based recommender.

        Args:
            feature_matrix: Sparse feature matrix (n_movies, n_features)
            movie_ids: Array of movie IDs corresponding to matrix rows
            similarity_metric: Similarity metric to use (default: 'cosine')
        """
        super().__init__("ContentBased")
        self.feature_matrix = feature_matrix
        self.movie_ids = movie_ids
        self.similarity_metric = similarity_metric
        self.similarity_matrix = None

        # Create bidirectional mappings
        self.movie_to_idx = {mid: idx for idx, mid in enumerate(movie_ids)}
        self.idx_to_movie = {idx: mid for mid, idx in self.movie_to_idx.items()}

        self.logger.info(f"Initialized ContentBasedRecommender with {len(movie_ids)} movies and {feature_matrix.shape[1]} features")

    def fit(self, precompute_all: bool = True) -> None:
        """
        Fit the model by computing similarity matrix.

        Args:
            precompute_all: If True, compute full similarity matrix.
                           If False, compute similarities on-demand during recommendation.
        """
        self.logger.info("Fitting content-based model...")

        if precompute_all:
            self.logger.info("Computing full similarity matrix (this may take several minutes)...")
            log_memory_usage("Before similarity computation", self.logger)

            # Compute cosine similarity (returns sparse matrix if input is sparse)
            self.similarity_matrix = cosine_similarity(
                self.feature_matrix,
                dense_output=False
            ).astype(np.float32)

            self.logger.info(f"Similarity matrix shape: {self.similarity_matrix.shape}")
            self.logger.info(f"Similarity matrix sparsity: {100 * (1 - self.similarity_matrix.nnz / (self.similarity_matrix.shape[0] * self.similarity_matrix.shape[1])):.2f}%")
            log_memory_usage("After similarity computation", self.logger)
        else:
            self.logger.info("Similarity matrix will be computed on-demand")

        self.is_trained = True
        self.logger.info("Content-based model fitting completed")

    def compute_similarity_on_demand(
        self,
        movie_id: int,
        top_k: int = 100
    ) -> List[Tuple[int, float]]:
        """
        Compute similarities for a single movie on-demand.

        Args:
            movie_id: Query movie ID
            top_k: Number of top similar movies to return

        Returns:
            List of (movieId, similarity_score) tuples
        """
        if movie_id not in self.movie_to_idx:
            self.logger.warning(f"Movie ID {movie_id} not found in index")
            return []

        idx = self.movie_to_idx[movie_id]
        movie_vector = self.feature_matrix[idx]

        # Compute similarities with all other movies
        similarities = cosine_similarity(movie_vector, self.feature_matrix).flatten()

        # Get top-K indices (excluding self)
        top_indices = np.argsort(similarities)[::-1][1:top_k+1]

        # Convert to movieId and scores
        recommendations = [(self.idx_to_movie[idx], float(similarities[idx])) for idx in top_indices]

        return recommendations

    def recommend(
        self,
        movie_id: int,
        n: int = 10,
        filter_seen: bool = True
    ) -> List[Tuple[int, float]]:
        """
        Recommend N most similar movies to the given movie.

        Args:
            movie_id: Query movie ID
            n: Number of recommendations
            filter_seen: Not applicable for content-based (kept for API consistency)

        Returns:
            List of (movieId, similarity_score) tuples
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call fit() first.")

        if movie_id not in self.movie_to_idx:
            self.logger.warning(f"Movie ID {movie_id} not found in index")
            return []

        if self.similarity_matrix is not None:
            # Use precomputed similarity matrix
            idx = self.movie_to_idx[movie_id]
            similarities = self.similarity_matrix[idx].toarray().flatten()

            # Get top-N indices (excluding self at index 0)
            top_indices = np.argsort(similarities)[::-1][1:n+1]

            # Convert to movieId and scores
            recommendations = [(self.idx_to_movie[idx], float(similarities[idx])) for idx in top_indices]
        else:
            # Compute on-demand
            recommendations = self.compute_similarity_on_demand(movie_id, top_k=n)

        return recommendations

    def batch_recommend(
        self,
        movie_ids: List[int],
        n: int = 10
    ) -> Dict[int, List[Tuple[int, float]]]:
        """
        Generate recommendations for multiple movies efficiently.

        Args:
            movie_ids: List of query movie IDs
            n: Number of recommendations per movie

        Returns:
            Dictionary mapping movieId -> recommendations
        """
        self.logger.info(f"Generating batch recommendations for {len(movie_ids)} movies...")

        recommendations = {}
        for movie_id in movie_ids:
            recommendations[movie_id] = self.recommend(movie_id, n)

        return recommendations

    def get_similar_movies(
        self,
        movie_id: int,
        n: int = 10,
        min_similarity: float = 0.0
    ) -> List[Tuple[int, float]]:
        """
        Get similar movies with minimum similarity threshold.

        Args:
            movie_id: Query movie ID
            n: Maximum number of recommendations
            min_similarity: Minimum similarity score (0.0 to 1.0)

        Returns:
            List of (movieId, similarity_score) tuples
        """
        recommendations = self.recommend(movie_id, n=n)

        # Filter by minimum similarity
        filtered_recommendations = [
            (mid, score) for mid, score in recommendations if score >= min_similarity
        ]

        return filtered_recommendations

    def save(self, path: Path) -> None:
        """
        Save model artifacts to disk.

        Args:
            path: Directory path to save model
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        self.logger.info(f"Saving content-based model to {path}...")

        # Save similarity matrix (if precomputed)
        if self.similarity_matrix is not None:
            sp.save_npz(path / 'similarity_matrix.npz', self.similarity_matrix)
            self.logger.info("Saved precomputed similarity matrix")

        # Save feature matrix
        sp.save_npz(path / 'feature_matrix.npz', self.feature_matrix)

        # Save metadata
        metadata = {
            'movie_ids': self.movie_ids,
            'movie_to_idx': self.movie_to_idx,
            'idx_to_movie': self.idx_to_movie,
            'similarity_metric': self.similarity_metric,
            'is_trained': self.is_trained,
            'model_name': self.model_name,
            'has_precomputed_similarity': self.similarity_matrix is not None
        }
        joblib.dump(metadata, path / 'metadata.pkl')

        self.logger.info(f"Model saved successfully to {path}")

    def load(self, path: Path) -> None:
        """
        Load model artifacts from disk.

        Args:
            path: Directory path containing model artifacts
        """
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Model path not found: {path}")

        self.logger.info(f"Loading content-based model from {path}...")

        # Load metadata
        metadata = joblib.load(path / 'metadata.pkl')
        self.movie_ids = metadata['movie_ids']
        self.movie_to_idx = metadata['movie_to_idx']
        self.idx_to_movie = metadata['idx_to_movie']
        self.similarity_metric = metadata['similarity_metric']
        self.is_trained = metadata['is_trained']
        self.model_name = metadata['model_name']

        # Load feature matrix
        self.feature_matrix = sp.load_npz(path / 'feature_matrix.npz')

        # Load similarity matrix (if exists)
        sim_matrix_path = path / 'similarity_matrix.npz'
        if sim_matrix_path.exists() and metadata.get('has_precomputed_similarity', False):
            self.similarity_matrix = sp.load_npz(sim_matrix_path)
            self.logger.info("Loaded precomputed similarity matrix")
        else:
            self.similarity_matrix = None
            self.logger.info("No precomputed similarity matrix found (will compute on-demand)")

        self.logger.info(f"Model loaded successfully: {len(self.movie_ids)} movies")
