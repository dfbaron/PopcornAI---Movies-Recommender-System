"""
Collaborative filtering recommender module for PopcornAI recommender system.
Implements collaborative filtering using matrix factorization (SVD/SVD++/NMF) with Surprise library.
"""

import pandas as pd
import numpy as np
import joblib
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from surprise import Dataset, Reader, SVD, SVDpp, NMF
from surprise.model_selection import train_test_split
from src.models.base_recommender import BaseRecommender


class CollaborativeFilteringRecommender(BaseRecommender):
    """Collaborative filtering recommender using SVD/SVD++/NMF."""

    def __init__(
        self,
        n_factors: int = 100,
        n_epochs: int = 20,
        lr_all: float = 0.005,
        reg_all: float = 0.02,
        algorithm: str = 'svd',
        verbose: bool = True
    ):
        """
        Initialize collaborative filtering recommender.

        Args:
            n_factors: Number of latent factors
            n_epochs: Number of training epochs
            lr_all: Learning rate
            reg_all: Regularization parameter
            algorithm: Algorithm to use ('svd', 'svdpp', 'nmf')
            verbose: Print training progress
        """
        super().__init__(f"Collaborative_{algorithm.upper()}")
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr_all = lr_all
        self.reg_all = reg_all
        self.algorithm = algorithm.lower()
        self.verbose = verbose

        self.model = None
        self.trainset = None
        self.user_id_map = None
        self.movie_id_map = None

        self.logger.info(f"Initialized {self.algorithm.upper()} recommender: "
                        f"factors={n_factors}, epochs={n_epochs}, lr={lr_all}, reg={reg_all}")

    def fit(self, ratings_df: pd.DataFrame) -> None:
        """
        Train the collaborative filtering model.

        Args:
            ratings_df: DataFrame with columns [userId, movieId, rating, timestamp]
        """
        self.logger.info(f"=== Training {self.algorithm.upper()} Model ===")
        self.logger.info(f"Training data: {len(ratings_df):,} ratings from "
                        f"{ratings_df['userId'].nunique():,} users and "
                        f"{ratings_df['movieId'].nunique():,} movies")

        # Prepare data for Surprise
        reader = Reader(rating_scale=(0.5, 5.0))
        data = Dataset.load_from_df(
            ratings_df[['userId', 'movieId', 'rating']],
            reader
        )

        # Build full trainset
        self.trainset = data.build_full_trainset()

        # Initialize algorithm
        if self.algorithm == 'svd':
            self.model = SVD(
                n_factors=self.n_factors,
                n_epochs=self.n_epochs,
                lr_all=self.lr_all,
                reg_all=self.reg_all,
                verbose=self.verbose
            )
        elif self.algorithm == 'svdpp':
            self.model = SVDpp(
                n_factors=self.n_factors,
                n_epochs=self.n_epochs,
                lr_all=self.lr_all,
                reg_all=self.reg_all,
                verbose=self.verbose
            )
        elif self.algorithm == 'nmf':
            self.model = NMF(
                n_factors=self.n_factors,
                n_epochs=self.n_epochs,
                verbose=self.verbose
            )
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}. Choose from 'svd', 'svdpp', 'nmf'")

        # Train model
        self.logger.info(f"Starting {self.algorithm.upper()} training...")
        self.model.fit(self.trainset)

        # Create ID mappings
        self.user_id_map = {
            inner_id: raw_id
            for raw_id, inner_id in self.trainset._raw2inner_id_users.items()
        }
        self.movie_id_map = {
            inner_id: raw_id
            for raw_id, inner_id in self.trainset._raw2inner_id_items.items()
        }

        self.is_trained = True
        self.logger.info(f"{self.algorithm.upper()} training completed successfully")

    def predict(self, user_id: int, movie_id: int) -> float:
        """
        Predict rating for a user-movie pair.

        Args:
            user_id: User ID
            movie_id: Movie ID

        Returns:
            Predicted rating (0.5-5.0)
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call fit() first.")

        prediction = self.model.predict(user_id, movie_id)
        return float(prediction.est)

    def recommend(
        self,
        user_id: int,
        n: int = 10,
        filter_seen: bool = True,
        candidate_movies: Optional[List[int]] = None
    ) -> List[Tuple[int, float]]:
        """
        Recommend top-N movies for a user.

        Args:
            user_id: User ID
            n: Number of recommendations
            filter_seen: Exclude movies user has already rated
            candidate_movies: Limit candidates to this list (optional)

        Returns:
            List of (movieId, predicted_rating) tuples sorted by rating (descending)
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call fit() first.")

        # Get movies user has already rated (if filtering)
        seen_movies = set()
        if filter_seen:
            try:
                inner_uid = self.trainset.to_inner_uid(user_id)
                seen_movies = set([
                    self.trainset.to_raw_iid(iid)
                    for iid in self.trainset.ur[inner_uid]
                ])
            except ValueError:
                # New user not in training set
                self.logger.warning(f"User {user_id} not found in training set (cold-start user)")

        # Get candidate movies
        if candidate_movies is None:
            candidate_movies = list(self.movie_id_map.values())

        # Filter out seen movies
        if filter_seen:
            candidate_movies = [mid for mid in candidate_movies if mid not in seen_movies]

        if len(candidate_movies) == 0:
            self.logger.warning(f"No candidate movies available for user {user_id}")
            return []

        # Predict ratings for all candidates
        predictions = []
        for movie_id in candidate_movies:
            try:
                pred_rating = self.predict(user_id, movie_id)
                predictions.append((movie_id, pred_rating))
            except Exception as e:
                # Skip movies that cause errors
                continue

        # Sort by predicted rating (descending)
        predictions.sort(key=lambda x: x[1], reverse=True)

        return predictions[:n]

    def batch_recommend(
        self,
        user_ids: List[int],
        n: int = 10,
        filter_seen: bool = True
    ) -> Dict[int, List[Tuple[int, float]]]:
        """
        Generate recommendations for multiple users.

        Args:
            user_ids: List of user IDs
            n: Number of recommendations per user
            filter_seen: Exclude already-rated movies

        Returns:
            Dictionary mapping userId -> recommendations
        """
        self.logger.info(f"Generating batch recommendations for {len(user_ids)} users...")

        recommendations = {}
        for user_id in user_ids:
            recommendations[user_id] = self.recommend(user_id, n, filter_seen)

        return recommendations

    def get_top_n_for_user(
        self,
        user_id: int,
        n: int = 10,
        min_rating: float = 4.0
    ) -> List[Tuple[int, float]]:
        """
        Get top-N highly-rated recommendations for a user.

        Args:
            user_id: User ID
            n: Number of recommendations
            min_rating: Minimum predicted rating threshold

        Returns:
            List of (movieId, predicted_rating) tuples
        """
        recommendations = self.recommend(user_id, n=n*2, filter_seen=True)  # Get more candidates

        # Filter by minimum rating
        filtered_recommendations = [
            (mid, rating) for mid, rating in recommendations
            if rating >= min_rating
        ]

        return filtered_recommendations[:n]

    def save(self, path: Path) -> None:
        """
        Save model artifacts to disk.

        Args:
            path: Directory path to save model
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        self.logger.info(f"Saving collaborative filtering model to {path}...")

        # Save Surprise model
        joblib.dump(self.model, path / f'{self.algorithm}_model.pkl')

        # Save metadata
        metadata = {
            'user_id_map': self.user_id_map,
            'movie_id_map': self.movie_id_map,
            'n_factors': self.n_factors,
            'n_epochs': self.n_epochs,
            'lr_all': self.lr_all,
            'reg_all': self.reg_all,
            'algorithm': self.algorithm,
            'is_trained': self.is_trained,
            'model_name': self.model_name
        }
        joblib.dump(metadata, path / 'metadata.pkl')

        # Save user/item latent factors (if available)
        if hasattr(self.model, 'pu') and hasattr(self.model, 'qi'):
            np.save(path / 'user_factors.npy', self.model.pu)
            np.save(path / 'item_factors.npy', self.model.qi)
            self.logger.info("Saved user and item latent factors")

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

        self.logger.info(f"Loading collaborative filtering model from {path}...")

        # Load metadata
        metadata = joblib.load(path / 'metadata.pkl')
        self.user_id_map = metadata['user_id_map']
        self.movie_id_map = metadata['movie_id_map']
        self.n_factors = metadata['n_factors']
        self.n_epochs = metadata['n_epochs']
        self.lr_all = metadata.get('lr_all', 0.005)
        self.reg_all = metadata.get('reg_all', 0.02)
        self.algorithm = metadata['algorithm']
        self.is_trained = metadata['is_trained']
        self.model_name = metadata['model_name']

        # Load Surprise model
        self.model = joblib.load(path / f'{self.algorithm}_model.pkl')

        self.logger.info(f"Model loaded successfully: {len(self.user_id_map)} users, {len(self.movie_id_map)} movies")

    def get_user_rated_movies(self, user_id: int) -> List[Tuple[int, float]]:
        """
        Get movies rated by a specific user.

        Args:
            user_id: User ID

        Returns:
            List of (movieId, rating) tuples
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call fit() first.")

        try:
            inner_uid = self.trainset.to_inner_uid(user_id)
            user_ratings = [
                (self.trainset.to_raw_iid(iid), rating)
                for iid, rating in self.trainset.ur[inner_uid]
            ]
            return user_ratings
        except ValueError:
            self.logger.warning(f"User {user_id} not found in training set")
            return []
