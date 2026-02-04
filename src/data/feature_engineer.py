"""
Feature engineering module for PopcornAI recommender system.
Extracts and transforms features for both content-based and collaborative filtering.
"""

import pandas as pd
import numpy as np
import scipy.sparse as sp
import logging
from typing import Tuple
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from src.utils.memory_utils import log_memory_usage


class FeatureEngineer:
    """Extracts features for recommendation models."""

    def __init__(self, merged_movies: pd.DataFrame, genome_scores: pd.DataFrame):
        """
        Initialize feature engineer.

        Args:
            merged_movies: Merged movie metadata DataFrame
            genome_scores: Genome scores in wide format (movieId, tag_1, ..., tag_1128)
        """
        self.movies = merged_movies
        self.genome = genome_scores
        self.logger = logging.getLogger(self.__class__.__name__)

    def create_genome_feature_matrix(self) -> sp.csr_matrix:
        """
        Create sparse matrix from genome scores (n_movies, 1128).

        Returns:
            Sparse CSR matrix with genome tag relevance scores
        """
        self.logger.info("Creating genome feature matrix...")

        # Merge movies with genome scores
        movies_with_genome = self.movies[['movieId']].merge(
            self.genome,
            on='movieId',
            how='left'
        )

        # Extract tag columns (all except movieId)
        tag_columns = [col for col in movies_with_genome.columns if col.startswith('tag_')]

        # Fill NaN with 0 (movies without genome scores)
        genome_matrix = movies_with_genome[tag_columns].fillna(0).values

        # Convert to sparse matrix
        genome_sparse = sp.csr_matrix(genome_matrix, dtype=np.float32)

        self.logger.info(f"Genome matrix shape: {genome_sparse.shape}")
        self.logger.info(f"Sparsity: {100 * (1 - genome_sparse.nnz / (genome_sparse.shape[0] * genome_sparse.shape[1])):.2f}%")
        log_memory_usage("After creating genome matrix", self.logger)

        return genome_sparse

    def encode_genres(self, genre_column: str = 'genres_ml') -> sp.csr_matrix:
        """
        One-hot encode genres using MultiLabelBinarizer.

        Args:
            genre_column: Column name for genres ('genres_ml' or 'genres_imdb')

        Returns:
            Sparse matrix (n_movies, n_genres)
        """
        self.logger.info(f"Encoding genres from column: {genre_column}...")

        # Split genre strings into lists
        genre_lists = self.movies[genre_column].fillna('').apply(
            lambda x: [g.strip() for g in x.split('|')] if x and x != '(no genres listed)' else []
        )

        # One-hot encode
        mlb = MultiLabelBinarizer(sparse_output=True)
        genre_matrix = mlb.fit_transform(genre_lists)

        self.logger.info(f"Genre matrix shape: {genre_matrix.shape}")
        self.logger.info(f"Unique genres: {len(mlb.classes_)}")
        self.logger.info(f"Genres: {', '.join(mlb.classes_[:10])}..." if len(mlb.classes_) > 10 else f"Genres: {', '.join(mlb.classes_)}")

        return genre_matrix.astype(np.float32)

    def encode_directors(self, top_n: int = 500) -> sp.csr_matrix:
        """
        One-hot encode top-N directors.

        Args:
            top_n: Number of top directors to encode

        Returns:
            Sparse matrix (n_movies, top_n)
        """
        self.logger.info(f"Encoding top-{top_n} directors...")

        # Extract director lists
        director_lists = self.movies['director_ids'].fillna('').apply(
            lambda x: [d.strip() for d in x.split(',')] if x and x != '\\N' else []
        )

        # Count director frequencies
        director_counts = {}
        for directors in director_lists:
            for director in directors:
                if director:
                    director_counts[director] = director_counts.get(director, 0) + 1

        # Get top-N directors
        top_directors = sorted(director_counts.items(), key=lambda x: x[1], reverse=True)[:top_n]
        top_director_ids = [d[0] for d in top_directors]

        self.logger.info(f"Top director: {top_directors[0][0]} ({top_directors[0][1]} movies)")

        # Filter director lists to only include top-N
        filtered_director_lists = [
            [d for d in directors if d in top_director_ids]
            for directors in director_lists
        ]

        # One-hot encode
        mlb = MultiLabelBinarizer(sparse_output=True, classes=top_director_ids)
        director_matrix = mlb.fit_transform(filtered_director_lists)

        self.logger.info(f"Director matrix shape: {director_matrix.shape}")

        return director_matrix.astype(np.float32)

    def normalize_runtime(self) -> np.ndarray:
        """
        Normalize runtime using StandardScaler.

        Returns:
            Array (n_movies, 1) with normalized runtime
        """
        self.logger.info("Normalizing runtime...")

        # Extract runtime, fill NaN with median
        runtime = self.movies['runtimeMinutes'].fillna(
            self.movies['runtimeMinutes'].median()
        ).values.reshape(-1, 1)

        # Standardize
        scaler = StandardScaler()
        runtime_normalized = scaler.fit_transform(runtime).astype(np.float32)

        self.logger.info(f"Runtime normalized: mean={runtime_normalized.mean():.3f}, std={runtime_normalized.std():.3f}")

        return runtime_normalized

    def create_combined_content_features(
        self,
        use_genome: bool = True,
        use_genres: bool = True,
        use_directors: bool = True,
        use_runtime: bool = True,
        genome_weight: float = 1.0,
        genre_weight: float = 0.5,
        director_weight: float = 0.3,
        runtime_weight: float = 0.1,
        top_n_directors: int = 500
    ) -> sp.csr_matrix:
        """
        Combine all content features into single weighted matrix.

        Args:
            use_genome: Include genome tag features
            use_genres: Include genre features
            use_directors: Include director features
            use_runtime: Include runtime features
            genome_weight: Weight for genome features
            genre_weight: Weight for genre features
            director_weight: Weight for director features
            runtime_weight: Weight for runtime features
            top_n_directors: Number of top directors to encode

        Returns:
            Sparse matrix (n_movies, total_features)
        """
        self.logger.info("=== Creating Combined Content Features ===")

        feature_matrices = []

        if use_genome:
            self.logger.info(f"Adding genome features (weight={genome_weight})...")
            genome_matrix = self.create_genome_feature_matrix() * genome_weight
            feature_matrices.append(genome_matrix)

        if use_genres:
            self.logger.info(f"Adding genre features (weight={genre_weight})...")
            genre_matrix = self.encode_genres() * genre_weight
            feature_matrices.append(genre_matrix)

        if use_directors:
            self.logger.info(f"Adding director features (weight={director_weight})...")
            director_matrix = self.encode_directors(top_n=top_n_directors) * director_weight
            feature_matrices.append(director_matrix)

        if use_runtime:
            self.logger.info(f"Adding runtime features (weight={runtime_weight})...")
            runtime_matrix = sp.csr_matrix(self.normalize_runtime() * runtime_weight, dtype=np.float32)
            feature_matrices.append(runtime_matrix)

        # Concatenate all features horizontally
        if feature_matrices:
            combined_features = sp.hstack(feature_matrices, format='csr')
            self.logger.info(f"Combined feature matrix shape: {combined_features.shape}")
            self.logger.info(f"Total sparsity: {100 * (1 - combined_features.nnz / (combined_features.shape[0] * combined_features.shape[1])):.2f}%")
            log_memory_usage("After creating combined features", self.logger)
            return combined_features
        else:
            raise ValueError("At least one feature type must be enabled")

    def create_user_item_matrix(
        self,
        ratings_df: pd.DataFrame,
        min_user_ratings: int = 20,
        min_movie_ratings: int = 50
    ) -> Tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
        """
        Create sparse user-item interaction matrix for collaborative filtering.

        Args:
            ratings_df: DataFrame with columns [userId, movieId, rating, timestamp]
            min_user_ratings: Filter users with fewer ratings
            min_movie_ratings: Filter movies with fewer ratings

        Returns:
            - Sparse CSR matrix (n_users, n_movies) with ratings
            - Array of user IDs (mapping row index -> userId)
            - Array of movie IDs (mapping column index -> movieId)
        """
        self.logger.info("=== Creating User-Item Matrix ===")
        initial_ratings = len(ratings_df)

        # Filter cold-start users
        user_counts = ratings_df['userId'].value_counts()
        valid_users = user_counts[user_counts >= min_user_ratings].index
        ratings_filtered = ratings_df[ratings_df['userId'].isin(valid_users)].copy()
        self.logger.info(f"Filtered users: {len(ratings_filtered):,} ratings from {len(valid_users):,} users (min {min_user_ratings} ratings)")

        # Filter cold-start movies
        movie_counts = ratings_filtered['movieId'].value_counts()
        valid_movies = movie_counts[movie_counts >= min_movie_ratings].index
        ratings_filtered = ratings_filtered[ratings_filtered['movieId'].isin(valid_movies)].copy()
        self.logger.info(f"Filtered movies: {len(ratings_filtered):,} ratings for {len(valid_movies):,} movies (min {min_movie_ratings} ratings)")

        self.logger.info(f"Total filtered: {initial_ratings - len(ratings_filtered):,} ratings removed")

        # Create user and movie ID mappings
        unique_users = np.sort(ratings_filtered['userId'].unique())
        unique_movies = np.sort(ratings_filtered['movieId'].unique())

        user_to_idx = {uid: idx for idx, uid in enumerate(unique_users)}
        movie_to_idx = {mid: idx for idx, mid in enumerate(unique_movies)}

        # Map to matrix indices
        ratings_filtered['user_idx'] = ratings_filtered['userId'].map(user_to_idx)
        ratings_filtered['movie_idx'] = ratings_filtered['movieId'].map(movie_to_idx)

        # Create sparse matrix
        user_item_matrix = sp.csr_matrix(
            (
                ratings_filtered['rating'].values.astype(np.float32),
                (ratings_filtered['user_idx'].values, ratings_filtered['movie_idx'].values)
            ),
            shape=(len(unique_users), len(unique_movies)),
            dtype=np.float32
        )

        sparsity = 100 * (1 - user_item_matrix.nnz / (user_item_matrix.shape[0] * user_item_matrix.shape[1]))

        self.logger.info(f"User-item matrix shape: {user_item_matrix.shape}")
        self.logger.info(f"Number of ratings: {user_item_matrix.nnz:,}")
        self.logger.info(f"Sparsity: {sparsity:.4f}%")
        log_memory_usage("After creating user-item matrix", self.logger)

        return user_item_matrix, unique_users, unique_movies

    def compute_user_movie_statistics(
        self,
        ratings_df: pd.DataFrame
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Compute per-user and per-movie rating statistics.

        Args:
            ratings_df: DataFrame with columns [userId, movieId, rating]

        Returns:
            - user_mean_ratings: Series[userId -> mean rating]
            - movie_mean_ratings: Series[movieId -> mean rating]
        """
        self.logger.info("Computing rating statistics...")

        user_mean_ratings = ratings_df.groupby('userId')['rating'].mean()
        movie_mean_ratings = ratings_df.groupby('movieId')['rating'].mean()

        self.logger.info(f"Global mean rating: {ratings_df['rating'].mean():.2f}")
        self.logger.info(f"User mean ratings: min={user_mean_ratings.min():.2f}, max={user_mean_ratings.max():.2f}")
        self.logger.info(f"Movie mean ratings: min={movie_mean_ratings.min():.2f}, max={movie_mean_ratings.max():.2f}")

        return user_mean_ratings, movie_mean_ratings
