"""
Pytest configuration and fixtures for API tests.
"""

import pytest
import pandas as pd
import numpy as np
import scipy.sparse as sp
from pathlib import Path
from unittest.mock import Mock, MagicMock
from fastapi.testclient import TestClient

from api.app import app
from api.utils import ModelManager, RecommendationEngine
from src.models.content_based import ContentBasedRecommender
from src.models.collaborative import CollaborativeFilteringRecommender


@pytest.fixture
def mock_movie_metadata():
    """Create mock movie metadata DataFrame."""
    return pd.DataFrame({
        'movieId': [1, 2, 3, 260, 1196],
        'title': [
            'Toy Story (1995)',
            'Jumanji (1995)',
            'Grumpier Old Men (1995)',
            'Star Wars (1977)',
            'The Empire Strikes Back (1980)'
        ],
        'genres_ml': [
            'Adventure|Animation|Children|Comedy|Fantasy',
            'Adventure|Children|Fantasy',
            'Comedy|Romance',
            'Action|Adventure|Sci-Fi',
            'Action|Adventure|Sci-Fi'
        ]
    })


@pytest.fixture
def mock_content_model():
    """Create mock content-based recommender model."""
    # Create small feature matrix
    n_movies = 5
    n_features = 10
    feature_matrix = sp.random(n_movies, n_features, density=0.5, format='csr')
    movie_ids = np.array([1, 2, 3, 260, 1196])

    model = ContentBasedRecommender(feature_matrix, movie_ids)

    # Mock the recommend method
    def mock_recommend(movie_id, n=10, filter_seen=True):
        # Return deterministic recommendations
        if movie_id == 1:
            return [(3, 0.95), (2, 0.88)]
        elif movie_id == 260:
            return [(1196, 0.92), (1, 0.75)]
        else:
            return [(1, 0.85), (260, 0.80)]

    model.recommend = Mock(side_effect=mock_recommend)
    model.get_similar_movies = Mock(side_effect=mock_recommend)
    model.is_trained = True

    return model


@pytest.fixture
def mock_collab_model():
    """Create mock collaborative filtering model."""
    model = Mock(spec=CollaborativeFilteringRecommender)
    model.is_trained = True

    # Mock the recommend method
    def mock_recommend(user_id, n=10, filter_seen=True, candidate_movies=None):
        # Return deterministic recommendations
        if user_id == 1:
            return [(260, 4.8), (1196, 4.5), (589, 4.2)]
        elif user_id == 2:
            return [(1, 4.9), (260, 4.6), (318, 4.3)]
        else:
            return [(1, 4.0), (2, 3.8), (3, 3.5)]

    model.recommend = Mock(side_effect=mock_recommend)

    # Mock batch_recommend
    def mock_batch_recommend(user_ids, n=10, filter_seen=True):
        return {uid: mock_recommend(uid, n, filter_seen) for uid in user_ids}

    model.batch_recommend = Mock(side_effect=mock_batch_recommend)

    # Mock user/movie mappings
    model.user_id_map = {0: 1, 1: 2, 2: 3}
    model.movie_id_map = {0: 1, 1: 2, 2: 3, 3: 260, 4: 1196}

    return model


@pytest.fixture
def mock_model_manager(mock_content_model, mock_collab_model, mock_movie_metadata):
    """Create mock model manager with loaded models."""
    manager = Mock(spec=ModelManager)
    manager.content_model = mock_content_model
    manager.collab_model = mock_collab_model
    manager.movie_metadata = mock_movie_metadata
    manager._is_loaded = True
    manager.is_loaded = True

    # Mock get_movie_title
    def mock_get_title(movie_id):
        movie = mock_movie_metadata[mock_movie_metadata['movieId'] == movie_id]
        if len(movie) > 0:
            return movie.iloc[0]['title']
        return None

    manager.get_movie_title = Mock(side_effect=mock_get_title)

    # Mock enrich_recommendations
    def mock_enrich(recommendations):
        enriched = []
        for movie_id, score in recommendations:
            title = mock_get_title(movie_id)
            enriched.append({
                "movie_id": movie_id,
                "score": float(score),
                "title": title
            })
        return enriched

    manager.enrich_recommendations = Mock(side_effect=mock_enrich)

    return manager


@pytest.fixture
def recommendation_engine(mock_model_manager):
    """Create recommendation engine with mock model manager."""
    return RecommendationEngine(mock_model_manager)


@pytest.fixture
def test_client(monkeypatch, recommendation_engine):
    """Create test client with mocked dependencies."""
    # Mock the global get_model_manager function
    def mock_get_model_manager():
        return recommendation_engine.model_manager

    monkeypatch.setattr("api.app.get_model_manager", mock_get_model_manager)

    # Set the global recommendation engine
    import api.app
    api.app.recommendation_engine = recommendation_engine

    # Create test client
    client = TestClient(app)
    return client


@pytest.fixture
def sample_ratings():
    """Sample user ratings for testing."""
    return {
        1: 5.0,
        260: 4.5,
        1196: 4.0
    }


@pytest.fixture
def sample_user_ids():
    """Sample user IDs for batch testing."""
    return [1, 2, 3]
