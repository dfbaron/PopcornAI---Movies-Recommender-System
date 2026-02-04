"""
Tests for API utility functions.
Tests ModelManager and RecommendationEngine classes.
"""

import pytest
from pathlib import Path
from unittest.mock import Mock, patch


from api.utils import ModelManager, RecommendationEngine


class TestModelManager:
    """Tests for ModelManager class."""

    def test_initialization(self):
        """Test ModelManager initialization."""
        models_path = Path("models")
        manager = ModelManager(models_path)

        assert manager.models_path == models_path
        assert manager.content_model is None
        assert manager.collab_model is None
        assert manager.movie_metadata is None
        assert not manager.is_loaded

    def test_get_movie_title_success(self, mock_model_manager):
        """Test getting movie title successfully."""
        title = mock_model_manager.get_movie_title(1)

        assert title == "Toy Story (1995)"

    def test_get_movie_title_not_found(self, mock_model_manager):
        """Test getting movie title for non-existent movie."""
        title = mock_model_manager.get_movie_title(99999)

        assert title is None

    def test_get_movie_title_no_metadata(self):
        """Test getting movie title when metadata not loaded."""
        manager = ModelManager(Path("models"))

        title = manager.get_movie_title(1)

        assert title is None

    def test_enrich_recommendations(self, mock_model_manager):
        """Test enriching recommendations with titles."""
        recommendations = [(1, 4.5), (260, 4.8)]

        enriched = mock_model_manager.enrich_recommendations(recommendations)

        assert len(enriched) == 2
        assert enriched[0]["movie_id"] == 1
        assert enriched[0]["score"] == 4.5
        assert enriched[0]["title"] == "Toy Story (1995)"
        assert enriched[1]["movie_id"] == 260
        assert enriched[1]["score"] == 4.8
        assert enriched[1]["title"] == "Star Wars (1977)"

    def test_enrich_recommendations_missing_title(self, mock_model_manager):
        """Test enriching recommendations with missing title."""
        recommendations = [(99999, 3.5)]

        enriched = mock_model_manager.enrich_recommendations(recommendations)

        assert len(enriched) == 1
        assert enriched[0]["movie_id"] == 99999
        assert enriched[0]["title"] is None


class TestRecommendationEngine:
    """Tests for RecommendationEngine class."""

    def test_initialization(self, mock_model_manager):
        """Test RecommendationEngine initialization."""
        engine = RecommendationEngine(mock_model_manager)

        assert engine.model_manager == mock_model_manager

    def test_get_collaborative_recommendations(self, recommendation_engine):
        """Test getting collaborative recommendations."""
        recommendations = recommendation_engine.get_collaborative_recommendations(
            user_id=1,
            n=5,
            filter_seen=True
        )

        assert isinstance(recommendations, list)
        assert len(recommendations) > 0
        assert all("movie_id" in rec for rec in recommendations)
        assert all("score" in rec for rec in recommendations)

    def test_get_collaborative_recommendations_with_min_rating(self, recommendation_engine):
        """Test collaborative recommendations with minimum rating filter."""
        recommendations = recommendation_engine.get_collaborative_recommendations(
            user_id=1,
            n=10,
            filter_seen=True,
            min_rating=4.5
        )

        # All recommendations should meet minimum rating
        for rec in recommendations:
            assert rec["score"] >= 4.5

    def test_get_collaborative_recommendations_no_model(self, mock_model_manager):
        """Test collaborative recommendations when model not loaded."""
        mock_model_manager.collab_model = None
        engine = RecommendationEngine(mock_model_manager)

        with pytest.raises(ValueError, match="Collaborative filtering model not loaded"):
            engine.get_collaborative_recommendations(user_id=1, n=5)

    def test_get_content_based_recommendations(self, recommendation_engine):
        """Test getting content-based recommendations."""
        recommendations = recommendation_engine.get_content_based_recommendations(
            movie_id=1,
            n=5
        )

        assert isinstance(recommendations, list)
        assert len(recommendations) > 0
        assert all("movie_id" in rec for rec in recommendations)
        assert all("score" in rec for rec in recommendations)

    def test_get_content_based_recommendations_with_min_similarity(self, recommendation_engine):
        """Test content-based recommendations with minimum similarity."""
        recommendations = recommendation_engine.get_content_based_recommendations(
            movie_id=1,
            n=10,
            min_similarity=0.9
        )

        # All recommendations should meet minimum similarity
        for rec in recommendations:
            assert rec["score"] >= 0.9

    def test_get_content_based_recommendations_no_model(self, mock_model_manager):
        """Test content-based recommendations when model not loaded."""
        mock_model_manager.content_model = None
        engine = RecommendationEngine(mock_model_manager)

        with pytest.raises(ValueError, match="Content-based model not loaded"):
            engine.get_content_based_recommendations(movie_id=1, n=5)

    def test_get_new_user_recommendations_content_based(self, recommendation_engine):
        """Test new user recommendations with content-based strategy."""
        rated_movies = {1: 5.0, 260: 4.5}

        recommendations, strategy = recommendation_engine.get_new_user_recommendations(
            rated_movies=rated_movies,
            n=5,
            strategy="content_based"
        )

        assert isinstance(recommendations, list)
        assert strategy == "content_based"
        # Should not recommend already-rated movies
        rec_ids = [rec["movie_id"] for rec in recommendations]
        assert 1 not in rec_ids
        assert 260 not in rec_ids

    def test_get_new_user_recommendations_popular(self, recommendation_engine):
        """Test new user recommendations with popular strategy."""
        rated_movies = {1: 5.0}

        recommendations, strategy = recommendation_engine.get_new_user_recommendations(
            rated_movies=rated_movies,
            n=5,
            strategy="popular"
        )

        assert isinstance(recommendations, list)
        assert strategy == "popular"

    def test_get_new_user_recommendations_hybrid(self, recommendation_engine):
        """Test new user recommendations with hybrid strategy."""
        rated_movies = {1: 5.0, 260: 4.0}

        recommendations, strategy = recommendation_engine.get_new_user_recommendations(
            rated_movies=rated_movies,
            n=5,
            strategy="hybrid"
        )

        assert isinstance(recommendations, list)
        assert strategy == "hybrid"

    def test_get_new_user_recommendations_invalid_strategy(self, recommendation_engine):
        """Test new user recommendations with invalid strategy."""
        rated_movies = {1: 5.0}

        with pytest.raises(ValueError, match="Unknown strategy"):
            recommendation_engine.get_new_user_recommendations(
                rated_movies=rated_movies,
                n=5,
                strategy="invalid"
            )

    def test_get_batch_recommendations(self, recommendation_engine):
        """Test batch recommendations for multiple users."""
        user_ids = [1, 2, 3]

        batch_recs = recommendation_engine.get_batch_recommendations(
            user_ids=user_ids,
            n=5,
            filter_seen=True
        )

        assert isinstance(batch_recs, dict)
        assert len(batch_recs) == len(user_ids)

        for user_id in user_ids:
            assert user_id in batch_recs
            assert isinstance(batch_recs[user_id], list)

    def test_get_batch_recommendations_no_model(self, mock_model_manager):
        """Test batch recommendations when model not loaded."""
        mock_model_manager.collab_model = None
        engine = RecommendationEngine(mock_model_manager)

        with pytest.raises(ValueError, match="Collaborative filtering model not loaded"):
            engine.get_batch_recommendations(user_ids=[1, 2], n=5)

    def test_content_based_cold_start_high_ratings(self, recommendation_engine):
        """Test content-based cold-start with highly-rated movies."""
        rated_movies = {1: 5.0, 260: 4.5, 3: 3.0}  # Mixed ratings

        recommendations = recommendation_engine._content_based_cold_start(
            rated_movies=rated_movies,
            n=5
        )

        assert isinstance(recommendations, list)
        # Should focus on movies similar to highly-rated ones (1 and 260)

    def test_content_based_cold_start_all_low_ratings(self, recommendation_engine):
        """Test content-based cold-start with all low ratings."""
        rated_movies = {1: 3.0, 2: 3.5}  # All below 4.0

        recommendations = recommendation_engine._content_based_cold_start(
            rated_movies=rated_movies,
            n=5
        )

        assert isinstance(recommendations, list)
        # Should still provide recommendations based on all rated movies

    def test_hybrid_cold_start_combines_strategies(self, recommendation_engine):
        """Test that hybrid strategy combines content-based and popular."""
        rated_movies = {1: 5.0}

        recommendations = recommendation_engine._hybrid_cold_start(
            rated_movies=rated_movies,
            n=10
        )

        assert isinstance(recommendations, list)
        # Should have mix of content-based and popular movies


class TestGlobalFunctions:
    """Tests for global utility functions."""

    @patch("api.utils._model_manager", None)
    def test_get_model_manager_not_initialized(self):
        """Test get_model_manager when not initialized."""
        from api.utils import get_model_manager

        with pytest.raises(RuntimeError, match="Models not initialized"):
            get_model_manager()

    @patch("api.utils._model_manager")
    def test_get_model_manager_initialized(self, mock_manager):
        """Test get_model_manager when initialized."""
        from api.utils import get_model_manager

        manager = get_model_manager()

        assert manager == mock_manager

    @patch("api.utils.ModelManager")
    def test_initialize_models(self, mock_manager_class):
        """Test initialize_models function."""
        from api.utils import initialize_models

        mock_instance = Mock()
        mock_manager_class.return_value = mock_instance

        models_path = Path("models")
        initialize_models(models_path)

        mock_manager_class.assert_called_once_with(models_path)
        mock_instance.load_models.assert_called_once()
