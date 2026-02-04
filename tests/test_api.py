"""
API endpoint tests for PopcornAI recommender system.
Tests all FastAPI endpoints with various scenarios.
"""

import pytest
from fastapi import status


class TestHealthEndpoint:
    """Tests for health check endpoint."""

    def test_health_check_success(self, test_client):
        """Test health check with loaded models."""
        response = test_client.get("/health")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()

        assert "status" in data
        assert "models_loaded" in data
        assert "version" in data
        assert data["models_loaded"]["content_based"] is True
        assert data["models_loaded"]["collaborative"] is True

    def test_root_endpoint(self, test_client):
        """Test root endpoint."""
        response = test_client.get("/")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()

        assert "message" in data
        assert "version" in data
        assert "docs" in data


class TestCollaborativeRecommendations:
    """Tests for collaborative filtering recommendations endpoint."""

    def test_get_recommendations_success(self, test_client):
        """Test successful recommendation request."""
        request_data = {
            "user_id": 1,
            "n": 5,
            "filter_seen": True
        }

        response = test_client.post("/recommendations/collaborative", json=request_data)

        assert response.status_code == status.HTTP_200_OK
        data = response.json()

        assert data["user_id"] == 1
        assert "recommendations" in data
        assert isinstance(data["recommendations"], list)
        assert data["total_recommendations"] > 0

        # Check recommendation structure
        if data["recommendations"]:
            rec = data["recommendations"][0]
            assert "movie_id" in rec
            assert "score" in rec
            assert isinstance(rec["score"], float)

    def test_get_recommendations_with_min_rating(self, test_client):
        """Test recommendations with minimum rating filter."""
        request_data = {
            "user_id": 1,
            "n": 10,
            "filter_seen": True,
            "min_rating": 4.5
        }

        response = test_client.post("/recommendations/collaborative", json=request_data)

        assert response.status_code == status.HTTP_200_OK
        data = response.json()

        # All recommendations should meet minimum rating
        for rec in data["recommendations"]:
            assert rec["score"] >= 4.5

    def test_get_recommendations_invalid_user_id(self, test_client):
        """Test with invalid user ID."""
        request_data = {
            "user_id": -1,
            "n": 5
        }

        response = test_client.post("/recommendations/collaborative", json=request_data)

        # Should fail validation
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_get_recommendations_zero_n(self, test_client):
        """Test with n=0."""
        request_data = {
            "user_id": 1,
            "n": 0
        }

        response = test_client.post("/recommendations/collaborative", json=request_data)

        # Should fail validation (n must be >= 1)
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


class TestContentBasedRecommendations:
    """Tests for content-based recommendations endpoint."""

    def test_get_similar_movies_success(self, test_client):
        """Test successful similar movies request."""
        request_data = {
            "movie_id": 1,
            "n": 5
        }

        response = test_client.post("/recommendations/content-based", json=request_data)

        assert response.status_code == status.HTTP_200_OK
        data = response.json()

        assert data["query_movie_id"] == 1
        assert "query_movie_title" in data
        assert "recommendations" in data
        assert isinstance(data["recommendations"], list)
        assert data["total_recommendations"] > 0

        # Check recommendation structure
        if data["recommendations"]:
            rec = data["recommendations"][0]
            assert "movie_id" in rec
            assert "score" in rec
            assert 0.0 <= rec["score"] <= 1.0  # Similarity score range

    def test_get_similar_movies_with_min_similarity(self, test_client):
        """Test similar movies with minimum similarity threshold."""
        request_data = {
            "movie_id": 260,
            "n": 10,
            "min_similarity": 0.8
        }

        response = test_client.post("/recommendations/content-based", json=request_data)

        assert response.status_code == status.HTTP_200_OK
        data = response.json()

        # All recommendations should meet minimum similarity
        for rec in data["recommendations"]:
            assert rec["score"] >= 0.8

    def test_get_similar_movies_invalid_movie_id(self, test_client):
        """Test with invalid movie ID."""
        request_data = {
            "movie_id": -1,
            "n": 5
        }

        response = test_client.post("/recommendations/content-based", json=request_data)

        # Should fail validation
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_get_similar_movies_invalid_similarity(self, test_client):
        """Test with invalid similarity threshold."""
        request_data = {
            "movie_id": 1,
            "n": 5,
            "min_similarity": 1.5  # > 1.0
        }

        response = test_client.post("/recommendations/content-based", json=request_data)

        # Should fail validation
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


class TestNewUserRecommendations:
    """Tests for new user (cold-start) recommendations endpoint."""

    def test_new_user_content_based_strategy(self, test_client, sample_ratings):
        """Test new user recommendations with content-based strategy."""
        request_data = {
            "rated_movies": sample_ratings,
            "n": 5,
            "strategy": "content_based"
        }

        response = test_client.post("/recommendations/new-user", json=request_data)

        assert response.status_code == status.HTTP_200_OK
        data = response.json()

        assert "recommendations" in data
        assert data["strategy_used"] == "content_based"
        assert data["input_movies_count"] == len(sample_ratings)
        assert isinstance(data["recommendations"], list)

    def test_new_user_popular_strategy(self, test_client, sample_ratings):
        """Test new user recommendations with popular strategy."""
        request_data = {
            "rated_movies": sample_ratings,
            "n": 5,
            "strategy": "popular"
        }

        response = test_client.post("/recommendations/new-user", json=request_data)

        assert response.status_code == status.HTTP_200_OK
        data = response.json()

        assert data["strategy_used"] == "popular"

    def test_new_user_hybrid_strategy(self, test_client, sample_ratings):
        """Test new user recommendations with hybrid strategy."""
        request_data = {
            "rated_movies": sample_ratings,
            "n": 5,
            "strategy": "hybrid"
        }

        response = test_client.post("/recommendations/new-user", json=request_data)

        assert response.status_code == status.HTTP_200_OK
        data = response.json()

        assert data["strategy_used"] == "hybrid"

    def test_new_user_invalid_ratings(self, test_client):
        """Test with invalid rating values."""
        request_data = {
            "rated_movies": {1: 10.0},  # Rating > 5.0
            "n": 5,
            "strategy": "content_based"
        }

        response = test_client.post("/recommendations/new-user", json=request_data)

        # Should fail validation
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_new_user_invalid_strategy(self, test_client, sample_ratings):
        """Test with invalid strategy."""
        request_data = {
            "rated_movies": sample_ratings,
            "n": 5,
            "strategy": "invalid_strategy"
        }

        response = test_client.post("/recommendations/new-user", json=request_data)

        # Should fail validation
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_new_user_empty_ratings(self, test_client):
        """Test with empty rated movies."""
        request_data = {
            "rated_movies": {},
            "n": 5,
            "strategy": "content_based"
        }

        response = test_client.post("/recommendations/new-user", json=request_data)

        # Should fail validation (min_length=1)
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


class TestBatchRecommendations:
    """Tests for batch recommendations endpoint."""

    def test_batch_recommendations_success(self, test_client, sample_user_ids):
        """Test successful batch recommendation request."""
        request_data = {
            "user_ids": sample_user_ids,
            "n": 5,
            "filter_seen": True
        }

        response = test_client.post("/recommendations/batch", json=request_data)

        assert response.status_code == status.HTTP_200_OK
        data = response.json()

        assert "recommendations" in data
        assert data["total_users"] == len(sample_user_ids)
        assert data["recommendations_per_user"] == 5

        # Check that all users have recommendations
        for user_id in sample_user_ids:
            assert str(user_id) in data["recommendations"]
            assert isinstance(data["recommendations"][str(user_id)], list)

    def test_batch_recommendations_single_user(self, test_client):
        """Test batch recommendations with single user."""
        request_data = {
            "user_ids": [1],
            "n": 3,
            "filter_seen": False
        }

        response = test_client.post("/recommendations/batch", json=request_data)

        assert response.status_code == status.HTTP_200_OK
        data = response.json()

        assert data["total_users"] == 1

    def test_batch_recommendations_empty_list(self, test_client):
        """Test with empty user list."""
        request_data = {
            "user_ids": [],
            "n": 5
        }

        response = test_client.post("/recommendations/batch", json=request_data)

        # Should fail validation (min_length=1)
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_batch_recommendations_too_many_users(self, test_client):
        """Test with too many users."""
        request_data = {
            "user_ids": list(range(1, 102)),  # 101 users (max is 100)
            "n": 5
        }

        response = test_client.post("/recommendations/batch", json=request_data)

        # Should fail validation (max_length=100)
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


class TestAPIDocumentation:
    """Tests for API documentation endpoints."""

    def test_openapi_docs_accessible(self, test_client):
        """Test that OpenAPI docs are accessible."""
        response = test_client.get("/docs")

        assert response.status_code == status.HTTP_200_OK

    def test_redoc_accessible(self, test_client):
        """Test that ReDoc is accessible."""
        response = test_client.get("/redoc")

        assert response.status_code == status.HTTP_200_OK

    def test_openapi_json(self, test_client):
        """Test OpenAPI JSON schema."""
        response = test_client.get("/openapi.json")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()

        assert "openapi" in data
        assert "info" in data
        assert "paths" in data

        # Check that our endpoints are documented
        assert "/recommendations/collaborative" in data["paths"]
        assert "/recommendations/content-based" in data["paths"]
        assert "/recommendations/new-user" in data["paths"]
        assert "/recommendations/batch" in data["paths"]
