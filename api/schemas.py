"""
API schemas for PopcornAI recommender system.
Pydantic models for request/response validation.
"""

from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict


class RecommendationItem(BaseModel):
    """Single recommendation item."""
    movie_id: int = Field(..., description="Movie ID")
    score: float = Field(..., description="Recommendation score (rating or similarity)")
    title: Optional[str] = Field(None, description="Movie title (if available)")

    class Config:
        json_schema_extra = {
            "example": {
                "movie_id": 1,
                "score": 4.5,
                "title": "Toy Story (1995)"
            }
        }


class CollaborativeRecommendationRequest(BaseModel):
    """Request for collaborative filtering recommendations."""
    user_id: int = Field(..., description="User ID", gt=0)
    n: int = Field(10, description="Number of recommendations", ge=1, le=100)
    filter_seen: bool = Field(True, description="Filter out movies user has already rated")
    min_rating: Optional[float] = Field(None, description="Minimum predicted rating threshold", ge=0.5, le=5.0)

    class Config:
        json_schema_extra = {
            "example": {
                "user_id": 1,
                "n": 10,
                "filter_seen": True,
                "min_rating": 4.0
            }
        }


class CollaborativeRecommendationResponse(BaseModel):
    """Response for collaborative filtering recommendations."""
    user_id: int
    recommendations: List[RecommendationItem]
    total_recommendations: int

    class Config:
        json_schema_extra = {
            "example": {
                "user_id": 1,
                "recommendations": [
                    {"movie_id": 260, "score": 4.8, "title": "Star Wars (1977)"},
                    {"movie_id": 1196, "score": 4.7, "title": "The Empire Strikes Back (1980)"}
                ],
                "total_recommendations": 2
            }
        }


class ContentBasedRecommendationRequest(BaseModel):
    """Request for content-based recommendations."""
    movie_id: int = Field(..., description="Query movie ID", gt=0)
    n: int = Field(10, description="Number of similar movies", ge=1, le=100)
    min_similarity: Optional[float] = Field(None, description="Minimum similarity threshold", ge=0.0, le=1.0)

    class Config:
        json_schema_extra = {
            "example": {
                "movie_id": 1,
                "n": 10,
                "min_similarity": 0.5
            }
        }


class ContentBasedRecommendationResponse(BaseModel):
    """Response for content-based recommendations."""
    query_movie_id: int
    query_movie_title: Optional[str]
    recommendations: List[RecommendationItem]
    total_recommendations: int

    class Config:
        json_schema_extra = {
            "example": {
                "query_movie_id": 1,
                "query_movie_title": "Toy Story (1995)",
                "recommendations": [
                    {"movie_id": 3114, "score": 0.95, "title": "Toy Story 2 (1999)"},
                    {"movie_id": 78499, "score": 0.88, "title": "Toy Story 3 (2010)"}
                ],
                "total_recommendations": 2
            }
        }


class NewUserRecommendationRequest(BaseModel):
    """Request for cold-start user recommendations."""
    rated_movies: Dict[int, float] = Field(
        ...,
        description="Dictionary of {movie_id: rating} for movies rated by new user",
        min_length=1
    )
    n: int = Field(10, description="Number of recommendations", ge=1, le=100)
    strategy: str = Field(
        "content_based",
        description="Recommendation strategy: 'content_based', 'popular', or 'hybrid'"
    )

    @validator('rated_movies')
    def validate_ratings(cls, v):
        """Validate that all ratings are in valid range."""
        for movie_id, rating in v.items():
            if not (0.5 <= rating <= 5.0):
                raise ValueError(f"Rating {rating} for movie {movie_id} must be between 0.5 and 5.0")
        return v

    @validator('strategy')
    def validate_strategy(cls, v):
        """Validate recommendation strategy."""
        if v not in ['content_based', 'popular', 'hybrid']:
            raise ValueError("Strategy must be 'content_based', 'popular', or 'hybrid'")
        return v

    class Config:
        json_schema_extra = {
            "example": {
                "rated_movies": {
                    "1": 5.0,
                    "260": 4.5,
                    "1196": 4.0
                },
                "n": 10,
                "strategy": "content_based"
            }
        }


class NewUserRecommendationResponse(BaseModel):
    """Response for cold-start user recommendations."""
    recommendations: List[RecommendationItem]
    total_recommendations: int
    strategy_used: str
    input_movies_count: int

    class Config:
        json_schema_extra = {
            "example": {
                "recommendations": [
                    {"movie_id": 3114, "score": 0.92, "title": "Toy Story 2 (1999)"},
                    {"movie_id": 589, "score": 0.85, "title": "Terminator 2 (1991)"}
                ],
                "total_recommendations": 2,
                "strategy_used": "content_based",
                "input_movies_count": 3
            }
        }


class BatchRecommendationRequest(BaseModel):
    """Request for batch user recommendations."""
    user_ids: List[int] = Field(..., description="List of user IDs", min_length=1, max_length=100)
    n: int = Field(10, description="Number of recommendations per user", ge=1, le=50)
    filter_seen: bool = Field(True, description="Filter out seen movies")

    class Config:
        json_schema_extra = {
            "example": {
                "user_ids": [1, 2, 3],
                "n": 5,
                "filter_seen": True
            }
        }


class BatchRecommendationResponse(BaseModel):
    """Response for batch user recommendations."""
    recommendations: Dict[int, List[RecommendationItem]]
    total_users: int
    recommendations_per_user: int

    class Config:
        json_schema_extra = {
            "example": {
                "recommendations": {
                    "1": [{"movie_id": 260, "score": 4.8}],
                    "2": [{"movie_id": 589, "score": 4.5}]
                },
                "total_users": 2,
                "recommendations_per_user": 1
            }
        }


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    models_loaded: Dict[str, bool]
    version: str

    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "models_loaded": {
                    "content_based": True,
                    "collaborative": True
                },
                "version": "1.0.0"
            }
        }


class ErrorResponse(BaseModel):
    """Error response."""
    detail: str
    error_code: Optional[str] = None

    class Config:
        json_schema_extra = {
            "example": {
                "detail": "User not found in training data",
                "error_code": "USER_NOT_FOUND"
            }
        }
